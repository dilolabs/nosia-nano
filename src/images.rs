//! Inline attachments. Keep source bytes and decoded images out of the prompt cache.
use anyhow::{Result, bail, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{
    DynamicImage, ImageDecoder, ImageFormat, Limits,
    codecs::{jpeg::JpegDecoder, png::PngDecoder, webp::WebPDecoder},
};
use sha2::{Digest, Sha256};
use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
    io::Cursor,
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

pub const GRID: usize = 28;
const MAX_SIDE: u32 = 16384;
const MAX_PIXELS: u32 = 16_000_000;
const MAX_BYTES: usize = 512 << 20;
// Raising NANO_MAX_IMAGES scales the totals below. The default keeps them.
pub const DEFAULT_IMAGES: usize = 4;
pub const MAX_IMAGES: usize = 256; // keeps the pixel total within u32
// The CPU has 20 cores.
const THREADS: usize = 8;
static RESIDENT: AtomicUsize = AtomicUsize::new(0);
// Serialize decompression on HTTP workers. The GPU thread never takes this lock.
static DECODER: Mutex<()> = Mutex::new(());

const TOO_MANY_PIXELS: &str = "too many pixels in the images of one request";

/// Source pixels per request. Images are decoded one at a time, so with a raised
/// count only the limit per image matters.
fn pixel_total(count: usize) -> u32 {
    if count <= DEFAULT_IMAGES {
        2 * MAX_PIXELS
    } else {
        count as u32 * MAX_PIXELS
    }
}

/// Normalized pixels held by all waiting requests. The largest image, 1540 by
/// 1540, takes 27.2 MiB.
fn resident_limit(count: usize) -> usize {
    MAX_BYTES.max(count * (28 << 20))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ImageKey {
    pub start: usize,
    pub patch_end: usize,
    digest: [u8; 32],
}

pub struct Image {
    pub key: ImageKey,
    pub width: usize,
    pub height: usize,
    content: Content,
    source_pixels: u32,
}

/// An agent sends every earlier image again on each turn, and the prompt cache
/// covers nearly all of them. Keep the file of an image that was decoded before,
/// and decode it again only for the encoder.
enum Content {
    Pixels(Vec<f32>),
    File(Vec<u8>, ImageFormat),
}

impl Content {
    fn bytes(&self) -> usize {
        match self {
            Self::Pixels(v) => size_of_val(v.as_slice()),
            Self::File(v, _) => v.len(),
        }
    }
}

impl Image {
    pub fn pixels(&self) -> Result<Cow<'_, [f32]>> {
        Ok(match &self.content {
            Content::Pixels(v) => Cow::Borrowed(v),
            Content::File(bytes, format) => {
                let (img, _) = decode(bytes, *format, MAX_PIXELS)?;
                Cow::Owned(normalize(img, self.width, self.height))
            }
        })
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        RESIDENT.fetch_sub(self.content.bytes(), Ordering::Relaxed);
    }
}

/// Sizes of images that passed every check, by the digest of their file.
#[derive(Default)]
struct Seen {
    sizes: HashMap<[u8; 32], (usize, usize, u32)>,
    order: VecDeque<[u8; 32]>,
}

impl Seen {
    const LIMIT: usize = 4096;
    fn insert(&mut self, digest: [u8; 32], size: (usize, usize, u32)) {
        if self.sizes.insert(digest, size).is_none() {
            self.order.push_back(digest);
            if self.order.len() > Self::LIMIT
                && let Some(oldest) = self.order.pop_front()
            {
                self.sizes.remove(&oldest);
            }
        }
    }
}

static SEEN: LazyLock<Mutex<Seen>> = LazyLock::new(Mutex::default);

fn size(w: u32, h: u32) -> Result<(usize, usize)> {
    ensure!(
        (1..=MAX_SIDE).contains(&w) && (1..=MAX_SIDE).contains(&h) && w * h <= MAX_PIXELS,
        "invalid image dimensions or image too large"
    );
    let scale = 1540.0 / f64::from(w.max(h).max(1540));
    let side = |n| {
        ((f64::from(n) * scale).round_ties_even() as usize)
            .max(1)
            .next_multiple_of(GRID)
    };
    Ok((side(w), side(h)))
}

// The WebP codec can allocate from metadata lengths and the inner frame
// dimensions independently of the canvas. Check both before reading pixels.
fn webp_frame(bytes: &[u8]) -> Result<(u32, u32)> {
    ensure!(
        bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP",
        "invalid WebP"
    );
    ensure!(
        u32::from_le_bytes(bytes[4..8].try_into()?) as usize == bytes.len() - 8,
        "invalid RIFF size"
    );
    let mut chunks = &bytes[12..];
    let mut frame = None;
    while !chunks.is_empty() {
        ensure!(chunks.len() >= 8, "short chunk header");
        let len = u32::from_le_bytes(chunks[4..8].try_into()?) as usize;
        let padded = len.next_multiple_of(2);
        ensure!(padded <= chunks.len() - 8, "short chunk");
        let data = &chunks[8..8 + len];
        let dims = match &chunks[..4] {
            b"VP8 " => {
                ensure!(len >= 10, "short VP8");
                let side = |lo, hi| u32::from(u16::from_le_bytes([lo, hi]) & 0x3fff);
                Some((side(data[6], data[7]), side(data[8], data[9])))
            }
            b"VP8L" => {
                ensure!(len >= 5, "short VP8L");
                let raw = u32::from_le_bytes(data[1..5].try_into()?);
                Some(((raw & 0x3fff) + 1, ((raw >> 14) & 0x3fff) + 1))
            }
            b"ANIM" | b"ANMF" => bail!("animated WebP"),
            _ => None,
        };
        if let Some(dims) = dims {
            ensure!(frame.replace(dims).is_none(), "multiple WebP frames");
        }
        chunks = &chunks[8 + padded..];
    }
    frame.ok_or_else(|| anyhow::anyhow!("missing WebP frame"))
}

fn decode(bytes: &[u8], format: ImageFormat, budget: u32) -> Result<(DynamicImage, u32)> {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(160 << 20);
    let input = Cursor::new(bytes);
    let mut decoder: Box<dyn ImageDecoder + '_> = match format {
        ImageFormat::Jpeg => Box::new(JpegDecoder::new(input)?),
        ImageFormat::Png => {
            let d = PngDecoder::with_limits(input, limits.clone())?;
            ensure!(!d.is_apng()?, "animated PNG");
            Box::new(d)
        }
        ImageFormat::WebP => {
            let frame = webp_frame(bytes)?;
            size(frame.0, frame.1)?;
            let d = WebPDecoder::new(input)?;
            ensure!(!d.has_animation(), "animated WebP");
            ensure!(d.dimensions() == frame, "WebP dimensions disagree");
            Box::new(d)
        }
        _ => bail!("unsupported image"),
    };
    decoder.set_limits(limits)?;
    let (w, h) = decoder.dimensions();
    size(w, h)?;
    ensure!(w * h <= budget, TOO_MANY_PIXELS);
    let orientation = decoder.orientation()?;
    let mut img = DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(orientation);
    Ok((img, w * h))
}

// OpenCV INTER_CUBIC uses half-pixel centers, replicated edges and a=-0.75.
fn taps(src: usize, dst: usize) -> Vec<[(usize, f32); 4]> {
    (0..dst)
        .map(|i| {
            let x = (((i as f64 + 0.5) * src as f64 / dst as f64) - 0.5) as f32;
            let base = x.floor() as isize;
            let t = x - x.floor();
            let w0 = -0.75 * t * (1. - t) * (1. - t);
            let w1 = ((1.25 * t - 2.25) * t) * t + 1.;
            let u = 1. - t;
            let w2 = ((1.25 * u - 2.25) * u) * u + 1.;
            let weights = [w0, w1, w2, 1. - w0 - w1 - w2];
            std::array::from_fn(|k| {
                (
                    (base + k as isize - 1).clamp(0, src as isize - 1) as usize,
                    weights[k],
                )
            })
        })
        .collect()
}

fn normalize(img: DynamicImage, width: usize, height: usize) -> Vec<f32> {
    let mut rgba = img.into_rgba8();
    for p in rgba.pixels_mut() {
        let alpha = u32::from(p[3]);
        if alpha != 255 {
            for v in &mut p.0[..3] {
                *v = ((u32::from(*v) * alpha + 255 * (255 - alpha) + 127) / 255) as u8;
            }
        }
    }
    let xs = taps(rgba.width() as usize, width);
    let ys = taps(rgba.height() as usize, height);
    let stride = rgba.width() as usize;
    let mut out = vec![0.; 3 * width * height];
    let mean = [0.48145466_f64, 0.4578275, 0.40821073];
    let std = [0.26862954_f64, 0.26130258, 0.27577711];
    // Every thread takes a band of rows from each of the three planes.
    let raw = rgba.as_raw();
    let rows = height.div_ceil(THREADS);
    let (red, rest) = out.split_at_mut(width * height);
    let (green, blue) = rest.split_at_mut(width * height);
    let bands = red
        .chunks_mut(rows * width)
        .zip(green.chunks_mut(rows * width))
        .zip(blue.chunks_mut(rows * width))
        .zip(ys.chunks(rows));
    let band = |planes: [&mut [f32]; 3], ys: &[[(usize, f32); 4]]| {
        for (at, (yt, xt)) in ys
            .iter()
            .flat_map(|yt| xs.iter().map(move |xt| (yt, xt)))
            .enumerate()
        {
            let mut rgb = [0f32; 3];
            for &(y, wy) in yt {
                for &(x, wx) in xt {
                    let k = (y * stride + x) * 4;
                    for (ch, v) in rgb.iter_mut().enumerate() {
                        *v += f32::from(raw[k + ch]) * (wx * wy);
                    }
                }
            }
            for ch in 0..3 {
                planes[ch][at] = ((f64::from(rgb[ch] / 255.) - mean[ch]) / std[ch]) as f32;
            }
        }
    };
    std::thread::scope(|scope| {
        for (((r, g), b), ys) in bands {
            let band = &band;
            scope.spawn(move || band([r, g, b], ys));
        }
    });
    out
}

pub fn append(url: &str, ids: &mut Vec<u32>, images: &mut Vec<Image>) -> Result<()> {
    append_within(crate::tuning().max_images(), url, ids, images)
}

fn append_within(
    count: usize,
    url: &str,
    ids: &mut Vec<u32>,
    images: &mut Vec<Image>,
) -> Result<()> {
    ensure!(
        images.len() < count,
        "at most {count} images per request (NANO_MAX_IMAGES)"
    );
    let (prefix, data) = url.split_once(',').unwrap_or_default();
    let format = match prefix {
        "data:image/png;base64" => ImageFormat::Png,
        "data:image/jpeg;base64" => ImageFormat::Jpeg,
        "data:image/webp;base64" => ImageFormat::WebP,
        _ => bail!("expected an inline PNG, JPEG or WebP base64 data URL"),
    };
    let bytes = STANDARD
        .decode(data)
        .map_err(|_| anyhow::anyhow!("invalid image base64"))?;
    ensure!(
        image::guess_format(&bytes).ok() == Some(format),
        "image format mismatch"
    );
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let used: u32 = images.iter().map(|im| im.source_pixels).sum();
    let budget = pixel_total(count) - used;
    let room = |bytes: usize| {
        ensure!(
            RESIDENT.load(Ordering::Relaxed) + bytes <= resident_limit(count),
            "image queue capacity exceeded"
        );
        Ok(())
    };
    let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let known = seen.sizes.get(&digest).copied();
    drop(seen);
    let (width, height, source_pixels, content) = if let Some((w, h, source)) = known {
        ensure!(source <= budget, TOO_MANY_PIXELS);
        room(bytes.len())?;
        (w, h, source, Content::File(bytes, format))
    } else {
        let _guard = DECODER.lock().unwrap_or_else(|e| e.into_inner());
        // Hide codec errors that can include metadata controlled by the sender.
        let (decoded, source) = decode(&bytes, format, budget).map_err(|e| {
            if e.to_string() == TOO_MANY_PIXELS {
                e
            } else {
                anyhow::anyhow!("invalid, animated or oversized image")
            }
        })?;
        let (w, h) = size(decoded.width(), decoded.height())?;
        room(w * h * 3 * size_of::<f32>())?;
        let pixels = normalize(decoded, w, h);
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        seen.insert(digest, (w, h, source));
        (w, h, source, Content::Pixels(pixels))
    };
    RESIDENT.fetch_add(content.bytes(), Ordering::Relaxed);
    let start = ids.len();
    for y in 0..height / GRID {
        ids.extend(std::iter::repeat_n(10, width / GRID));
        ids.push(if y + 1 == height / GRID { 13 } else { 12 });
    }
    images.push(Image {
        key: ImageKey {
            start,
            patch_end: ids.len() - 1, // final separator uses a text embedding
            digest,
        },
        width,
        height,
        content,
        source_pixels,
    });
    Ok(())
}

#[cfg(test)]
pub(crate) fn fixture(w: u32, h: u32) -> String {
    colored_fixture(w, h, [0; 4])
}

#[cfg(test)]
pub(crate) fn colored_fixture(w: u32, h: u32, color: [u8; 4]) -> String {
    use base64::Engine;
    let mut dst = std::io::Cursor::new(Vec::new());
    image::RgbaImage::from_pixel(w, h, image::Rgba(color))
        .write_to(&mut dst, image::ImageFormat::Png)
        .unwrap();
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(dst.into_inner())
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_pixels_and_token_positions() {
        let mut ids = vec![3];
        let mut images = vec![];
        append(&fixture(29, 57), &mut ids, &mut images).unwrap();
        assert_eq!(ids, [3, 10, 10, 12, 10, 10, 12, 10, 10, 13]);
        let img = &images[0];
        assert_eq!((img.key.start, img.key.patch_end), (1, 9));
        assert_eq!((img.width, img.height), (56, 84));
        let pixels = img.pixels().unwrap();
        assert_eq!(pixels.len(), 3 * 56 * 84);
        for (c, x) in pixels.chunks(56 * 84).zip([1.930336, 2.074884, 2.145897]) {
            assert!(c.iter().all(|v| (v - x).abs() < 0.00001));
        }
        assert_eq!(size(3840, 2160).unwrap(), (1540, 868));
        assert_eq!(size(1540, 1540).unwrap(), (1540, 1540));
        assert!(size(16385, 1).is_err());
        assert!(size(4001, 4000).is_err());
    }

    #[test]
    fn image_codecs_and_interpolation() -> Result<()> {
        let src = image::RgbImage::from_fn(2, 1, |x, _| {
            if x == 0 {
                image::Rgb([255, 0, 0])
            } else {
                image::Rgb([0, 255, 0])
            }
        });
        for (format, mime) in [
            (ImageFormat::Png, "png"),
            (ImageFormat::WebP, "webp"),
            (ImageFormat::Jpeg, "jpeg"),
        ] {
            let mut dst = Cursor::new(Vec::new());
            src.write_to(&mut dst, format)?;
            let mut images = vec![];
            append(
                &format!(
                    "data:image/{mime};base64,{}",
                    STANDARD.encode(dst.into_inner())
                ),
                &mut vec![],
                &mut images,
            )?;
            let pixels = images[0].pixels()?;
            assert_eq!(pixels.len(), 3 * 28 * 28);
            assert!(pixels[0] > 1. && pixels[27] < -1.);
        }
        let v = normalize(DynamicImage::ImageRgb8(src), 3, 1);
        assert!((v[1] - (0.5 - 0.48145466) / 0.26862954).abs() < 0.00001);
        Ok(())
    }

    #[test]
    fn repeated_images_wait_for_the_encoder() -> Result<()> {
        // A size of its own, and a gradient that differs in every row.
        let src = image::RgbaImage::from_fn(113, 217, |x, y| {
            image::Rgba([x as u8, y as u8, (x * y) as u8, 255 - (y % 7) as u8])
        });
        let mut dst = Cursor::new(Vec::new());
        src.write_to(&mut dst, ImageFormat::Png)?;
        let file = dst.into_inner();
        let url = format!("data:image/png;base64,{}", STANDARD.encode(&file));
        let (mut ids, mut images) = (vec![], vec![]);
        for _ in 0..2 {
            append(&url, &mut ids, &mut images)?;
        }
        let [first, again] = &images[..] else {
            unreachable!()
        };
        assert!(matches!(&first.content, Content::Pixels(_)));
        assert!(matches!(&again.content, Content::File(bytes, _) if *bytes == file));
        assert_eq!((first.width, first.height), (again.width, again.height));
        assert!(first.key.digest == again.key.digest);
        assert_eq!(first.source_pixels, again.source_pixels);
        assert_eq!(first.pixels()?, again.pixels()?);
        // The totals still apply to an image that is not decoded.
        images[0].source_pixels = 2 * MAX_PIXELS - images[1].source_pixels - 1;
        let err = append(&url, &mut ids, &mut images).unwrap_err();
        assert_eq!(err.to_string(), TOO_MANY_PIXELS);
        let mut seen = Seen::default();
        for i in 0..Seen::LIMIT + 3 {
            let mut digest = [0; 32];
            digest[..8].copy_from_slice(&i.to_le_bytes());
            seen.insert(digest, (28, 28, 1));
            seen.insert(digest, (28, 28, 1));
        }
        assert_eq!(
            (seen.sizes.len(), seen.order.len()),
            (Seen::LIMIT, Seen::LIMIT)
        );
        assert!(!seen.sizes.contains_key(&[0; 32]));
        Ok(())
    }

    #[test]
    fn webp_requires_complete_container_and_matching_frame() -> Result<()> {
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::new_rgba8(32, 24).write_to(&mut buf, ImageFormat::WebP)?;
        let mut bytes = buf.into_inner();
        assert_eq!(webp_frame(&bytes)?, (32, 24));
        decode(&bytes, ImageFormat::WebP, MAX_PIXELS)?;
        bytes.extend_from_slice(b"EXIF");
        let size = (bytes.len() - 8) as u32;
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        assert!(decode(&bytes, ImageFormat::WebP, MAX_PIXELS).is_err());
        Ok(())
    }

    #[test]
    fn reject_bad_images_without_echoing_content() {
        let url = fixture(3, 3);
        let mut images = vec![];
        let mut ids = vec![];
        for bad in [
            "file:///tmp/secret",
            "https://example.org/secret",
            "data:image/png;base64,secret!",
            "data:image/png;base64,YQ==",
            "data:image/gif;base64,YQ==",
            &url.replace("png", "jpeg"),
        ] {
            let err = append(bad, &mut ids, &mut images).unwrap_err();
            assert!(!format!("{err:#}").contains("secret"));
        }
        assert!(images.is_empty() && ids.is_empty());
        for _ in 0..4 {
            append(&url, &mut ids, &mut images).unwrap();
        }
        assert!(append(&url, &mut ids, &mut images).is_err());
        assert_eq!(images.len(), 4);
    }

    #[test]
    fn raised_image_count_scales_the_totals() {
        assert_eq!((pixel_total(4), resident_limit(4)), (32_000_000, 512 << 20));
        assert_eq!(pixel_total(MAX_IMAGES), 4_096_000_000);
        assert_eq!(resident_limit(100), 2800 << 20);
        assert!(resident_limit(100) >= 100 * 1540 * 1540 * 3 * size_of::<f32>());
        let (mut ids, mut images) = (vec![], vec![]);
        // 12 megapixels each: the default total stops the third.
        let photo = fixture(4000, 3000);
        for _ in 0..2 {
            append_within(4, &photo, &mut ids, &mut images).unwrap();
        }
        let err = append_within(4, &photo, &mut ids, &mut images).unwrap_err();
        assert_eq!(err.to_string(), TOO_MANY_PIXELS);
        append_within(100, &photo, &mut ids, &mut images).unwrap();
        let small = fixture(3, 3);
        while images.len() < 100 {
            append_within(100, &small, &mut ids, &mut images).unwrap();
        }
        assert!(
            images
                .windows(2)
                .all(|w| w[0].key.patch_end < w[1].key.start)
        );
        let err = append_within(100, &small, &mut ids, &mut images).unwrap_err();
        assert!(err.to_string().contains("at most 100 images"));
    }
}
