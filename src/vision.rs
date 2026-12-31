//! Native image projection, called only by the owner of the CUDA engine.
use crate::{
    engine::check,
    images::{GRID, Image},
    weights::Plan,
};
use anyhow::{Result, ensure};
use std::{
    ffi::{c_char, c_void},
    ops::Range,
    path::PathBuf,
    ptr,
};

const D: usize = 3072;

unsafe extern "C" {
    fn nc_vision_open(
        out: *mut *mut c_void,
        bytes: usize,
        offsets: *const u64,
        fused: bool,
    ) -> *const c_char;
    fn nc_vision_copy(
        ctx: *mut c_void,
        offset: usize,
        src: *const u8,
        bytes: usize,
    ) -> *const c_char;
    fn nc_vision_encode(
        ctx: *mut c_void,
        pixels: *const f32,
        width: i32,
        height: i32,
        out: *mut u16,
    ) -> *const c_char;
    fn nc_vision_release(ctx: *mut c_void);
    fn nc_vision_close(ctx: *mut c_void);
}

#[derive(Default)]
pub struct Encoder {
    dir: PathBuf,
    handle: *mut c_void,
}

impl Drop for Encoder {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { nc_vision_close(self.handle) };
        }
    }
}

struct Work(*mut c_void);

impl Drop for Work {
    fn drop(&mut self) {
        unsafe { nc_vision_release(self.0) };
    }
}

impl Encoder {
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            handle: ptr::null_mut(),
        }
    }

    fn load(&self, cancelled: &impl Fn() -> bool) -> Result<Self> {
        let (plan, offsets) = Plan::vision(&self.dir)?;
        let mut loading = Self::new(self.dir.clone());
        unsafe {
            check(nc_vision_open(
                &mut loading.handle,
                plan.bytes as usize,
                offsets.as_ptr(),
                crate::tuning().gb10_vision,
            ))?;
            plan.upload(|offset, data| {
                ensure!(!cancelled(), "image request cancelled");
                check(nc_vision_copy(
                    loading.handle,
                    offset as usize,
                    data.as_ptr(),
                    data.len(),
                ))
            })?;
        }
        Ok(loading)
    }

    pub fn project(
        &mut self,
        images: &[Image],
        ids: &[u32],
        cancelled: impl Fn() -> bool,
    ) -> Result<Projected> {
        let mut projected = Projected::layout(images, ids)?;
        // Keep the new allocation local until the first projection succeeds.
        // A failed upload or scratch allocation returns memory to text clients.
        let loading = self
            .handle
            .is_null()
            .then(|| self.load(&cancelled))
            .transpose()?;
        let handle = loading.as_ref().unwrap_or(self).handle;
        // Text requests get the work buffer back, also after an error.
        let _work = Work(handle);
        let mut dst = projected.rows.as_mut_slice();
        // Decode the images that were not decoded on receipt, a few at a time.
        for group in images.chunks(8) {
            ensure!(!cancelled(), "image request cancelled");
            let pixels = std::thread::scope(|scope| {
                let decoding: Vec<_> = group
                    .iter()
                    .map(|im| scope.spawn(move || im.pixels()))
                    .collect();
                decoding
                    .into_iter()
                    .map(|t| t.join().expect("image decoder panicked"))
                    .collect::<Result<Vec<_>>>()
            })?;
            for (im, pixels) in group.iter().zip(pixels) {
                ensure!(!cancelled(), "image request cancelled");
                ensure!(
                    pixels.len() == im.width * im.height * 3,
                    "invalid image geometry"
                );
                let (rows, remaining) =
                    dst.split_at_mut((im.width / GRID) * (im.height / GRID) * D);
                // Both slices match the checked geometry. The device consumes
                // input and copies all result rows to host before returning.
                unsafe {
                    check(nc_vision_encode(
                        handle,
                        pixels.as_ptr(),
                        im.width as i32,
                        im.height as i32,
                        rows.as_mut_ptr(),
                    ))?;
                }
                ensure!(
                    rows.iter().all(|v| v & 0x7f80 != 0x7f80),
                    "non-finite image features"
                );
                dst = remaining;
            }
        }
        ensure!(!cancelled(), "image request cancelled");
        if let Some(loading) = loading {
            *self = loading;
        }
        Ok(projected)
    }
}

pub struct Projected {
    positions: Vec<u32>,
    rows: Vec<u16>,
}

impl Projected {
    pub(crate) fn layout(images: &[Image], ids: &[u32]) -> Result<Self> {
        let mut positions = vec![];
        let mut cursor = 0;
        for im in images {
            ensure!(
                im.key.start >= cursor
                    && im.key.start < ids.len()
                    && [im.width, im.height]
                        .iter()
                        .all(|&x| (GRID..=1540).contains(&x) && x.is_multiple_of(GRID)),
                "invalid image geometry"
            );
            cursor = im.key.start;
            for y in 0..im.height / GRID {
                let end = cursor + im.width / GRID;
                ensure!(
                    end < ids.len()
                        && ids[cursor..end].iter().all(|&t| t == 10)
                        && ids[end] == if y + 1 == im.height / GRID { 13 } else { 12 },
                    "invalid image positions"
                );
                positions.extend(cursor as u32..end as u32);
                cursor = end + 1;
            }
        }
        Ok(Self {
            rows: vec![0; D * positions.len()],
            positions,
        })
    }

    /// Add later images, and forget the rows before `start`.
    pub fn append(&mut self, next: Self, start: usize) {
        let done = self.positions.partition_point(|&p| (p as usize) < start);
        self.positions.drain(..done);
        self.rows.drain(..D * done);
        self.positions.extend(next.positions);
        self.rows.extend(next.rows);
    }

    pub fn block(&self, segment: Range<usize>) -> (&[u32], &[u16]) {
        // MTP pairs hidden[p] with embedding[p+1], even across a block
        // boundary. The last row may be needed again as the next target.
        let start = self
            .positions
            .partition_point(|&p| (p as usize) < segment.start);
        let stop = self
            .positions
            .partition_point(|&p| (p as usize) <= segment.end);
        (
            &self.positions[start..stop],
            &self.rows[D * start..D * stop],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_block_includes_lookahead_and_skips_breaks() -> Result<()> {
        let mut ids = vec![1; 2047];
        let mut images = vec![];
        crate::images::append(&crate::images::fixture(56, 56), &mut ids, &mut images)?;
        crate::images::append(&crate::images::fixture(28, 28), &mut ids, &mut images)?;
        let mut projected = Projected::layout(&images, &ids)?;
        assert_eq!(projected.positions, [2047, 2048, 2050, 2051, 2053]);
        for (i, row) in projected.rows.chunks_mut(3072).enumerate() {
            row.fill(i as u16);
        }
        let (pos, rows) = projected.block(0..2048);
        assert_eq!(pos, [2047, 2048]);
        assert_eq!(rows.len(), 6144);
        assert_eq!(rows[6143], 1);
        let (pos, rows) = projected.block(2048..ids.len());
        assert_eq!(pos, [2048, 2050, 2051, 2053]);
        assert_eq!(rows.len(), 4 * 3072);
        assert_eq!(rows[0], 1);
        assert_eq!(rows.last(), Some(&4));
        // Images can also arrive one by one.
        let mut parts = Projected::layout(&images[..1], &ids)?;
        parts.append(Projected::layout(&images[1..], &ids)?, 0);
        assert_eq!(parts.positions, projected.positions);
        assert_eq!(parts.rows.len(), projected.rows.len());
        projected.append(Projected::layout(&[], &ids)?, 2050);
        assert_eq!(projected.positions, [2050, 2051, 2053]);
        assert_eq!((projected.rows.len(), projected.rows[0]), (3 * D, 2));
        ids[2050] = 12;
        assert!(Projected::layout(&images, &ids).is_err());
        Ok(())
    }
}
