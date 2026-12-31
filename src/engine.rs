use crate::{
    generation::SparseDraft,
    weights::{Layer, Plan},
};
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    ffi::{CStr, c_char, c_void},
    fs::File,
    io::Read,
    ptr,
};

pub const SLOTS: usize = 8;
pub const VERIFY: usize = 8;
pub(crate) type Checkpoints = [usize; 6];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillMode {
    Standard,
    Resume,
    ColdPair,
}

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct Staged {
    pub proposal: u32,
    pub first: i32,
    pub second: i32,
    pub sparse: i32,
}
const _: () = assert!(size_of::<Staged>() == 16);

#[derive(Clone, Copy, Debug, Default)]
pub struct Decoding {
    pub min_tokens: usize,
    pub(crate) temperature: f32,
    pub(crate) seed: u64,
    pub(crate) top_k: i32,
    pub(crate) top_p: f64,
    // Zero unless the target sampler applies it, see Controls::fast_min_p.
    pub(crate) min_p: f32,
}

impl Decoding {
    pub fn new(
        temperature: Option<f64>,
        seed: Option<i64>,
        top_k: Option<i64>,
        top_p: Option<f64>,
    ) -> Result<Self> {
        let top_k = match top_k {
            None | Some(-1 | 0) => 262144,
            Some(k @ 1..=262144) => k as i32,
            _ => bail!("top_k must be -1, 0 or an integer from 1 to 262144"),
        };
        let top_p = top_p.unwrap_or(1.0);
        ensure!(
            (0.0..=1.0).contains(&top_p),
            "top_p must be between 0 and 1"
        );
        let temperature = temperature.unwrap_or_default();
        ensure!(
            (0.0..=2.0).contains(&temperature),
            "temperature must be between 0 and 2"
        );
        if temperature == 0.0 {
            return Ok(Self::default());
        }
        let temperature = temperature as f32;
        ensure!(temperature > 0.0, "temperature too small for FP32");
        // Generate once per request. A cached prompt must not reuse a prior draw.
        let seed = match seed {
            Some(value) => value as u64,
            None => {
                let mut bytes = [0; 8];
                File::open("/dev/urandom")?.read_exact(&mut bytes)?;
                u64::from_ne_bytes(bytes)
            }
        };
        Ok(Self {
            temperature,
            seed,
            top_k,
            top_p,
            min_p: 0.,
            min_tokens: 0,
        })
    }

    #[cfg(test)]
    pub fn greedy(min_tokens: usize) -> Self {
        Self {
            min_tokens,
            ..Self::default()
        }
    }
}

unsafe extern "C" {
    fn nc_open(
        handle: *mut *mut c_void,
        bytes: u64,
        layers: *const Layer,
        top: *const u64,
        context: usize,
        reserved: usize,
        banks: i32,
        tail: bool,
        fast_top_k: bool,
        fused_prefill: bool,
        native_expert: bool,
        gb10_kernels: bool,
        shared_int4: bool,
        gb10_pipeline: bool,
        gb10_fusion: bool,
        gb10_projections: bool,
        gb10_decode_attention: bool,
        sparse_w2: bool,
        variant: i32,
        precise: i32,
        native_mx8: bool,
    ) -> *const c_char;
    #[cfg(test)]
    fn nc_precise(handle: *mut c_void, mask: i32) -> *const c_char;
    #[cfg(test)]
    fn nc_trials(
        handle: *mut c_void,
        fast_top_k: bool,
        fused_prefill: bool,
        native_expert: bool,
        gb10_kernels: bool,
        shared_int4: bool,
        gb10_pipeline: bool,
        gb10_fusion: bool,
        gb10_projections: bool,
        gb10_decode_attention: bool,
    ) -> *const c_char;
    #[cfg(test)]
    fn nc_group_trial(handle: *mut c_void, variant: i32) -> *const c_char;
    #[cfg(test)]
    fn nc_suffix_trial(handle: *mut c_void, parallel: bool) -> *const c_char;
    #[cfg(test)]
    fn nc_prefill_logits(
        handle: *mut c_void,
        slot: usize,
        out: *mut u32,
        count: usize,
    ) -> *const c_char;
    #[cfg(all(test, not(any(feature = "long-context", feature = "paged-context"))))]
    fn nc_draft_rows(handle: *mut c_void, slot: usize, out: *mut u16, rows: usize)
    -> *const c_char;
    fn nc_snapshot_bytes() -> usize;
    #[cfg(feature = "paged-context")]
    fn nc_paged_bytes() -> usize;
    fn nc_memory_budget(
        bytes: u64,
        layers: *const Layer,
        sessions: usize,
        banks: i32,
        sparse_w2: bool,
        out: *mut MemoryBudget,
    ) -> *const c_char;
    #[cfg(feature = "paged-context")]
    fn nc_reclaim(handle: *mut c_void, slot: usize, cached: bool) -> *const c_char;
    fn nc_copy(handle: *mut c_void, offset: u64, data: *const u8, bytes: usize) -> *const c_char;
    fn nc_prepare(handle: *mut c_void) -> *const c_char;
    #[cfg(test)]
    fn nc_variant(handle: *mut c_void) -> i32;
    #[cfg(test)]
    fn nc_pair_limit(handle: *mut c_void, limit: i32) -> *const c_char;
    #[cfg(test)]
    fn nc_configure(handle: *mut c_void, variant: i32) -> *const c_char;
    #[cfg(test)]
    fn nc_full_score(
        handle: *mut c_void,
        token: u32,
        best: *mut i32,
        logprob: *mut f32,
    ) -> *const c_char;
    fn nc_prefill(
        handle: *mut c_void,
        ids: *const u32,
        len: usize,
        mode: i32,
        result: *mut i32,
        min_tokens: usize,
        logprobs: *mut f32,
        temperature: f32,
        seed: u64,
        top_k: i32,
        top_p: f64,
        min_p: f32,
    ) -> *const c_char;
    fn nc_step(handle: *mut c_void, token: u32, result: *mut i32) -> *const c_char;
    fn nc_verify(
        handle: *mut c_void,
        token: u32,
        batch: i32,
        out: *mut u32,
        count: *mut i32,
        proposed: *mut i32,
    ) -> *const c_char;
    fn nc_part(
        handle: *mut c_void,
        slot: usize,
        ids: *const u32,
        len: usize,
        minimum: usize,
        start: usize,
        resume: i32,
        scores: *mut f32,
        result: *mut i32,
        temperature: f32,
        seed: u64,
        top_k: i32,
        top_p: f64,
        stop: usize,
        positions: *const u32,
        visual: *const u16,
        count: usize,
        cold_pair: bool,
        min_p: f32,
    ) -> *const c_char;
    fn nc_clone_prefix(
        handle: *mut c_void,
        from: usize,
        to: usize,
        length: usize,
        n: usize,
        ms: *mut f32,
    ) -> *const c_char;
    fn nc_checkpoints(
        handle: *mut c_void,
        slot: usize,
        lengths: *mut usize,
        count: usize,
    ) -> *const c_char;
    #[cfg(test)]
    fn nc_plan_checkpoints(
        lengths: *mut usize,
        count: usize,
        start: usize,
        n: usize,
        tail: bool,
    ) -> bool;
    fn nc_group_prefill(
        handle: *mut c_void,
        size: usize,
        slots: *const usize,
        ids: *const u32,
        lengths: *const usize,
        minimum: *const usize,
        out: *mut i32,
    ) -> *const c_char;
    fn nc_decode(
        handle: *mut c_void,
        size: usize,
        slots: *const usize,
        tokens: *const u32,
        remaining: *const usize,
        output: *mut u32,
        count: *mut i32,
        proposed: *mut i32,
        staged: *mut Staged,
        drafts: *const SparseDraft,
        wide: bool,
    ) -> *const c_char;
    fn nc_commit_pairs(
        handle: *mut c_void,
        size: usize,
        slots: *const usize,
        counts: *const i32,
    ) -> *const c_char;
    fn nc_close(handle: *mut c_void);
    #[cfg(test)]
    fn nc_sampler_fixture(handle: *mut *mut c_void, token: u32) -> *const c_char;
    fn nc_select(
        handle: *mut c_void,
        row: usize,
        options: crate::generation::Options,
        mask: *const u32,
        bias: *const f32,
        history: *const u32,
        result: *mut crate::generation::Selection,
        partial: bool,
        upload_ns: *mut u64,
    ) -> *const c_char;
}

// Numeric values match Mode in cuda/engine.cu.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
#[repr(i32)]
pub enum Mode {
    Reference = 0,
    Bf16 = 1,
    Q8 = 2,
    Eager = 3,
    Mtp1 = 4,
    Mtp2 = 5,
    Mtp3 = 6,
    #[default]
    Mtp = 7,
    Fp4 = 8,
    Fp4q8 = 9,
}

impl Mode {
    pub fn depth(self) -> usize {
        match self {
            Self::Mtp1 => 1,
            Self::Mtp2 => 2,
            Self::Mtp3 | Self::Mtp => 3,
            Self::Fp4 => VERIFY - 1,
            _ => 0,
        }
    }

    pub fn target(self) -> Self {
        match self {
            Self::Fp4 => Self::Fp4q8,
            mode if mode.depth() > 0 => Self::Q8,
            mode => mode,
        }
    }
}

pub(crate) fn check(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // All errors are static C strings from CUDA or the native backend.
        bail!(
            "CUDA: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(())
}

pub struct Engine(*mut c_void, bool, crate::vision::Encoder);

pub fn snapshot_bytes() -> usize {
    // Size of the CUDA struct including any padding in this build.
    unsafe { nc_snapshot_bytes() }
}

#[repr(C)]
#[derive(Default, Serialize)]
pub struct MemoryBudget {
    pub fixed_bytes: u64,
    pub session_bytes: u64,
    pub cache_bytes: u64,
    pub margin_bytes: u64,
    pub required_bytes: u64,
}

pub fn memory_budget(plan: &Plan, sessions: usize) -> Result<MemoryBudget> {
    ensure!(
        plan.layers.len() == 74 && size_of::<Layer>() == 168,
        "invalid GPU descriptors"
    );
    let mut budget = MemoryBudget::default();
    unsafe {
        check(nc_memory_budget(
            plan.bytes,
            plan.layers.as_ptr(),
            sessions,
            crate::tuning().banks() as i32,
            crate::tuning().gb10_sparse_w2,
            &mut budget,
        ))?;
    }
    Ok(budget)
}

#[cfg(feature = "paged-context")]
pub fn paged_bytes() -> usize {
    // This counter belongs to the process; metrics never access the engine.
    unsafe { nc_paged_bytes() }
}

#[cfg(test)]
pub(crate) fn plan_checkpoints(lengths: &mut Checkpoints, start: usize, n: usize) {
    plan_prefix(lengths, start, n, false);
}

#[cfg(test)]
pub(crate) fn plan_prefix(lengths: &mut Checkpoints, start: usize, n: usize, tail: bool) {
    // Same host-only policy as nc_part, without creating a GPU context.
    assert!(unsafe { nc_plan_checkpoints(lengths.as_mut_ptr(), lengths.len(), start, n, tail) });
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Also valid for a null or partially initialized handle.
        unsafe { nc_close(self.0) }
    }
}

impl Engine {
    #[cfg(feature = "paged-context")]
    pub fn reclaim(&mut self, slot: usize, cached: bool) -> Result<()> {
        unsafe { check(nc_reclaim(self.0, slot, cached)) }
    }

    #[cfg(test)]
    pub(crate) fn set_group_trial(&mut self, variant: i32) -> Result<()> {
        unsafe { check(nc_group_trial(self.0, variant)) }
    }

    #[cfg(test)]
    pub(crate) fn set_suffix_trial(&mut self, parallel: bool) -> Result<()> {
        unsafe { check(nc_suffix_trial(self.0, parallel)) }
    }

    #[cfg(test)]
    pub(crate) fn prefill_logits(&mut self) -> Result<Vec<u32>> {
        self.slot_logits(0)
    }

    #[cfg(test)]
    pub(crate) fn slot_logits(&mut self, slot: usize) -> Result<Vec<u32>> {
        let mut bits = vec![0; 262144];
        unsafe {
            check(nc_prefill_logits(
                self.0,
                slot,
                bits.as_mut_ptr(),
                bits.len(),
            ))?
        };
        Ok(bits)
    }

    #[cfg(all(test, not(any(feature = "long-context", feature = "paged-context"))))]
    pub(crate) fn draft_rows(&mut self, slot: usize, rows: usize) -> Result<Vec<u16>> {
        ensure!((1..=2048).contains(&rows), "invalid draft row count");
        let mut bits = vec![0; rows * 640];
        unsafe { check(nc_draft_rows(self.0, slot, bits.as_mut_ptr(), rows))? };
        Ok(bits)
    }

    #[cfg(test)]
    pub(crate) fn set_trials(&mut self, settings: crate::Tuning) -> Result<()> {
        unsafe {
            check(nc_trials(
                self.0,
                settings.fast_top_k,
                settings.fused_prefill,
                settings.native_expert,
                settings.gb10_kernels,
                settings.shared_int4,
                settings.gb10_pipeline,
                settings.gb10_fusion,
                settings.gb10_projections,
                settings.gb10_decode_attention,
            ))
        }
    }

    #[cfg(test)]
    pub(crate) fn set_precise(&mut self, mask: i32) -> Result<()> {
        unsafe { check(nc_precise(self.0, mask)) }
    }

    #[cfg(test)]
    pub(crate) fn set_partial(&mut self, enabled: bool) {
        self.1 = enabled;
    }

    #[cfg(test)]
    pub fn sampler_fixture() -> Result<Self> {
        let mut engine = Self(ptr::null_mut(), false, Default::default());
        engine.prefer_token(2)?;
        Ok(engine)
    }

    #[cfg(test)]
    pub fn prefer_token(&mut self, token: u32) -> Result<()> {
        // The fixture uses the same ownership and cleanup as nc_open.
        unsafe { check(nc_sampler_fixture(&mut self.0, token)) }
    }

    pub fn select(
        &mut self,
        row: usize,
        options: crate::generation::Options,
        mask: Option<&[u32]>,
        bias: Option<&[f32]>,
        history: Option<&[u32]>,
    ) -> Result<crate::generation::Selection> {
        ensure!(
            row < SLOTS
                && mask.is_none_or(|m| m.len() == 8192)
                && bias.is_none_or(|b| b.len() == 262144)
                && history.is_none_or(|h| h.len() == 262144),
            "invalid sampler buffers"
        );
        let mut result = crate::generation::Selection::default();
        let mut upload_ns = 0;
        // The target row belongs to the immediately preceding engine call.
        // nc_select consumes all input buffers and returns the selected ID synchronously.
        unsafe {
            check(nc_select(
                self.0,
                row,
                options,
                mask.map_or(ptr::null(), <[u32]>::as_ptr),
                bias.map_or(ptr::null(), <[f32]>::as_ptr),
                history.map_or(ptr::null(), <[u32]>::as_ptr),
                &mut result,
                self.1,
                &mut upload_ns,
            ))?;
        }
        if mask.is_some() || bias.is_some() || history.is_some() {
            crate::metrics::CUDA_UPLOAD.observe(upload_ns);
        }
        Ok(result)
    }

    #[cfg(test)]
    pub fn pair_limit(&mut self, limit: i32) -> Result<()> {
        unsafe { check(nc_pair_limit(self.0, limit)) }
    }

    #[cfg(test)]
    pub fn variant(&self) -> i32 {
        unsafe { nc_variant(self.0) }
    }

    #[cfg(test)]
    pub fn configure(&mut self, variant: i32) -> Result<()> {
        unsafe { check(nc_configure(self.0, variant)) }
    }

    #[cfg(test)]
    pub fn full_score(&mut self, token: u32) -> Result<(u32, f32)> {
        let mut best = -1;
        let mut prob = 0.;
        unsafe {
            check(nc_full_score(self.0, token, &mut best, &mut prob))?;
        }
        Ok((best as u32, prob))
    }

    pub fn load(plan: &Plan) -> Result<Self> {
        Self::load_reserved(plan, 1)
    }

    pub fn load_reserved(plan: &Plan, reserved: usize) -> Result<Self> {
        ensure!(
            plan.layers.len() == 74 && size_of::<Layer>() == 168,
            "invalid GPU descriptors"
        );
        let mut engine = Self(
            ptr::null_mut(),
            crate::tuning().partial,
            crate::vision::Encoder::new(plan.dir.clone()),
        );
        // nc_open copies the host descriptors. nc_copy consumes the borrowed
        // staging buffer synchronously, including on the last chunk.
        unsafe {
            check(nc_open(
                &mut engine.0,
                plan.bytes,
                plan.layers.as_ptr(),
                plan.model.as_ptr(),
                crate::CONTEXT,
                reserved,
                crate::tuning().banks() as i32,
                crate::tuning().prefix == crate::PrefixPolicy::Tail,
                crate::tuning().fast_top_k,
                crate::tuning().fused_prefill,
                crate::tuning().native_expert,
                crate::tuning().gb10_kernels,
                crate::tuning().shared_int4,
                crate::tuning().gb10_pipeline,
                crate::tuning().gb10_fusion,
                crate::tuning().gb10_projections,
                crate::tuning().gb10_decode_attention,
                crate::tuning().gb10_sparse_w2,
                crate::tuning().q8_decode.variant(),
                crate::tuning().precise_mask(),
                crate::tuning().native_mx8,
            ))?;
            plan.upload(|offset, bytes| {
                check(nc_copy(engine.0, offset, bytes.as_ptr(), bytes.len()))
            })?;
            check(nc_prepare(engine.0))?;
        }
        Ok(engine)
    }

    pub(crate) fn clone_prefix(
        &mut self,
        from: usize,
        to: usize,
        length: usize,
        n: usize,
    ) -> Result<()> {
        let mut ms = 0.0;
        unsafe {
            check(nc_clone_prefix(self.0, from, to, length, n, &mut ms))?;
        }
        crate::metrics::PREFIX_COPY.observe((ms as f64 * 1_000_000.0) as u64);
        Ok(())
    }

    pub(crate) fn checkpoints(&self, slot: usize) -> Result<Checkpoints> {
        let mut lengths = Checkpoints::default();
        unsafe {
            check(nc_checkpoints(
                self.0,
                slot,
                lengths.as_mut_ptr(),
                lengths.len(),
            ))?;
        }
        Ok(lengths)
    }

    // Reference path for GPU tests that iterate the original block plan.
    #[cfg(test)]
    pub fn prefill_part(
        &mut self,
        slot: usize,
        ids: &[u32],
        decoding: Decoding,
        start: usize,
        resume: bool,
        scores: &mut [f32],
    ) -> Result<Option<u32>> {
        ensure!(start <= ids.len(), "invalid prefix offset");
        let end = crate::scheduler::prefill_end(start, ids.len());
        self.prefill_segment(slot, ids, decoding, start..end, resume, scores)
    }

    pub(crate) fn encoder(&mut self) -> &mut crate::vision::Encoder {
        &mut self.2
    }

    #[cfg(test)]
    pub(crate) fn prefill_segment(
        &mut self,
        slot: usize,
        ids: &[u32],
        decoding: Decoding,
        segment: std::ops::Range<usize>,
        resume: bool,
        scores: &mut [f32],
    ) -> Result<Option<u32>> {
        let mode = if resume {
            PrefillMode::Resume
        } else {
            PrefillMode::Standard
        };
        self.prefill_input(slot, (ids, None), decoding, segment, mode, scores)
    }

    pub(crate) fn prefill_input(
        &mut self,
        slot: usize,
        (ids, visual): (&[u32], Option<&crate::vision::Projected>),
        decoding: Decoding,
        segment: std::ops::Range<usize>,
        mode: PrefillMode,
        scores: &mut [f32],
    ) -> Result<Option<u32>> {
        ensure!(slot < SLOTS, "invalid GPU slot");
        ensure!(
            segment.start <= segment.end && segment.end <= ids.len(),
            "invalid segment"
        );
        let (positions, rows) = visual.map(|p| p.block(segment.clone())).unwrap_or_default();
        ensure!(
            scores.is_empty() || scores.len() == ids.len(),
            "invalid score buffer"
        );
        let mut result = -1;
        // The driver copies the prompt into per-session storage and returns
        // all scores for this block before relinquishing the host buffers.
        unsafe {
            check(nc_part(
                self.0,
                slot,
                ids.as_ptr(),
                ids.len(),
                decoding.min_tokens,
                segment.start,
                (mode == PrefillMode::Resume).into(),
                if scores.is_empty() {
                    ptr::null_mut()
                } else {
                    scores.as_mut_ptr()
                },
                &mut result,
                decoding.temperature,
                decoding.seed,
                decoding.top_k,
                decoding.top_p,
                segment.end,
                positions.as_ptr(),
                rows.as_ptr(),
                positions.len(),
                mode == PrefillMode::ColdPair && visual.is_none(),
                decoding.min_p,
            ))?;
        }
        Ok((result >= 0).then_some(result as u32))
    }

    #[cfg(test)]
    pub fn decode_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        remaining: &[usize],
    ) -> Result<Vec<Vec<u32>>> {
        Ok(self.decode_measured(slots, tokens, remaining)?.0)
    }

    pub(crate) fn group_prefill(&mut self, inputs: &[(usize, &[u32], usize)]) -> Result<Vec<u32>> {
        let n = inputs.len();
        ensure!(
            crate::CONTEXT == 270336 && (2..=SLOTS).contains(&n),
            "invalid prefill group"
        );
        let mut slots = [0; SLOTS];
        let mut lengths = [0; SLOTS];
        let mut minimum = [0; SLOTS];
        let mut out = [-1; SLOTS];
        let mut ids = Vec::new();
        for (i, &(slot, prompt, min)) in inputs.iter().enumerate() {
            ensure!(
                slot < SLOTS && !slots[..i].contains(&slot),
                "invalid prefill slot"
            );
            ensure!(
                !prompt.is_empty() && prompt.len() <= 2048 - ids.len(),
                "invalid group length"
            );
            slots[i] = slot;
            lengths[i] = prompt.len();
            minimum[i] = min;
            ids.extend_from_slice(prompt);
        }
        // All pointers are valid through the synchronous call. The C++ side
        // validates every segment before retiring any existing checkpoint.
        unsafe {
            check(nc_group_prefill(
                self.0,
                n,
                slots.as_ptr(),
                ids.as_ptr(),
                lengths.as_ptr(),
                minimum.as_ptr(),
                out.as_mut_ptr(),
            ))?;
        }
        ensure!(
            out[..n].iter().all(|id| (0..262144).contains(id)),
            "invalid first token"
        );
        Ok(out[..n].iter().map(|&id| id as u32).collect())
    }

    pub(crate) fn stage(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        drafts: &[SparseDraft],
    ) -> Result<Vec<Staged>> {
        let n = slots.len();
        ensure!(
            (1..=SLOTS / 2).contains(&n)
                && n == tokens.len()
                && (drafts.is_empty() || drafts.len() == n),
            "invalid verifier width"
        );
        let mut rows = vec![Staged::default(); n];
        // nc_decode computes two target rows per slot; nc_commit_pairs must
        // follow before the next engine step. Only nc_select may intervene.
        unsafe {
            check(nc_decode(
                self.0,
                n,
                slots.as_ptr(),
                tokens.as_ptr(),
                [2; SLOTS].as_ptr(),
                ptr::null_mut(),
                [0; SLOTS].as_mut_ptr(),
                &mut 0,
                rows.as_mut_ptr(),
                if drafts.is_empty() {
                    ptr::null()
                } else {
                    drafts.as_ptr()
                },
                false,
            ))?;
        }
        Ok(rows)
    }

    pub(crate) fn commit_pairs(&mut self, slots: &[usize], counts: &[i32]) -> Result<()> {
        ensure!(slots.len() == counts.len(), "missing verifier lengths");
        unsafe {
            check(nc_commit_pairs(
                self.0,
                slots.len(),
                slots.as_ptr(),
                counts.as_ptr(),
            ))
        }
    }

    #[cfg(test)]
    pub fn decode_measured(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        remaining: &[usize],
    ) -> Result<(Vec<Vec<u32>>, usize)> {
        self.decode_targets(slots, tokens, remaining, false)
    }

    pub(crate) fn decode_targets(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        remaining: &[usize],
        wide: bool,
    ) -> Result<(Vec<Vec<u32>>, usize)> {
        let n = slots.len();
        ensure!(
            (1..=SLOTS).contains(&n) && tokens.len() == n && remaining.len() == n,
            "invalid GPU batch"
        );
        ensure!(
            !wide || (crate::CONTEXT == 270336 && n == SLOTS && remaining.iter().all(|&v| v >= 2)),
            "invalid wide verifier"
        );
        let mut out = [0; 2 * SLOTS];
        let mut counts = [0; SLOTS];
        let mut proposed = 0;
        // Only native eight-session pairs can return more than SLOTS tokens.
        unsafe {
            check(nc_decode(
                self.0,
                n,
                slots.as_ptr(),
                tokens.as_ptr(),
                remaining.as_ptr(),
                out.as_mut_ptr(),
                counts.as_mut_ptr(),
                &mut proposed,
                ptr::null_mut(),
                ptr::null(),
                wide,
            ))?;
        }
        ensure!(!wide || proposed == SLOTS as i32, "missing wide proposals");
        let mut groups = Vec::with_capacity(n);
        let mut cursor = 0;
        for i in 0..n {
            let length = counts[i] as usize;
            let max = if n == 1 { VERIFY } else { 2 };
            ensure!(
                (1..=max).contains(&length)
                    && length <= remaining[i]
                    && cursor + length <= if wide { out.len() } else { SLOTS },
                "invalid accepted prefix"
            );
            groups.push(out[cursor..cursor + length].to_vec());
            cursor += length;
        }
        ensure!(
            proposed >= 0 && cursor - n <= proposed as usize,
            "invalid draft count"
        );
        Ok((groups, proposed as usize))
    }
    pub fn prefill(
        &mut self,
        tokens: &[u32],
        mode: Mode,
        decoding: Decoding,
        scores: &mut [f32],
    ) -> Result<u32> {
        ensure!(
            scores.is_empty() || scores.len() == tokens.len(),
            "invalid logprob buffer"
        );
        let mut result = -1;
        // nc_prefill consumes all IDs before returning and resets both caches.
        unsafe {
            check(nc_prefill(
                self.0,
                tokens.as_ptr(),
                tokens.len(),
                mode as i32,
                &mut result,
                decoding.min_tokens,
                if scores.is_empty() {
                    ptr::null_mut()
                } else {
                    scores.as_mut_ptr()
                },
                decoding.temperature,
                decoding.seed,
                decoding.top_k,
                decoding.top_p,
                decoding.min_p,
            ))?;
        }
        Ok(result as u32)
    }
    pub fn next(&mut self, token: u32) -> Result<u32> {
        let mut result = -1;
        unsafe {
            check(nc_step(self.0, token, &mut result))?;
        }
        Ok(result as u32)
    }
    pub fn verify(
        &mut self,
        token: u32,
        batch: usize,
        out: &mut [u32; VERIFY],
    ) -> Result<(usize, usize)> {
        ensure!((2..=VERIFY).contains(&batch), "invalid verifier batch");
        let mut count = 0;
        let mut proposed = 0;
        // The verifier emits at most batch tokens including the correction.
        unsafe {
            check(nc_verify(
                self.0,
                token,
                batch as i32,
                out.as_mut_ptr(),
                &mut count,
                &mut proposed,
            ))?;
        }
        ensure!(
            (0..batch as i32).contains(&proposed) && (1..=proposed + 1).contains(&count),
            "invalid accepted prefix"
        );
        Ok((count as usize, proposed as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp4_teacher_keeps_the_same_prompt_precision() {
        let mode: Mode = serde_json::from_str("\"fp4\"").unwrap();
        assert_eq!(mode.depth(), VERIFY - 1);
        assert_eq!(mode.target().depth(), 0);
        assert_eq!(serde_json::to_string(&mode.target()).unwrap(), "\"fp4q8\"");
        assert_eq!(
            serde_json::to_string(&Mode::Mtp.target()).unwrap(),
            "\"q8\""
        );
    }
}
