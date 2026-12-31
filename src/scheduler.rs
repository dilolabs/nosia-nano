//! All slot transitions and engine calls happen on the thread that loaded the GPU.
use crate::{
    access::Client,
    chat::EOS,
    engine::{Checkpoints, Decoding, Engine, PrefillMode, SLOTS, Staged, VERIFY},
    generation::{Generation, Selection, SparseDraft},
    images::{Image, ImageKey},
    metrics::{Metrics, Outcome, Ticket},
    vision::Projected,
};
use anyhow::{Result, anyhow, ensure};
use std::{
    cmp::Reverse,
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU8, Ordering},
        mpsc::{self, Receiver, SyncSender, TrySendError, sync_channel},
    },
    time::{Duration, Instant},
};

const BLOCK: usize = 2048;
// Mirrors prefill_span in cuda/prefill.cuh. Finish a partial window before
// pairing full windows so later checkpoints stay on absolute boundaries.
pub(crate) fn prefill_end(start: usize, length: usize) -> usize {
    if !start.is_multiple_of(BLOCK) {
        start.next_multiple_of(BLOCK).min(length)
    } else if start > 0 && length - start >= 2 * BLOCK {
        start + 2 * BLOCK
    } else {
        (start + BLOCK).min(length)
    }
}
// Joining the dense first window saves one pass over expert weights when
// the aligned part has an even number of windows. Keep scored prompts on
// their original GEMM shapes, and leave the final partial window alone.
pub(crate) fn prefill_boundary(start: usize, length: usize, join: bool, wide: bool) -> usize {
    let aligned = start.is_multiple_of(BLOCK) && (start != 0 || (length / BLOCK).is_multiple_of(2));
    if !join || !aligned {
        return prefill_end(start, length);
    }
    if crate::CONTEXT == 270336 && wide && length - start >= 4 * BLOCK {
        start + 4 * BLOCK
    } else if start == 0 && length >= 2 * BLOCK {
        2 * BLOCK
    } else {
        prefill_end(start, length)
    }
}
// Paired verification can emit two tokens per slot. Admit waiting prompts
// sooner while allowing every running stream to make progress between blocks.
const DECODE_STEPS: usize = 2;
const OUTPUT_CAPACITY: usize = 64;

// One handle per choice. Cancellation and the first prefill both release the
// pixels. Only the ordered keys are needed for active and idle cache hits.
#[derive(Clone)]
pub struct Attachments {
    keys: Arc<[ImageKey]>,
    pixels: Arc<Mutex<Option<Arc<[Image]>>>>,
}

impl Attachments {
    pub fn new(images: Arc<[Image]>) -> Self {
        Self {
            keys: images.iter().map(|im| im.key).collect(),
            pixels: Arc::new(Mutex::new(Some(images))),
        }
    }

    fn take(&self) -> Option<Arc<[Image]>> {
        self.pixels.lock().unwrap().take()
    }
}

pub struct Prompt {
    pub ids: Arc<[u32]>,
    pub images: Option<Attachments>,
    pub cache_salt: Option<Arc<str>>,
    // Supplied only by the authenticated queue, never by the request body.
    pub client: Option<String>,
}

impl Prompt {
    fn image_prefix(&self, end: usize) -> &[ImageKey] {
        let Some(images) = &self.images else {
            return &[];
        };
        // Even one patch depends on the entire image. A patch at `end` is
        // the drafter's lookahead, which is rebuilt when resuming.
        &images.keys[..images.keys.partition_point(|key| key.start < end)]
    }

    fn hit(&self, next: &Request, checkpoints: &Checkpoints) -> usize {
        if next.score
            || self.client != next.prompt.client
            || self.cache_salt != next.prompt.cache_salt
        {
            return 0;
        }
        // Check each token at most once. Only the completed source prompt
        // can have a checkpoint inside a window.
        let mut matched = 0;
        for &end in checkpoints {
            if (end % BLOCK != 0 && end != self.ids.len())
                || next.prompt.ids.get(matched..end) != Some(&self.ids[matched..end])
                || self.image_prefix(end) != next.prompt.image_prefix(end)
            {
                break;
            }
            matched = end;
        }
        matched
    }
}

pub struct Request {
    pub prompt: Prompt,
    pub decoding: Decoding,
    pub generation: Option<Box<Generation>>,
    pub limit: usize,
    pub score: bool,
}

impl Request {
    fn plain_text(&self) -> bool {
        self.prompt.images.is_none()
            && !self.score
            && self.generation.is_none()
            && self.decoding.temperature == 0.
    }
}

pub struct Chunk {
    pub index: usize,
    pub ids: Vec<u32>,
    pub selection: Option<Selection>,
    pub cached_tokens: usize,
    pub scores: Vec<f32>,
    pub finished: bool,
}

const OPEN: u8 = 0;
const CANCELLED: u8 = 1;
const STOP_STRING: u8 = 2;
const OVERFLOW: u8 = 3;

struct ChoiceState {
    signal: AtomicU8,
    images: Option<Attachments>,
    // Either cancellation or admission takes the pending reservation, once.
    queued: Mutex<Option<Permit>>,
}

#[derive(Debug)]
pub struct ChoiceFailure {
    pub index: usize,
    message: String,
}

impl std::fmt::Display for ChoiceFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for ChoiceFailure {}

pub struct Output {
    pub rx: Receiver<Result<Chunk, ChoiceFailure>>,
    states: Vec<Arc<ChoiceState>>,
}

impl Output {
    pub fn stop(&self, index: usize) {
        self.states[index]
            .signal
            .store(STOP_STRING, Ordering::Relaxed);
    }

    pub fn check_delivery(&self, done: &[bool]) -> Result<()> {
        for (index, state) in self.states.iter().enumerate() {
            ensure!(
                done[index] || state.signal.load(Ordering::Acquire) != OVERFLOW,
                "generation interrupted: output queue full for choice {index}"
            );
        }
        Ok(())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        for state in &self.states {
            let _ = state.signal.compare_exchange(
                OPEN,
                CANCELLED,
                Ordering::Release,
                Ordering::Relaxed,
            );
            state.queued.lock().unwrap().take();
            if let Some(images) = &state.images {
                images.take();
            }
        }
    }
}

pub struct Job {
    index: usize,
    request: Request,
    _permit: Option<Permit>,
    interactive: bool,
    ticket: Ticket,
    tx: SyncSender<Result<Chunk, ChoiceFailure>>,
    state: Arc<ChoiceState>,
}

impl Job {
    // Report saturation outside the channel: another choice may own a sender
    // for a long time. Never block the GPU waiting for a slow HTTP worker.
    fn send(&self, item: Result<Chunk, ChoiceFailure>) -> bool {
        match self.tx.try_send(item) {
            Ok(()) => true,
            Err(TrySendError::Disconnected(_)) => false,
            Err(TrySendError::Full(_)) => {
                let _ = self.state.signal.compare_exchange(
                    OPEN,
                    OVERFLOW,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
                false
            }
        }
    }

    fn report_failure(&self, error: &anyhow::Error) {
        self.send(Err(ChoiceFailure {
            index: self.index,
            message: format!("{error:#}"),
        }));
    }

    #[cfg(test)]
    pub fn seed(&self) -> u64 {
        self.request.decoding.seed
    }
    #[cfg(test)]
    pub fn prompt_length(&self) -> usize {
        self.request.prompt.ids.len()
    }
    #[cfg(test)]
    pub fn fixture_error(&self) {
        self.report_failure(&anyhow!("failed decode"));
    }
    #[cfg(test)]
    pub fn fixture(&self, ids: &[u32], cached_tokens: usize) -> Result<()> {
        self.fixture_chunk(ids, cached_tokens, true)
    }

    #[cfg(all(test, feature = "sdk-tests"))]
    pub fn fixture_cancelled(&self) -> bool {
        self.state.signal.load(Ordering::Acquire) == CANCELLED
    }

    #[cfg(all(test, feature = "sdk-tests"))]
    pub fn fixture_prompt(&self) -> &Arc<[u32]> {
        &self.request.prompt.ids
    }

    #[cfg(test)]
    pub fn fixture_chunk(&self, ids: &[u32], cached_tokens: usize, finished: bool) -> Result<()> {
        self.tx
            .try_send(Ok(Chunk {
                index: self.index,
                ids: ids.to_vec(),
                selection: None,
                cached_tokens,
                scores: vec![],
                finished,
            }))
            .map_err(|_| anyhow!("fixture disconnected"))
    }

    #[cfg(test)]
    pub fn replay(self, engine: &mut Engine, ids: &[u32]) -> Result<()> {
        let mut scheduler = Scheduler::new(1);
        let choice = scheduler.choose(&self.request).unwrap();
        scheduler.pending.push(self);
        scheduler.admit(0, choice);
        for &id in ids {
            engine.prefer_token(id)?;
            scheduler.deliver(engine, 0, 1, vec![EOS]);
            if scheduler.slots[0].active.is_none() {
                break;
            }
        }
        Ok(())
    }

    fn cancelled(&self) -> bool {
        self.state.signal.load(Ordering::Acquire) != OPEN || self.ticket.expired()
    }
}

#[derive(Default)]
struct Usage {
    requests: usize,
    tokens: usize,
}

type Limits = Arc<Mutex<HashMap<String, Usage>>>;

// Once admitted the running job retains its quota until its next release.
struct Permit {
    limits: Limits,
    id: String,
    tokens: usize,
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut limits = self.limits.lock().unwrap();
        let usage = limits.get_mut(&self.id).unwrap();
        usage.requests -= 1;
        usage.tokens -= self.tokens;
        if usage.requests == 0 {
            limits.remove(&self.id);
        }
    }
}

#[derive(Debug)]
pub struct QuotaExceeded;
impl std::fmt::Display for QuotaExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("client request or token budget exceeded")
    }
}
impl std::error::Error for QuotaExceeded {}

#[derive(Default)]
struct Input {
    groups: VecDeque<Vec<Job>>,
    closed: bool,
}

// Each group owns one wakeup, including one a waiting receiver has taken
// but not yet used to pop the FIFO.
pub struct Incoming {
    input: Arc<Mutex<Input>>,
    wake: Receiver<()>,
}

impl Drop for Incoming {
    fn drop(&mut self) {
        let mut input = self.input.lock().unwrap();
        input.closed = true;
        input.groups.clear();
    }
}

impl Incoming {
    fn is_idle(&self) -> bool {
        // A producer holding the lock may already be appending another group.
        self.input
            .try_lock()
            .is_ok_and(|input| input.groups.is_empty())
    }

    pub fn recv(&self) -> Result<Vec<Job>, mpsc::RecvError> {
        self.wake.recv()?;
        Ok(self.input.lock().unwrap().groups.pop_front().unwrap())
    }

    pub fn try_recv(&self) -> Result<Vec<Job>, mpsc::TryRecvError> {
        // Never delay an active decode behind a submitting HTTP worker.
        let mut input = self
            .input
            .try_lock()
            .map_err(|_| mpsc::TryRecvError::Empty)?;
        self.wake.try_recv()?;
        Ok(input.groups.pop_front().unwrap())
    }

    #[cfg(test)]
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Vec<Job>, mpsc::RecvTimeoutError> {
        self.wake.recv_timeout(timeout)?;
        Ok(self.input.lock().unwrap().groups.pop_front().unwrap())
    }
}

#[derive(Clone)]
pub struct Queue {
    input: Arc<Mutex<Input>>,
    wake: SyncSender<()>,
    pub sessions: usize,
    pub model: Arc<str>, // the name the API reports
    pub metrics: Metrics,
    limits: Limits,
    client: Client,
}

#[cfg(test)]
pub fn queue() -> (Queue, Incoming) {
    queue_for(SLOTS)
}

pub fn queue_for(sessions: usize) -> (Queue, Incoming) {
    let (tx, rx) = sync_channel(SLOTS);
    let input = Arc::new(Mutex::new(Input::default()));
    (
        Queue {
            input: input.clone(),
            wake: tx,
            sessions,
            model: crate::server::MODEL.into(),
            metrics: Metrics::new(sessions),
            limits: Limits::default(),
            client: Client::default(),
        },
        Incoming { input, wake: rx },
    )
}

impl Queue {
    pub fn for_client(&self, client: Client) -> Self {
        Self {
            client,
            ..self.clone()
        }
    }

    fn reserve(&self, requests: &[Request]) -> Result<Vec<Option<Permit>>> {
        let n = requests.len();
        let Some(id) = &self.client.id else {
            return Ok((0..n).map(|_| None).collect());
        };
        let charge = |r: &Request| r.prompt.ids.len() + r.limit;
        let tokens: usize = requests.iter().map(charge).sum();
        let mut limits = self.limits.lock().unwrap();
        // A reload can lower the budget below the amount already in use.
        if tokens > self.client.max_tokens
            || n > self.client.max_requests
            || limits.get(id).is_some_and(|usage| {
                usage.requests > self.client.max_requests - n
                    || usage.tokens > self.client.max_tokens - tokens
            })
        {
            self.metrics.quota_rejected();
            return Err(QuotaExceeded.into());
        }
        let usage = limits.entry(id.clone()).or_default();
        usage.requests += n;
        usage.tokens += tokens;
        drop(limits);
        Ok(requests
            .iter()
            .map(|r| {
                Some(Permit {
                    limits: self.limits.clone(),
                    id: id.clone(),
                    tokens: charge(r),
                })
            })
            .collect())
    }

    #[cfg(test)]
    pub fn submit(&self, request: Request) -> Result<Output> {
        self.submit_all(vec![request])
    }

    #[cfg(test)]
    pub fn submit_all(&self, requests: Vec<Request>) -> Result<Output> {
        self.submit_prepared(requests, |_| Ok(()))
    }

    fn enqueue(&self, jobs: Vec<Job>) -> Result<(), Vec<Job>> {
        let mut input = self.input.lock().unwrap();
        if input.closed {
            return Err(jobs);
        }
        // Reuse a cancelled group's wakeup, but append at the tail so no
        // live group is overtaken. Only a growing FIFO needs a new wakeup.
        let groups = &mut input.groups;
        let cancelled = groups
            .iter()
            .position(|group| group.iter().all(Job::cancelled))
            .and_then(|index| groups.remove(index));
        if cancelled.is_none() && (groups.len() == SLOTS || self.wake.try_send(()).is_err()) {
            return Err(jobs);
        }
        groups.push_back(jobs);
        drop(input); // Release the lock before dropping cancelled parser states.
        Ok(())
    }

    // Charge first, prepare the independent parser states, then enqueue one
    // group. A rejected request cannot leave partially accepted choices.
    pub fn submit_prepared(
        &self,
        mut requests: Vec<Request>,
        prepare: impl FnOnce(&mut [Request]) -> Result<()>,
    ) -> Result<Output> {
        let n = requests.len();
        ensure!(n > 0 && n <= self.sessions.min(4), "invalid choice count");
        ensure!(!self.metrics.drain.active(), "server is draining");
        let permits = self.reserve(&requests)?;
        prepare(&mut requests)?;
        ensure!(!self.metrics.drain.active(), "server is draining");
        let (tx, rx) = sync_channel(OUTPUT_CAPACITY * n);
        let mut states = Vec::with_capacity(n);
        let mut jobs = Vec::with_capacity(n);
        for (index, (mut request, permit)) in requests.into_iter().zip(permits).enumerate() {
            request.prompt.client.clone_from(&self.client.id);
            let state = Arc::new(ChoiceState {
                signal: AtomicU8::new(OPEN),
                images: request.prompt.images.clone(),
                queued: Mutex::new(permit),
            });
            states.push(state.clone());
            jobs.push(Job {
                index,
                request,
                _permit: None,
                interactive: self.client.interactive,
                ticket: self.metrics.enqueue(),
                tx: tx.clone(),
                state,
            });
        }
        if let Err(mut jobs) = self.enqueue(jobs) {
            for job in &mut jobs {
                job.ticket.outcome = Outcome::Rejected;
            }
            return Err(anyhow!("generation queue unavailable"));
        }
        Ok(Output { rx, states })
    }
}

struct Active {
    job: Job,
    // Images from `encoded` on still wait for the encoder.
    images: Option<Arc<[Image]>>,
    encoded: usize,
    encoding: Duration,
    visual: Option<Projected>,
    source: usize,
    cached: usize,
    start: usize,
    scores: Vec<f32>,
    generated: usize,
    last: Option<u32>,
}

impl Active {
    /// Encode the images of the rows up to `end`, or return false to continue in
    /// the next step. An image takes longer than a block of text, so other
    /// sessions generate between two of them. The first block never waits: it
    /// may clone a prefix from a slot that another request can take.
    fn encode(&mut self, model: &mut impl Model, end: usize) -> Result<bool> {
        let Some(input) = &self.job.request.prompt.images else {
            return Ok(true);
        };
        let first = self.start == self.cached;
        if first {
            let images = input
                .take()
                .ok_or_else(|| anyhow!("cancelled image request"))?;
            // A checkpoint can split a frame. Project it in full; block()
            // selects only the remaining rows and one-token lookahead.
            self.encoded = images.partition_point(|im| im.key.patch_end <= self.start);
            self.images = Some(images);
        }
        let Some(images) = self.images.clone() else {
            return Ok(true);
        };
        // The drafter also reads the embedding at `end`.
        let mut next = images.partition_point(|im| im.key.start <= end);
        if self.encoded < next {
            if !first {
                next = self.encoded + 1;
            }
            let begin = Instant::now();
            let rows = model.project(&images[self.encoded..next], &self.job)?;
            self.encoding += begin.elapsed();
            match &mut self.visual {
                Some(visual) => visual.append(rows, self.start),
                None => self.visual = Some(rows),
            }
            self.encoded = next;
            if next == images.len() {
                self.images = None;
            }
            return Ok(first);
        }
        if next == images.len() {
            self.images = None;
        }
        Ok(true)
    }

    fn prefill(
        &mut self,
        model: &mut impl Model,
        slot: usize,
        end: usize,
        mode: PrefillMode,
    ) -> Result<Option<u32>> {
        model.prefill(slot, self, end, mode)
    }

    fn resume(&self) -> bool {
        self.cached > 0 && self.start == self.cached
    }

    fn remaining(&self) -> usize {
        self.job.request.limit - self.generated
    }

    fn allows_pair(&self, constrained: bool) -> bool {
        self.remaining() >= 2
            && self
                .job
                .request
                .generation
                .as_ref()
                .is_none_or(|state| constrained && state.can_pair())
    }

    // On the reference path a constrained row has one target. Its mask is advanced only
    // after CUDA selects a legal token from that row.
    fn select(&mut self, model: &mut impl Model, row: usize, mut ids: Vec<u32>) -> Result<bool> {
        let selection = if let Some(state) = &mut self.job.request.generation {
            ensure!(ids.len() == 1, "unexpected speculative selection");
            let (id, info) = model.select(state, row, ids[0])?;
            ids[0] = id;
            info
        } else {
            None
        };
        Ok(self.emit(ids, selection))
    }

    // Never block the GPU behind a slow or disconnected HTTP writer.
    fn emit(&mut self, mut ids: Vec<u32>, selection: Option<Selection>) -> bool {
        let mut finished = false;
        for (i, &id) in ids.iter().enumerate() {
            self.generated += 1;
            self.last = Some(id);
            if self.remaining() == 0
                || (id == EOS && self.generated >= self.job.request.decoding.min_tokens)
            {
                ids.truncate(i + 1);
                finished = true;
                break;
            }
        }
        self.job
            .ticket
            .emit(ids.len(), self.job.request.prompt.ids.len(), self.cached);
        let chunk = Chunk {
            index: self.job.index,
            ids,
            selection,
            cached_tokens: self.cached,
            scores: std::mem::take(&mut self.scores),
            finished,
        };
        if !self.job.send(Ok(chunk)) {
            return true;
        }
        if finished {
            self.job.ticket.outcome = Outcome::Completed;
        }
        finished
    }
}

impl Staged {
    // The correction is a real target token. The next row was evaluated on
    // the proposed input, so it is usable only if the masked target agreed.
    fn resolve(self, mut select: impl FnMut(usize, u32) -> Result<u32>) -> Result<Vec<u32>> {
        let valid = |id: i32| -> Result<u32> {
            ensure!((0..262144).contains(&id), "invalid verifier target");
            Ok(id as u32)
        };
        let first = select(0, valid(self.first)?)?;
        let mut tokens = vec![first];
        if first != EOS && first == self.proposal {
            tokens.push(select(1, valid(self.second)?)?);
        }
        Ok(tokens)
    }
}

trait Model {
    #[cfg(feature = "paged-context")]
    fn reclaim(&mut self, slot: usize, cached: bool) -> Result<()>;
    fn stage(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        drafts: &[SparseDraft],
    ) -> Result<Vec<Staged>>;
    fn commit(&mut self, slots: &[usize], counts: &[i32]) -> Result<()>;
    fn project(&mut self, images: &[Image], job: &Job) -> Result<Projected>;
    fn prefill(
        &mut self,
        slot: usize,
        active: &mut Active,
        end: usize,
        mode: PrefillMode,
    ) -> Result<Option<u32>>;
    fn select(
        &mut self,
        state: &mut Generation,
        row: usize,
        original: u32,
    ) -> Result<(u32, Option<Selection>)>;
    fn checkpoints(&self, slot: usize) -> Result<Checkpoints>;
    fn group_prefill(&mut self, inputs: &[(usize, &[u32], usize)]) -> Result<Vec<u32>>;
    fn decode(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        remaining: &[usize],
        wide: bool,
    ) -> Result<(Vec<Vec<u32>>, usize)>;
}

impl Model for Engine {
    #[cfg(feature = "paged-context")]
    fn reclaim(&mut self, slot: usize, cached: bool) -> Result<()> {
        self.reclaim(slot, cached)
    }

    fn stage(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        drafts: &[SparseDraft],
    ) -> Result<Vec<Staged>> {
        self.stage(slots, tokens, drafts)
    }

    fn commit(&mut self, slots: &[usize], counts: &[i32]) -> Result<()> {
        self.commit_pairs(slots, counts)
    }

    fn select(
        &mut self,
        state: &mut Generation,
        row: usize,
        original: u32,
    ) -> Result<(u32, Option<Selection>)> {
        state.select(self, row, original)
    }

    fn project(&mut self, images: &[Image], job: &Job) -> Result<Projected> {
        self.encoder()
            .project(images, &job.request.prompt.ids, || job.cancelled())
    }

    fn prefill(
        &mut self,
        slot: usize,
        active: &mut Active,
        end: usize,
        mode: PrefillMode,
    ) -> Result<Option<u32>> {
        let req = &active.job.request;
        if active.resume() && active.source != slot {
            self.clone_prefix(active.source, slot, active.cached, req.prompt.ids.len())?;
        }
        self.prefill_input(
            slot,
            (&req.prompt.ids, active.visual.as_ref()),
            req.generation
                .as_deref()
                .map_or(req.decoding, |g| g.target(req.decoding)),
            active.start..end,
            mode,
            &mut active.scores,
        )
    }

    fn checkpoints(&self, slot: usize) -> Result<Checkpoints> {
        self.checkpoints(slot)
    }

    fn group_prefill(&mut self, inputs: &[(usize, &[u32], usize)]) -> Result<Vec<u32>> {
        self.group_prefill(inputs)
    }

    fn decode(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        remaining: &[usize],
        wide: bool,
    ) -> Result<(Vec<Vec<u32>>, usize)> {
        self.decode_targets(slots, tokens, remaining, wide)
    }
}

#[derive(Default)]
struct Slot {
    #[cfg(feature = "paged-context")]
    reclaim: Option<Metrics>,
    #[cfg(feature = "paged-context")]
    retired: bool,
    cache: Option<Prompt>,
    checkpoints: Checkpoints,
    last_used: u64,
    active: Option<Active>,
}

impl Slot {
    fn usable(&self) -> bool {
        #[cfg(feature = "paged-context")]
        {
            !self.retired
        }
        #[cfg(not(feature = "paged-context"))]
        {
            true
        }
    }

    fn hit(&self, request: &Request) -> usize {
        // Once the first token was emitted the prompt banks are immutable,
        // even while decode is appending K/V and updating the live state.
        self.cache
            .as_ref()
            .or_else(|| {
                let active = self.active.as_ref()?;
                active.last.map(|_| &active.job.request.prompt)
            })
            .map_or(0, |prompt| prompt.hit(request, &self.checkpoints))
    }

    fn eviction_key(&self) -> (bool, u64, u64) {
        // Give expensive prompts one extra admission of protection per
        // window. Old entries still age out, with LRU breaking ties.
        let cost = self
            .cache
            .as_ref()
            .map_or(0, |p| p.ids.len().div_ceil(BLOCK));
        (
            self.cache.is_some(),
            self.last_used + cost as u64,
            self.last_used,
        )
    }
}

struct Choice {
    slot: usize,
    source: usize,
    cached: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(test, derive(serde::Serialize))]
enum WidePhase {
    #[default]
    FirstSingle,
    Baseline,
    FirstPair,
    Pairs,
    Refresh,
    Watching,
    Confirm,
    Disabled,
}

// Equal windows of full-width calls. The first call of each shape can include
// graph capture. Early tokens can share more experts than later tokens, so
// check a losing window against fresh ordinary work before disabling pairs.
#[derive(Default)]
struct WideTrial {
    phase: WidePhase,
    steps: usize,
    baseline_ns: u128,
    trial_ns: u128,
    committed: usize,
}

impl WideTrial {
    const WINDOW: usize = 8;

    fn enabled(&self) -> bool {
        matches!(self.phase, WidePhase::FirstPair | WidePhase::Pairs)
    }

    fn record(&mut self, nanos: u128, tokens: usize) {
        use WidePhase::*;
        match self.phase {
            Disabled => return,
            FirstSingle => {
                self.phase = Baseline;
                return;
            }
            FirstPair => {
                self.phase = Pairs;
                return;
            }
            Baseline | Refresh | Watching | Confirm => self.baseline_ns += nanos,
            Pairs => {
                self.trial_ns += nanos;
                self.committed += tokens;
            }
        }
        self.steps += 1;
        if self.steps < Self::WINDOW {
            return;
        }
        self.steps = 0;
        if self.phase == Baseline {
            self.phase = FirstPair;
            return;
        }

        // After a confirmed loss, only retry on a sustained change in
        // ordinary cost. Keep the last pair measurements across these windows.
        let ordinary_tokens = Self::WINDOW * SLOTS;
        let cheaper =
            self.trial_ns * (ordinary_tokens as u128) < self.baseline_ns * self.committed as u128;
        self.phase = match (self.phase, cheaper) {
            (Watching, true) => Confirm,
            (_, true) => Pairs,
            (Pairs, false) => Refresh,
            (_, false) if self.committed == ordinary_tokens => Disabled,
            (_, false) => Watching,
        };
        if self.phase == Pairs {
            self.trial_ns = 0;
            self.committed = 0;
        } else {
            self.baseline_ns = 0;
        }
    }
}

#[cfg(test)]
#[derive(serde::Serialize)]
struct DecodeSample {
    phase: Option<WidePhase>,
    wide: bool,
    width: usize,
    proposed: usize,
    accepted: usize,
    nanos: u128,
}

struct Scheduler {
    tuning: crate::Tuning,
    wide: WideTrial,
    #[cfg(test)]
    force_wide: bool,
    #[cfg(test)]
    trace: Option<Vec<DecodeSample>>,
    #[cfg(test)]
    calls_by_width: [usize; SLOTS],
    #[cfg(test)]
    mixed_pair: bool,
    #[cfg(test)]
    continued_correction: bool,
    #[cfg(test)]
    corrections: [bool; SLOTS],
    slots: Vec<Slot>,
    clock: u64,
    pending: Vec<Job>,
    short_burst: usize,
    decode_due: usize,
}

pub fn run(engine: &mut Engine, incoming: Incoming, sessions: usize) {
    let mut scheduler = Scheduler::new(sessions);
    while scheduler.step(engine, &incoming) {}
}

#[cfg(test)]
impl Default for Scheduler {
    fn default() -> Self {
        Self::new(SLOTS)
    }
}

impl Scheduler {
    fn new(sessions: usize) -> Self {
        assert!((1..=SLOTS).contains(&sessions));
        Self {
            tuning: crate::tuning(),
            wide: WideTrial::default(),
            #[cfg(test)]
            force_wide: false,
            #[cfg(test)]
            trace: None,
            #[cfg(test)]
            calls_by_width: [0; SLOTS],
            #[cfg(test)]
            mixed_pair: false,
            #[cfg(test)]
            continued_correction: false,
            #[cfg(test)]
            corrections: [false; SLOTS],
            slots: (0..sessions).map(|_| Slot::default()).collect(),
            clock: 0,
            pending: Vec::new(),
            short_burst: 0,
            decode_due: 0,
        }
    }

    fn choose(&self, request: &Request) -> Option<Choice> {
        let (idle, _) = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.usable() && s.active.is_none())
            .min_by_key(|(_, s)| s.eviction_key())?;
        let (source, cached) = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.usable())
            .map(|(i, s)| (i, s.hit(request)))
            .min_by_key(|&(i, hit)| {
                let s = &self.slots[i];
                (Reverse(hit), s.active.is_some(), s.eviction_key())
            })?;
        let slot = if self.slots[source].active.is_some() {
            idle
        } else {
            source
        };
        Some(Choice {
            slot,
            source,
            cached,
        })
    }

    fn shortest(&self, group: &[usize]) -> Option<(usize, Choice)> {
        let mut shortest = None;
        let mut best = (usize::MAX, true, usize::MAX);
        for (index, job) in self.pending.iter().enumerate() {
            let choice = self.choose(&job.request)?;
            // Rank continuations of a grouped prompt by the remaining work,
            // but wait for successful prefill before using its checkpoint.
            let mut cached = choice.cached;
            for &i in group {
                let source = &self.slots[i].active.as_ref().unwrap().job.request.prompt;
                cached = cached.max(source.hit(&job.request, &[0, 0, 0, 0, 0, source.ids.len()]));
            }
            let len = job.request.prompt.ids.len();
            let cost = len - cached;
            // Even a two-token suffix can cross a window. Only one partial
            // prefill can be live, so leave multi-pass jobs to the long queue.
            if cost > BLOCK || prefill_end(cached, len) != len {
                continue;
            }
            let running = self
                .slots
                .iter()
                .filter_map(|s| s.active.as_ref())
                .filter(|a| a.job.request.prompt.client == job.request.prompt.client)
                .count();
            // Balance slots first. Within a class prefer interactive work
            // and then cheaper prompts. step() bounds overtaking by SLOTS.
            let priority = (running, !job.interactive, cost);
            if priority < best {
                best = priority;
                shortest = (cached == choice.cached).then_some((index, choice));
                if priority == (0, false, 0) || (cost == 0 && job.request.prompt.client.is_none()) {
                    break;
                }
            }
        }
        shortest
    }

    fn admit(&mut self, index: usize, choice: Choice) -> usize {
        let Choice {
            slot,
            source,
            cached,
        } = choice;
        let mut job = self.pending.remove(index);
        job._permit = job.state.queued.lock().unwrap().take();
        job.ticket.admit(slot, cached);
        let scores = if job.request.score {
            vec![0.0; job.request.prompt.ids.len()]
        } else {
            Vec::new()
        };
        self.slots[slot].cache = None;
        self.slots[slot].active = Some(Active {
            job,
            images: None,
            encoded: 0,
            encoding: Duration::ZERO,
            visual: None,
            source,
            cached,
            start: cached,
            scores,
            generated: 0,
            last: None,
        });
        slot
    }

    fn release(&mut self, slot: usize) {
        self.wide = WideTrial::default();
        #[cfg(test)]
        {
            self.corrections[slot] = false;
        }
        let s = &mut self.slots[slot];
        let mut a = s.active.take().unwrap();
        if a.job.state.signal.load(Ordering::Relaxed) == STOP_STRING
            && matches!(a.job.ticket.outcome, Outcome::Cancelled)
        {
            a.job.ticket.outcome = Outcome::Completed;
        }
        // The first generated token proves prefill has completed. Do not
        // publish a partial snapshot, even when resuming an existing prompt.
        if a.last.is_some() && !matches!(a.job.ticket.outcome, Outcome::Error) {
            s.cache = Some(a.job.request.prompt);
        }
        self.clock += 1;
        s.last_used = self.clock;
        #[cfg(feature = "paged-context")]
        {
            s.reclaim = Some(a.job.ticket.metrics());
        }
    }

    fn fail(&mut self, slot: usize, error: &anyhow::Error) {
        let a = self.slots[slot].active.as_mut().unwrap();
        a.job.ticket.outcome = Outcome::Error;
        a.job.report_failure(error);
        self.release(slot);
    }

    // Take only the uninterrupted run of eligible jobs in scheduler order.
    // No batching timer, and never displace a cache hit to grow the group.
    fn short_group(&mut self, first: usize, model: &mut impl Model) -> bool {
        let a = self.slots[first].active.as_ref().unwrap();
        if !a.job.request.plain_text() || a.cached != 0 || a.job.cancelled() {
            return false;
        }
        let mut group = vec![first];
        let mut total = a.job.request.prompt.ids.len();
        while self.short_burst < SLOTS && total < BLOCK {
            let Some((index, choice)) = self.shortest(&group) else {
                break;
            };
            let job = &self.pending[index];
            let req = &job.request;
            let len = req.prompt.ids.len();
            if choice.cached != 0 || job.cancelled() || !req.plain_text() || total + len > BLOCK {
                break;
            }
            group.push(self.admit(index, choice));
            self.short_burst += 1;
            total += len;
        }
        if group.len() == 1 {
            return false;
        }
        let inputs = group
            .iter()
            .map(|&i| {
                let req = &self.slots[i].active.as_ref().unwrap().job.request;
                (i, req.prompt.ids.as_ref(), req.decoding.min_tokens)
            })
            .collect::<Vec<_>>();
        let start = Instant::now();
        let results = model.group_prefill(&inputs).and_then(|ids| {
            ensure!(ids.len() == group.len(), "wrong prefill group size");
            Ok(ids)
        });
        let elapsed = start.elapsed();
        self.slots[first]
            .active
            .as_ref()
            .unwrap()
            .job
            .ticket
            .grouped_prefill();
        for (row, slot) in group.into_iter().enumerate() {
            let a = self.slots[slot].active.as_mut().unwrap();
            let len = a.job.request.prompt.ids.len();
            if results.is_ok() {
                a.job.ticket.block(len, elapsed);
            }
            if a.job.cancelled() {
                self.release(slot);
                continue;
            }
            let result = results
                .as_ref()
                .map_err(|error| anyhow!("{error:#}"))
                .and_then(|ids| {
                    let mut saved = model.checkpoints(slot)?;
                    saved.sort_unstable();
                    ensure!(
                        saved[..5] == [0; 5] && saved[5] == len,
                        "invalid short checkpoint"
                    );
                    self.slots[slot].checkpoints = saved;
                    Ok(ids[row])
                });
            match result {
                Ok(id) => self.deliver(model, slot, 0, vec![id]),
                Err(error) => self.fail(slot, &error),
            }
        }
        true
    }

    fn prefill(&mut self, model: &mut impl Model, slot: usize, incoming: &Incoming) {
        // A joined block cannot yield halfway to serve a competing client.
        // Keep the earlier scheduling point for work already visible here.
        let join = self.tuning.gb10_first_pair
            && self.pending.is_empty()
            && self
                .slots
                .iter()
                .enumerate()
                .all(|(i, s)| i == slot || s.active.is_none())
            && incoming.is_idle();
        // A short request arriving just after admission can use another
        // slot at the first 4096-token boundary. In a one-slot server it
        // cannot run until this request releases the slot.
        let single = self.slots.len() == 1;
        let s = &mut self.slots[slot];
        let a = s.active.as_mut().unwrap();
        if a.job.cancelled() {
            self.release(slot);
            return;
        }
        let prompt = &a.job.request.prompt;
        let join = join && a.scores.is_empty();
        let cold = crate::CONTEXT == 270336
            && join
            && self.tuning.gb10_fusion
            && a.cached == 0
            && prompt.images.is_none();
        let wide = cold && (single || a.start != 0);
        let end = prefill_boundary(a.start, prompt.ids.len(), join, wide);
        // A 4096-row pass also occurs on resumed and contested prompts.
        // Signal eligibility per pass, including the first scheduling point.
        let mode = if a.resume() {
            PrefillMode::Resume
        } else if cold && end - a.start == 2 * BLOCK {
            PrefillMode::ColdPair
        } else {
            PrefillMode::Standard
        };
        match a.encode(model, end) {
            Ok(true) => {}
            Ok(false) => return,
            Err(_) if a.job.cancelled() => return self.release(slot),
            Err(error) => return self.fail(slot, &error),
        }
        let started = Instant::now();
        let result = a.prefill(model, slot, end, mode).and_then(|first| {
            let elapsed = started.elapsed() + std::mem::take(&mut a.encoding);
            a.job.ticket.block(end - a.start, elapsed);
            ensure!(
                first.is_some() == (end == a.job.request.prompt.ids.len()),
                "inconsistent prefill progress"
            );
            if first.is_some() {
                a.visual = None;
                ensure!(
                    a.scores.iter().all(|s| s.is_finite() && *s <= 0.00001),
                    "invalid prompt log probability"
                );
                // Use the actual banks: a resume may have skipped earlier
                // boundaries that a fresh prefill would have checkpointed.
                let mut saved = model.checkpoints(slot)?;
                saved.sort_unstable();
                ensure!(
                    saved.last() == Some(&end) && saved.iter().all(|&n| n == end || n % BLOCK == 0),
                    "invalid prefix checkpoints"
                );
                s.checkpoints = saved;
            }
            Ok(first)
        });
        match result {
            Ok(None) => a.start = end,
            Ok(Some(id)) => self.deliver(model, slot, 0, vec![id]),
            Err(_) if a.job.cancelled() => self.release(slot),
            Err(error) => self.fail(slot, &error),
        }
    }

    fn deliver(&mut self, model: &mut impl Model, slot: usize, row: usize, ids: Vec<u32>) {
        let a = self.slots[slot].active.as_mut().unwrap();
        if a.job.cancelled() {
            self.release(slot);
            return;
        }
        match a.select(model, row, ids) {
            Ok(true) => self.release(slot),
            Ok(false) => {}
            Err(error) => self.fail(slot, &error),
        }
    }

    fn can_pair(&self, slots: &[usize]) -> bool {
        if !self.tuning.pairs || slots.len() > SLOTS / 2 {
            return false;
        }
        let mut grammar = false;
        for &slot in slots {
            let a = self.slots[slot].active.as_ref().unwrap();
            if !a.allows_pair(true) {
                return false;
            }
            grammar |= a.job.request.generation.is_some();
        }
        grammar
    }

    fn prepare_masks(&mut self) {
        if !self.tuning.parallel {
            return;
        }
        let states: Vec<_> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(i, s)| {
                let a = s.active.as_mut()?;
                a.last?;
                Some((i, a.job.request.generation.as_mut()?.grammar_mut()?))
            })
            .collect();
        if states.len() < 2 {
            return;
        }
        // The GPU stays on this thread. An unavailable worker leaves the
        // request on the normal lazy mask path.
        let failures = std::thread::scope(|scope| {
            let workers: Vec<_> = states
                .into_iter()
                .filter_map(|(i, g)| {
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || g.prepare_mask())
                        .ok()
                        .map(|worker| (i, worker))
                })
                .collect();
            workers
                .into_iter()
                .filter_map(|(i, worker)| {
                    worker
                        .join()
                        .unwrap_or_else(|_| Err(anyhow!("mask worker failed")))
                        .err()
                        .map(|e| (i, e))
                })
                .collect::<Vec<_>>()
        });
        for (i, e) in failures {
            self.fail(i, &e);
        }
    }

    fn pairs(&mut self, model: &mut impl Model, slots: &[usize], tokens: &[u32]) -> Result<()> {
        let mut drafts = Vec::new();
        if self.tuning.sparse_draft {
            drafts.reserve_exact(slots.len());
            for &slot in slots {
                let active = self.slots[slot].active.as_mut().unwrap();
                let draft = match active.job.request.generation.as_mut() {
                    None => SparseDraft::EMPTY,
                    Some(state) => match state.sparse_draft() {
                        Ok(draft) => draft,
                        Err(error) => {
                            // No verifier has run yet. Other clients can retry
                            // the same step without moving their grammar or RNG.
                            self.fail(slot, &error);
                            return Ok(());
                        }
                    },
                };
                drafts.push(draft);
            }
        }
        let rows = model.stage(slots, tokens, &drafts)?;
        ensure!(rows.len() == slots.len(), "wrong verifier batch size");
        let mut outcomes = Vec::with_capacity(rows.len());
        let mut counts = Vec::with_capacity(rows.len());
        for (index, (&row, &slot)) in rows.iter().zip(slots).enumerate() {
            let active = self.slots[slot].active.as_mut().unwrap();
            // Move the private parser and RNG cursor into the transaction.
            // Never consume an unverified proposal; failed rows discard the
            // temporary state, and rejections advance by the correction only.
            let mut pending = active.job.request.generation.take();
            let result = row.resolve(|j, id| match &mut pending {
                None => Ok(id),
                Some(state) => model
                    .select(state, 2 * index + j, id)
                    .map(|(token, _)| token),
            });
            counts.push(result.as_ref().map_or(1, |ids| ids.len() as i32));
            outcomes.push((pending, result));
        }
        model.commit(slots, &counts)?;
        #[cfg(test)]
        {
            self.mixed_pair |= outcomes.iter().any(|(state, _)| state.is_none())
                && outcomes.iter().any(|(state, _)| state.is_some());
            for ((&slot, (state, result)), row) in slots.iter().zip(&outcomes).zip(&rows) {
                self.corrections[slot] = state.is_some()
                    && (!self.tuning.sparse_draft || row.sparse == 1)
                    && result
                        .as_ref()
                        .is_ok_and(|ids| ids.len() == 1 && ids[0] != EOS);
            }
        }
        let accepted = counts.iter().filter(|&&n| n == 2).count();
        self.slots[slots[0]]
            .active
            .as_ref()
            .unwrap()
            .job
            .ticket
            .speculation(
                slots.len(),
                accepted,
                rows.iter().filter(|r| r.sparse == 1).count(),
            );
        for (&slot, (pending, result)) in slots.iter().zip(outcomes) {
            let active = self.slots[slot].active.as_mut().unwrap();
            if active.job.cancelled() {
                self.release(slot);
            } else {
                match result {
                    Ok(ids) => {
                        active.job.request.generation = pending;
                        if active.emit(ids, None) {
                            self.release(slot);
                        }
                    }
                    Err(e) => self.fail(slot, &e),
                }
            }
        }
        Ok(())
    }

    fn decode(&mut self, model: &mut impl Model) {
        self.prepare_masks();
        let mut singles = [0; SLOTS];
        let mut eligible = [0; SLOTS];
        let (mut n, mut m) = (0, 0);
        for (i, s) in self.slots.iter().enumerate() {
            let Some(a) = s.active.as_ref().filter(|a| a.last.is_some()) else {
                continue;
            };
            if self.tuning.split_mtp && a.allows_pair(self.tuning.pairs) {
                eligible[m] = i;
                m += 1;
            } else {
                singles[n] = i;
                n += 1;
            }
        }
        if n > 0 {
            self.decode_group(model, &singles[..n]);
        }
        // The verifier stores two rows per slot in eight rows of scratch.
        // Balance 5–8 slots as 3+2 through 4+4. Finish mask selection and
        // commit each group before the next graph can reuse the logits.
        if m > 0 {
            let width = if m > SLOTS / 2 { m.div_ceil(2) } else { m };
            for group in eligible[..m].chunks(width) {
                self.decode_group(model, group);
            }
        }
    }

    fn decode_group(&mut self, model: &mut impl Model, slots: &[usize]) {
        let mut tokens = [0; SLOTS];
        let mut remaining = [0; SLOTS];
        for (row, &slot) in slots.iter().enumerate() {
            let a = self.slots[slot].active.as_ref().unwrap();
            tokens[row] = a.last.unwrap();
            // A dynamic row needs a fresh mask after each token.
            remaining[row] = if a.job.request.generation.is_some() {
                1
            } else {
                a.remaining()
            };
        }
        let tokens = &tokens[..slots.len()];
        let remaining = &mut remaining[..slots.len()];
        #[cfg(test)]
        {
            self.continued_correction |= slots.iter().any(|&i| self.corrections[i]);
        }
        if self.can_pair(slots) {
            if let Err(e) = self.pairs(model, slots, tokens) {
                for &slot in slots {
                    self.fail(slot, &e);
                }
            }
            return;
        }
        if remaining.contains(&1) {
            remaining.fill(1);
        }
        let trial = self.tuning.wide_mtp
            && slots.len() == SLOTS
            && slots.iter().all(|&slot| {
                let a = self.slots[slot].active.as_ref().unwrap();
                a.job.request.plain_text()
                    && a.remaining() >= 2
                    && a.job.request.prompt.ids.len() + a.generated < BLOCK
            });
        #[cfg(test)]
        let forced = self.force_wide;
        #[cfg(not(test))]
        let forced = false;
        let wide = trial && (forced || self.wide.enabled());
        let measuring = trial && !forced && self.wide.phase != WidePhase::Disabled;
        #[cfg(test)]
        let start = (measuring || self.trace.is_some()).then(Instant::now);
        #[cfg(not(test))]
        let start = measuring.then(Instant::now);
        #[cfg(test)]
        {
            self.calls_by_width[slots.len() - 1] += 1;
        }
        let result = model
            .decode(slots, tokens, remaining, wide)
            .and_then(|(batch, proposed)| {
                ensure!(batch.len() == slots.len(), "wrong decode batch size");
                let accepted = batch.iter().map(|ids| ids.len().saturating_sub(1)).sum();
                if let Some(start) = start {
                    let nanos = start.elapsed().as_nanos();
                    #[cfg(test)]
                    if let Some(trace) = &mut self.trace {
                        trace.push(DecodeSample {
                            phase: (trial && !forced).then_some(self.wide.phase),
                            wide,
                            width: slots.len(),
                            proposed,
                            accepted,
                            nanos,
                        });
                    }
                    if measuring {
                        self.wide.record(nanos, accepted + slots.len());
                    }
                }
                let first = self.slots[slots[0]].active.as_ref().unwrap();
                if wide {
                    first.job.ticket.wide_step();
                }
                first.job.ticket.speculation(proposed, accepted, 0);
                Ok(batch)
            });
        match result {
            Err(error) => {
                for &slot in slots {
                    self.fail(slot, &error);
                }
            }
            Ok(batch) => {
                for (row, (&slot, ids)) in slots.iter().zip(batch).enumerate() {
                    let a = self.slots[slot].active.as_mut().unwrap();
                    if ids.is_empty() || ids.len() > a.remaining().min(VERIFY) {
                        self.fail(slot, &anyhow!("wrong decode token count"));
                    } else {
                        self.deliver(model, slot, row, ids);
                    }
                }
            }
        }
    }

    // One prefill block or one round of decoding. Only one long prefill is in progress, so a
    // backlog of long prompts cannot reserve all idle slots ahead of arrivals.
    fn step(&mut self, model: &mut impl Model, incoming: &Incoming) -> bool {
        let mut partial = None;
        let mut decoding = false;
        for i in 0..self.slots.len() {
            if let Some(a) = &self.slots[i].active {
                if a.job.cancelled() {
                    self.release(i);
                } else if a.last.is_some() {
                    decoding = true;
                } else {
                    partial = Some(i);
                }
            }
        }
        // Release completed suffixes before blocking on the input queue or
        // reusing a slot. Failed releases must never publish cache hits.
        #[cfg(feature = "paged-context")]
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(metrics) = slot.reclaim.take()
                && let Err(error) = model.reclaim(i, slot.cache.is_some())
            {
                slot.cache = None;
                eprintln!("Failed to reclaim cache for slot {i}: {error:#}");
                // Retry from an empty session at the same virtual address.
                // A second failure excludes this slot, even as a fork source.
                if let Err(reset) = model.reclaim(i, false) {
                    slot.retired = true;
                    eprintln!("Retiring slot {i}: {reset:#}");
                }
                metrics.invalidate_slot(i, slot.retired);
            }
        }
        self.pending.retain(|job| !job.cancelled());
        if !decoding && partial.is_none() && self.pending.is_empty() {
            let Ok(job) = incoming.recv() else {
                return false;
            };
            self.pending.extend(job);
            self.short_burst = 0;
            self.decode_due = 0;
        }
        // Take complete groups only. At most SLOTS + 3 jobs can be pending.
        while self.pending.len() < SLOTS {
            let Ok(group) = incoming.try_recv() else {
                break;
            };
            self.pending.extend(group);
        }
        self.pending.retain(|job| !job.cancelled());
        #[cfg(feature = "paged-context")]
        if self.slots.iter().all(|slot| slot.retired) {
            for mut job in self.pending.drain(..) {
                job.ticket.outcome = Outcome::Error;
                job.report_failure(&anyhow!("no usable paged GPU sessions"));
            }
            return true;
        }

        // Short prompts (including cache hits) can join the next decode batch
        // immediately. Cap overtaking to give the oldest long prompt a turn.
        if self.short_burst < SLOTS
            && let Some((index, choice)) = self.shortest(&[])
        {
            let slot = self.admit(index, choice);
            self.short_burst += 1;
            self.decode_due = self.decode_due.max(1);
            if !self.tuning.group_prefill || !self.short_group(slot, model) {
                self.prefill(model, slot, incoming);
            }
            return true;
        }
        if !decoding || self.decode_due == 0 {
            if partial.is_none()
                && let Some(job) = self.pending.first()
                && let Some(choice) = self.choose(&job.request)
            {
                partial = Some(self.admit(0, choice));
            }
            if let Some(slot) = partial {
                self.short_burst = 0;
                self.decode_due = DECODE_STEPS;
                self.prefill(model, slot, incoming);
                return true;
            }
        }
        if decoding {
            self.decode_due = self.decode_due.saturating_sub(1);
            self.decode(model);
        }
        true
    }
}

#[cfg(all(test, not(any(feature = "long-context", feature = "paged-context"))))]
#[path = "concurrency_gpu_tests.rs"]
mod concurrency_gpu_tests;

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::{
        chat::Chat, generation::Controls, grammar::Grammar, tokenizer::Tekken, weights::Plan,
    };
    use serde_json::json;
    use std::{env, path::PathBuf};

    pub(super) fn case(tok: &Tekken, i: usize, temp: f64) -> Result<Request> {
        let schema = json!({"type":"object","properties":{
            "city":{"type":"string","enum":["Paris","Oslo","Berlin"]},
            "numbers":{"type":"array","items":{"type":"integer","enum":[1,2,3]},"minItems":12,"maxItems":12}},
            "required":["city","numbers"],"additionalProperties":false});
        let mut body = json!({"messages":[{"role":"user","content":format!("Task {i}. Return Paris and 12 numbers, alternating 1, 2 and 3.")}],
                            "chat_template_kwargs":{"enable_thinking":false}});
        let fmt = json!({"type":"json_schema","json_schema":{"name":"visit","schema":schema,"strict":true}});
        if i == 1 {
            body["tools"] = json!([{"type":"function","function":{"name":"save_visit","strict":true,"parameters":schema}}]);
            body["tool_choice"] = json!({"type":"function","function":{"name":"save_visit"}});
        }
        let chat: Chat = serde_json::from_value(body)?;
        let mut ids = chat.encode(tok)?;
        if i == 3 {
            ids.splice(4..4, std::iter::repeat_n(1200, 2050));
        }
        let mut decoding = Decoding::new(Some(temp), Some(-71 + i as i64), Some(40), Some(0.9))?;
        let limit = if i == 2 { 64 } else { 160 };
        if i == 2 {
            decoding.min_tokens = limit;
        }
        let grammar = Grammar::compile(tok, matches!(i, 0 | 3).then_some(&fmt), Some(&chat))?;
        let generation = Controls::default().prepare(&ids, decoding, grammar, None)?;
        Ok(Request {
            prompt: Prompt {
                ids: ids.into(),
                images: None,
                cache_salt: Some(format!("test{i}").into()),
                client: None,
            },
            decoding,
            generation,
            limit,
            score: false,
        })
    }

    fn run_cases(
        s: &mut Scheduler,
        engine: &mut Engine,
        tok: &Tekken,
        n: usize,
        temp: f64,
        cache: bool,
    ) -> Result<(Vec<Vec<u32>>, usize, usize)> {
        let result = run_batch(s, engine, n, cache, |i| case(tok, i % 4, temp))?;
        for (i, row) in result.0.iter().enumerate() {
            if i % 4 != 2 {
                assert_eq!(row.last(), Some(&EOS), "truncated request {i}: {row:?}");
            }
            if i % 4 == 1 {
                assert_eq!(row[0], crate::chat::TOOL_CALL);
            }
        }
        Ok(result)
    }

    fn run_batch(
        s: &mut Scheduler,
        model: &mut impl Model,
        n: usize,
        cache: bool,
        request: impl Fn(usize) -> Result<Request>,
    ) -> Result<(Vec<Vec<u32>>, usize, usize)> {
        let (q, rx) = queue_for(s.slots.len());
        let mut outputs = Vec::new();
        for i in 0..n {
            let mut req = request(i)?;
            req.prompt.cache_salt = Some(format!("test{i}").into());
            let len = req.prompt.ids.len();
            outputs.push((q.submit(req)?, len));
        }
        let metrics = q.metrics.clone();
        drop(q);
        let mut ids = vec![vec![]; n];
        let mut done = vec![false; n];
        while s.step(model, &rx) {
            for (i, (output, len)) in outputs.iter().enumerate() {
                for chunk in output.rx.try_iter() {
                    let chunk = chunk?;
                    assert_eq!(chunk.cached_tokens, if cache { *len } else { 0 });
                    ids[i].extend(chunk.ids);
                    done[i] = chunk.finished;
                }
            }
        }
        assert!(done.iter().all(|v| *v));
        let counters = metrics.render();
        let value = |k: &str| {
            counters
                .lines()
                .find_map(|l| l.strip_prefix(k))
                .unwrap()
                .parse::<usize>()
                .unwrap()
        };
        let sparse = value("nosia_sparse_draft_tokens_total ");
        assert_eq!(sparse > 0, s.tuning.sparse_draft);
        Ok((
            ids,
            value("vllm:spec_decode_num_draft_tokens_total "),
            value("vllm:spec_decode_num_accepted_tokens_total "),
        ))
    }

    // Keep every row active for the whole unsplit reference. This exercises
    // ordinary nc_decode at full width without grammar or sparse verification.
    pub(super) fn check_plain_split(
        model: &mut impl Model,
        tok: &Tekken,
        n: usize,
        temp: f64,
    ) -> Result<()> {
        let request = |i: usize| {
            let mut decoding = Decoding::new(Some(temp), Some(71 + i as i64), Some(40), Some(0.9))?;
            decoding.min_tokens = 64;
            Ok(Request {
                prompt: Prompt {
                    images: None,
                    ids: tok
                        .chat(&format!("Explain how to sort {i} records by date."))?
                        .into(),
                    cache_salt: None,
                    client: None,
                },
                decoding,
                generation: None,
                limit: 64,
                score: false,
            })
        };
        let mut reference = None;
        for split_mtp in [false, true] {
            let mut s = Scheduler::new(n);
            s.tuning = crate::Tuning {
                split_mtp,
                ..Default::default()
            };
            for cached in [false, true] {
                let (ids, proposed, accepted) = run_batch(&mut s, model, n, cached, request)?;
                assert!(ids.iter().all(|row| row.len() == 64 && !row.contains(&EOS)));
                if split_mtp {
                    assert!(proposed >= n);
                } else {
                    assert_eq!(proposed, 0);
                }
                assert!(accepted <= proposed);
                if let Some(expected) = &reference {
                    assert_eq!(
                        &ids, expected,
                        "plain split={split_mtp} width={n} T={temp} cached={cached}"
                    );
                } else {
                    reference = Some(ids);
                }
                eprintln!(
                    "plain split={split_mtp} width={n} T={temp} cached={cached}: {accepted}/{proposed} accepted"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[cfg(not(any(feature = "long-context", feature = "paged-context")))]
    #[ignore = "requires exclusive GB10 access; loads the entire model"]
    fn split_mtp_ids_match_reference() -> Result<()> {
        ensure!(
            env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
            "require isolated GPU"
        );
        let dir = PathBuf::from(env::var_os("NANO_TEST_DIR").unwrap());
        let tok = Tekken::load(&dir.join("tekken.json"))?;
        let mut engine = Engine::load_reserved(&Plan::load(&dir)?, SLOTS)?;
        for n in 5..=SLOTS {
            for temp in [0., 0.7] {
                check_plain_split(&mut engine, &tok, n, temp)?;
                let mut s = Scheduler::new(n);
                let (reference, _, _) = run_cases(&mut s, &mut engine, &tok, n, temp, false)?;
                let mut trial = Scheduler::new(n);
                trial.tuning.split_mtp = true;
                trial.tuning.pairs = true;
                trial.tuning.sparse_draft = true;
                for cached in [false, true] {
                    let (ids, proposed, accepted) =
                        run_cases(&mut trial, &mut engine, &tok, n, temp, cached)?;
                    assert_eq!(ids, reference, "split width {n} T={temp} cached={cached}");
                    assert!(proposed > 0 && accepted <= proposed);
                    eprintln!(
                        "split width {n} T={temp} cached={cached}: {accepted}/{proposed} accepted"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires exclusive GB10 access; loads the entire model"]
    fn constrained_ids_match_single_step() -> Result<()> {
        ensure!(
            env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
            "require isolated GPU"
        );
        let dir = PathBuf::from(env::var_os("NANO_TEST_DIR").unwrap());
        let tok = Tekken::load(&dir.join("tekken.json"))?;
        let mut cached = Tekken::load(&dir.join("tekken.json"))?;
        cached.grammar_cache = crate::grammar::GrammarCache::new(32 << 20);
        let width = crate::server_sessions(None)?.min(4);
        let evidence = env::var_os("NANO_GB10_REFERENCE")
            .map(|path| -> Result<serde_json::Value> {
                let data: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
                ensure!(
                    data["version"] == "Nosia Nano 7.3.0"
                        && data["settings"]["context"] == crate::CONTEXT
                        && data["settings"]["sessions"] == width,
                    "wrong GB10 reference"
                );
                Ok(data)
            })
            .transpose()?;
        let mut engine = Engine::load_reserved(&Plan::load(&dir)?, width)?;
        if let Some(reference) = evidence {
            crate::gpu_tests::compare_gb10(&mut engine, &tok, &reference)?;
        }
        let mut corrected = false;
        let mut sparse_corrected = false;
        for n in [1, 2, 4].into_iter().filter(|&n| n <= width) {
            for temp in [0., 0.7] {
                let mut s = Scheduler::new(width);
                engine.set_trials(Default::default())?;
                let (reference, _, _) = run_cases(&mut s, &mut engine, &tok, n, temp, false)?;
                if n == width && temp > 0. {
                    for (fast, fused, native) in [
                        (true, false, false),
                        (false, true, false),
                        (false, false, true),
                        (true, true, true),
                    ] {
                        engine.set_trials(crate::Tuning {
                            fast_top_k: fast,
                            fused_prefill: fused,
                            native_expert: native,
                            ..Default::default()
                        })?;
                        let (ids, _, _) = run_cases(
                            &mut Scheduler::new(width),
                            &mut engine,
                            &tok,
                            n,
                            temp,
                            false,
                        )?;
                        assert_eq!(
                            ids, reference,
                            "ordinary top-k={fast}, fused prefill={fused}, native expert={native}"
                        );
                    }
                    engine.set_trials(Default::default())?;
                    // The preceding runs replaced the physical prefix banks.
                    s = Scheduler::new(width);
                    assert_eq!(
                        run_cases(&mut s, &mut engine, &tok, n, temp, false)?.0,
                        reference
                    );
                }
                s.tuning.pairs = true;
                let (actual, proposed, accepted) =
                    run_cases(&mut s, &mut engine, &tok, n, temp, true)?;
                assert_eq!(actual, reference, "cached batch {n} temperature {temp}");
                if n == 4 {
                    assert!(s.mixed_pair);
                }
                corrected |= s.continued_correction;
                let mut cold = Scheduler::new(width);
                cold.tuning.pairs = true;
                cold.tuning.parallel = true;
                engine.set_partial(true);
                let (again, _, _) = run_cases(&mut cold, &mut engine, &tok, n, temp, false)?;
                engine.set_partial(false);
                assert_eq!(again, reference, "cold batch {n} temperature {temp}");
                if n == 4 {
                    assert!(cold.mixed_pair);
                }
                corrected |= cold.continued_correction;
                assert!(proposed > 0);
                if n == 1 {
                    assert!(accepted > 0);
                }
                let mut sparse = Scheduler::new(width);
                sparse.tuning.pairs = true;
                sparse.tuning.sparse_draft = true;
                let mut sparse_counts = [None; 2];
                for hit in [false, true] {
                    let (ids, draft, kept) =
                        run_cases(&mut sparse, &mut engine, &tok, n, temp, hit)?;
                    assert_eq!(ids, reference, "sparse width {n} T={temp} cached={hit}");
                    assert!(draft > 0 && kept <= draft);
                    sparse_counts[usize::from(hit)] = Some((draft, kept));
                    if n == 4 {
                        assert!(sparse.mixed_pair);
                    }
                    eprintln!("sparse width {n}, T={temp}, cached={hit}: {kept}/{draft} accepted");
                }
                sparse_corrected |= sparse.continued_correction;
                // Compare proposal counts only within the same cache state:
                // the fourth cold prompt spans two prefill calls.
                let mut control = [None; 2];
                for (
                    name,
                    shared_int4,
                    gb10_pipeline,
                    gb10_fusion,
                    gb10_projections,
                    sparse_draft,
                ) in [
                    ("gb10", false, false, false, false, false),
                    ("gb10-int4", true, false, false, false, false),
                    ("throughput", true, true, false, false, false),
                    ("throughput-sparse", true, true, false, false, true),
                    ("throughput-fused", true, true, true, false, false),
                    ("throughput-fused-sparse", true, true, true, false, true),
                    ("throughput-projected", true, true, true, true, false),
                    ("throughput-projected-sparse", true, true, true, true, true),
                    ("throughput-attention", true, true, true, true, false),
                    ("throughput-attention-sparse", true, true, true, true, true),
                ] {
                    engine.set_trials(crate::Tuning {
                        fast_top_k: true,
                        fused_prefill: true,
                        native_expert: true,
                        gb10_kernels: true,
                        shared_int4,
                        gb10_pipeline,
                        gb10_fusion,
                        gb10_projections,
                        gb10_decode_attention: name.starts_with("throughput-attention"),
                        ..Default::default()
                    })?;
                    engine.set_partial(true);
                    let mut trial = Scheduler::new(width);
                    trial.tuning.pairs = true;
                    trial.tuning.gb10_first_pair = name.starts_with("throughput-attention");
                    trial.tuning.sparse_draft = sparse_draft;
                    for hit in [false, true] {
                        let (ids, draft, good) =
                            run_cases(&mut trial, &mut engine, &cached, n, temp, hit)?;
                        assert_eq!(ids, reference, "{name} width {n} T={temp} cached={hit}");
                        assert!(draft > 0 && good <= draft);
                        let at = usize::from(hit);
                        if !shared_int4 {
                            control[at] = Some((draft, good));
                        } else {
                            let expected = if sparse_draft {
                                sparse_counts[at]
                            } else {
                                control[at]
                            };
                            assert_eq!(
                                expected,
                                Some((draft, good)),
                                "{name} width {n} T={temp} cached={hit}"
                            );
                        }
                        eprintln!(
                            "{name} width {n}, T={temp}, cached={hit}: {good}/{draft} accepted"
                        );
                    }
                }
                engine.set_partial(false);
                eprintln!(
                    "width {n}, T={temp}: {} identical IDs, {accepted}/{proposed} accepted",
                    actual.iter().map(Vec::len).sum::<usize>()
                );
            }
        }
        assert!(
            sparse_corrected,
            "missing non-EOS sparse rejection followed by another step"
        );
        assert!(
            corrected,
            "no non-EOS correction followed by further decoding"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt(ids: Vec<u32>, salt: Option<&str>) -> Prompt {
        Prompt {
            ids: ids.into(),
            images: None,
            cache_salt: salt.map(Arc::from),
            client: None,
        }
    }

    fn request(id: u32, len: usize, limit: usize) -> Request {
        Request {
            prompt: prompt(vec![id; len], None),
            decoding: Decoding::default(),
            generation: None,
            limit,
            score: false,
        }
    }

    fn client(id: &str, interactive: bool) -> crate::access::Client {
        crate::access::Client {
            id: Some(id.to_owned()),
            max_requests: 2,
            max_tokens: 20,
            interactive,
        }
    }

    #[test]
    fn cancelled_input_releases_quota_before_scheduler_can_receive() -> Result<()> {
        let (q, rx) = queue_for(2);
        let q = q.for_client(client("busy", false));
        let out = q.submit_all(vec![request(12, 4, 6), request(13, 4, 6)])?;
        drop(out);
        assert!(q.limits.lock().unwrap().is_empty());
        let new = q.submit_all(vec![request(12, 4, 6), request(13, 4, 6)])?;
        let mut s = Scheduler::new(1);
        let mut m = Mock::default();
        s.step(&mut m, &rx);
        assert_eq!(m.prefills.len(), 1);
        drop(new);
        assert_eq!(q.limits.lock().unwrap()["busy"].requests, 1);
        drop(s);
        assert!(q.limits.lock().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn cancelled_groups_free_input_while_slots_and_pending_are_full() -> Result<()> {
        let (q, rx) = queue_for(4);
        let mut s = Scheduler::new(4);
        let mut model = Mock::default();
        let group = |id| q.submit_all((0..4).map(|_| request(id, 1, 64)).collect());
        let running = group(11)?;
        for _ in 0..4 {
            s.step(&mut model, &rx);
        }
        let waiting = [group(12)?, group(13)?];
        s.step(&mut model, &rx);
        assert!(s.slots.iter().all(|slot| slot.active.is_some()));
        assert_eq!(s.pending.len(), SLOTS);

        let busy = q.for_client(client("busy", false));
        for _ in 0..SLOTS {
            drop(busy.submit_all(vec![request(21, 4, 6), request(22, 4, 6)])?);
        }
        assert!(q.limits.lock().unwrap().is_empty());
        // No scheduler step or free slot is needed to admit the next group.
        let other = q.for_client(client("other", false));
        let out = other.submit_all(vec![request(31, 1, 1), request(32, 1, 1)])?;
        drop((running, waiting, busy, other, q));
        for index in 0..2 {
            assert!(s.step(&mut model, &rx));
            let chunk = out.rx.try_recv()??;
            assert_eq!(chunk.index, index);
            assert!(chunk.finished);
        }
        assert!(!s.step(&mut model, &rx));
        Ok(())
    }

    #[test]
    fn replacing_cancelled_input_preserves_fifo_and_group_capacity() -> Result<()> {
        let (q, rx) = queue_for(2);
        let mut live = (0..SLOTS)
            .map(|i| q.submit(request(10 + i as u32, 1, 1)))
            .collect::<Result<Vec<_>>>()?;
        drop(live.remove(1));
        let pair = || vec![request(31, 1, 1), request(32, 1, 1)];
        let _last = q.submit_all(pair())?;
        assert!(q.submit_all(pair()).is_err());
        drop(q);
        for i in (0..SLOTS).filter(|&i| i != 1) {
            let group = rx.try_recv()?;
            assert_eq!(group.len(), 1);
            assert_eq!(group[0].request.prompt.ids[0], 10 + i as u32);
        }
        let group = rx.recv()?;
        assert_eq!(group.len(), 2);
        assert_eq!((group[0].index, group[1].index), (0, 1));
        assert!(matches!(
            rx.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
        Ok(())
    }

    #[test]
    fn busy_input_does_not_block_decode() -> Result<()> {
        let (q, rx) = queue_for(1);
        let _running = q.submit(request(11, 1, 64))?;
        let mut s = Scheduler::new(1);
        let mut model = Mock::default();
        s.step(&mut model, &rx);

        let submitting = q.input.lock().unwrap();
        let (done, progress) = sync_channel(1);
        let worker = std::thread::spawn(move || {
            s.step(&mut model, &rx);
            done.send(model.batches.len()).unwrap();
        });
        let batches = progress.recv_timeout(std::time::Duration::from_secs(2));
        drop(submitting);
        worker.join().unwrap();
        assert_eq!(batches?, 1);
        Ok(())
    }

    #[test]
    fn dropped_input_receiver_disconnects_outputs_and_rejects_new_groups() -> Result<()> {
        let (q, rx) = queue_for(2);
        let q = q.for_client(client("busy", false));
        let out = q.submit(request(11, 1, 1))?;
        // A producer can still hold the shared FIFO when the receiver exits.
        let _submitting = rx.input.clone();
        drop(rx);
        assert!(matches!(
            out.rx.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
        drop(out);
        assert!(
            q.submit_all(vec![request(21, 1, 1), request(22, 1, 1)])
                .is_err()
        );
        assert!(q.limits.lock().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn saturated_output_fails_before_emitting_another_choice() -> Result<()> {
        for fail in [false, true] {
            let (q, rx) = queue_for(2);
            let out = q.submit_all(vec![request(12, 2, 10000), request(13, 2, 10000)])?;
            let mut s = Scheduler::new(2);
            let mut m = Mock::default();
            for _ in 0..=OUTPUT_CAPACITY {
                s.step(&mut m, &rx);
            }
            if !fail {
                out.rx.try_recv()??;
            }
            m.fail_decode = fail;
            s.step(&mut m, &rx);
            assert!(out.check_delivery(&[false, false]).is_err());
            assert!(out.check_delivery(&[true, true]).is_ok());
        }
        Ok(())
    }

    #[test]
    fn quota_rejection_precedes_grammar_construction() -> Result<()> {
        let (q, rx) = queue_for(2);
        let q = q.for_client(client("busy", false));
        assert!(
            q.submit_prepared(vec![request(1, 10, 1), request(1, 10, 1)], |_| {
                panic!("must not compile grammar before admission")
            })
            .is_err()
        );
        assert!(
            q.submit_prepared(vec![request(1, 1, 1)], |_| {
                Err(anyhow!("invalid grammar"))
            })
            .is_err()
        );
        assert!(rx.try_recv().is_err() && q.limits.lock().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn multi_choice_reserves_all_or_none_and_drops_active_and_pending() -> Result<()> {
        let (q, rx) = queue_for(2);
        let q = q.for_client(client("pair", false));
        assert!(
            q.submit_all(vec![request(12, 4, 7), request(12, 4, 7)])
                .is_err()
        );
        assert!(rx.try_recv().is_err() && q.limits.lock().unwrap().is_empty());
        let out = q.submit_all(vec![request(12, 4, 6), request(12, 4, 6)])?;
        assert!(q.submit(request(77, 1, 1)).is_err());
        let mut s = Scheduler::new(2);
        let mut m = Mock::default();
        s.step(&mut m, &rx);
        assert_eq!(out.rx.try_recv()??.index, 0);
        assert_eq!(s.pending.len(), 1);
        drop(out);
        let other = q.for_client(client("second", false));
        let _keep = other.submit(request(12, 4, 1))?;
        s.step(&mut m, &rx);
        assert!(s.pending.is_empty() && s.slots.iter().all(|v| v.active.is_none()));
        assert!(q.limits.lock().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn stop_only_one_choice_and_reuse_its_verified_prompt() -> Result<()> {
        let (q, rx) = queue_for(2);
        let out = q.submit_all(vec![request(77, 3, 7), request(77, 3, 2)])?;
        let mut s = Scheduler::new(2);
        let mut m = Mock::default();
        s.step(&mut m, &rx);
        assert_eq!(out.rx.try_recv()??.index, 0);
        out.stop(0);
        s.step(&mut m, &rx);
        let other = out.rx.try_recv()??;
        assert_eq!((other.index, other.cached_tokens), (1, 3));
        s.step(&mut m, &rx);
        assert!(out.rx.try_recv()??.finished);
        assert!(out.rx.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn quota_counts_prompt_and_reserved_output_until_release() -> Result<()> {
        let (q, rx) = queue_for(2);
        let a = q.for_client(client("a", false));
        let b = q.for_client(client("b", false));
        let first = a.submit(request(77, 10, 5))?;
        assert!(a.submit(request(1, 1, 5)).is_err());
        let other = b.submit(request(77, 10, 5))?;
        let second = a.submit(request(78, 2, 3))?;
        assert!(a.submit(request(1, 1, 1)).is_err());
        drop(first);
        let mut s = Scheduler::new(2);
        let mut model = Mock::default();
        s.step(&mut model, &rx);
        assert!(a.submit(request(77, 10, 5)).is_ok());
        assert!(
            q.metrics
                .render()
                .contains("nosia_quota_rejections_total 2\n")
        );
        drop((second, other));
        drop(rx);
        drop(s);
        assert!(q.limits.lock().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn cancelled_image_releases_pixels_before_admission() -> Result<()> {
        let (q, _rx) = queue_for(1);
        let mut r = request(10, 2, 1);
        let mut images = vec![];
        crate::images::append(&crate::images::fixture(20, 20), &mut vec![], &mut images)?;
        let images: Arc<[_]> = images.into();
        let pixels = Arc::downgrade(&images);
        r.prompt.images = Some(Attachments::new(images));
        let stream = q.submit(r)?;
        assert!(pixels.upgrade().is_some());
        drop(stream);
        assert!(pixels.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn image_replay_checks_pixels_client_and_raw_marker_ids() -> Result<()> {
        let (q, rx) = queue_for(4);
        let a = q.for_client(client("a", false));
        let b = q.for_client(client("b", false));
        let red = crate::images::colored_fixture(20, 20, [255, 0, 0, 255]);
        let blue = crate::images::colored_fixture(20, 20, [0, 0, 255, 255]);
        let submit = |q: &Queue, url: &str, limit| {
            let mut r = request(10, 2, limit);
            let mut ids = vec![];
            let mut images = vec![];
            crate::images::append(url, &mut ids, &mut images)?;
            r.prompt.ids = ids.into();
            let images: Arc<[_]> = images.into();
            let pixels = Arc::downgrade(&images);
            r.prompt.images = Some(Attachments::new(images));
            Ok::<_, anyhow::Error>((q.submit(r)?, pixels))
        };
        let mut s = Scheduler::new(4);
        let mut model = Mock::default();
        let (owner, pixels) = submit(&a, &red, 8)?;
        s.step(&mut model, &rx);
        assert_eq!(owner.rx.try_recv()??.cached_tokens, 0);
        assert!(pixels.upgrade().is_none());
        for (client, url, expected) in [(&a, &red, 2), (&b, &red, 0), (&a, &blue, 0), (&a, &red, 2)]
        {
            let (next, pixels) = submit(client, url, 1)?;
            s.step(&mut model, &rx);
            assert_eq!(next.rx.try_recv()??.cached_tokens, expected);
            assert!(pixels.upgrade().is_none());
        }
        assert_eq!(model.copies, [(0, 1, 2)]);
        assert_eq!(model.projected, [0, 0, 0]); // owner, other client, different pixels
        let mut raw = request(10, 2, 1);
        raw.prompt.ids = [10, 13].into();
        let markers = a.submit(raw)?;
        s.step(&mut model, &rx);
        assert_eq!(markers.rx.try_recv()??.cached_tokens, 0);
        Ok(())
    }

    fn frames(first: &str, second: &str, pos: usize, len: usize) -> Result<Request> {
        let mut ids = vec![1];
        let mut images = vec![];
        crate::images::append(first, &mut ids, &mut images)?;
        ids.resize(pos, 77);
        crate::images::append(second, &mut ids, &mut images)?;
        ids.resize(len, 77);
        let mut req = request(1, 0, 1);
        req.prompt.ids = ids.into();
        req.prompt.images = Some(Attachments::new(images.into()));
        Ok(req)
    }

    #[test]
    fn image_checkpoints_cover_only_matching_frames_before_the_boundary() -> Result<()> {
        let red = crate::images::colored_fixture(56, 28, [255, 0, 0, 255]);
        let blue = crate::images::colored_fixture(56, 28, [0, 0, 255, 255]);
        let saved = [0, 0, 0, BLOCK, 2 * BLOCK, 2 * BLOCK + 1];
        for pos in [BLOCK - 1, BLOCK, BLOCK + 1] {
            let base = frames(&red, &blue, pos, 2 * BLOCK + 1)?.prompt;
            let mut next = frames(&red, &blue, pos, 2 * BLOCK + 1)?;
            assert_eq!(base.hit(&next, &saved), 2 * BLOCK + 1);
            next.prompt.cache_salt = Some("private".into());
            assert_eq!(base.hit(&next, &saved), 0);
            let swapped = frames(&blue, &red, pos, 2 * BLOCK + 1)?;
            assert_eq!(base.ids, swapped.prompt.ids);
            assert_eq!(base.hit(&swapped, &saved), 0);
            let edited = frames(&red, &red, pos, 2 * BLOCK + 1)?;
            assert_eq!(
                base.hit(&edited, &saved),
                if pos < BLOCK { 0 } else { BLOCK }
            );
            let raw = prompt(base.ids.to_vec(), None);
            next.prompt.cache_salt = None;
            assert_eq!(raw.hit(&next, &saved), 0);
            next.score = true;
            assert_eq!(base.hit(&next, &saved), 0);
        }
        Ok(())
    }

    #[test]
    fn image_continuation_projects_only_frames_with_remaining_patches() -> Result<()> {
        let frame = crate::images::fixture(56, 28); // two patches, then separator
        for pos in [BLOCK - 3, BLOCK - 2, BLOCK - 1, BLOCK] {
            let (q, rx) = queue_for(1);
            let mut s = Scheduler::new(1);
            let mut model = Mock::default();
            let mut original = frames(&frame, &frame, pos, BLOCK + 10)?;
            // Edit the tail so the last matching bank still splits the image.
            Arc::make_mut(&mut original.prompt.ids)[BLOCK + 9] = 78;
            let first = q.submit(original)?;
            for _ in 0..2 {
                s.step(&mut model, &rx);
            }
            assert_eq!(first.rx.try_recv()??.cached_tokens, 0);
            assert_eq!(model.projected, [1, pos]);
            model.projected.clear();
            let next = q.submit(frames(&frame, &frame, pos, BLOCK + 20)?)?;
            s.step(&mut model, &rx);
            assert_eq!(next.rx.try_recv()??.cached_tokens, BLOCK);
            assert_eq!(model.prefills.last(), Some(&(0, BLOCK, true, 0)));
            if pos + 2 <= BLOCK {
                assert!(model.projected.is_empty());
            } else {
                assert_eq!(model.projected, [pos]);
            }
            model.projected.clear();
            let appended = q.submit(frames(&frame, &frame, pos, BLOCK + 21)?)?;
            s.step(&mut model, &rx);
            assert_eq!(appended.rx.try_recv()??.cached_tokens, BLOCK + 20);
            assert!(model.projected.is_empty());
        }
        Ok(())
    }

    #[test]
    fn other_sessions_generate_between_two_images() -> Result<()> {
        let (q, rx) = queue_for(2);
        let mut s = Scheduler::new(2);
        let mut model = Mock::default();
        let running = q.submit(request(7, 5, 200))?;
        s.step(&mut model, &rx);
        while running.rx.try_recv().is_ok() {}
        // One frame at the end of the first block and three in the second.
        let frame = crate::images::fixture(56, 28);
        let (mut ids, mut images) = (vec![1], vec![]);
        let at = [BLOCK, BLOCK + 50, BLOCK + 60, BLOCK + 70];
        for pos in at {
            ids.resize(pos, 77);
            crate::images::append(&frame, &mut ids, &mut images)?;
        }
        ids.resize(2 * BLOCK + 10, 77);
        let images: Arc<[_]> = images.into();
        let pixels = Arc::downgrade(&images);
        let mut req = request(1, 0, 1);
        req.prompt.ids = ids.into();
        req.prompt.images = Some(Attachments::new(images));
        let visual = q.submit(req)?;
        let mut seen = vec![];
        while visual.rx.try_recv().is_err() {
            let before = model.projected.len();
            s.step(&mut model, &rx);
            if model.projected.len() > before {
                seen.push((model.projected[before..].to_vec(), model.prefills.len()));
                // The running request gets tokens before the next image.
                while running.rx.try_recv().is_ok() {}
                for _ in 0..DECODE_STEPS {
                    s.step(&mut model, &rx);
                }
                assert!(running.rx.try_recv().is_ok());
            }
            assert!(seen.len() < 10);
        }
        // The first block needs the lookahead and does not wait.
        assert_eq!(
            seen,
            [
                (vec![at[0]], 2),
                (vec![at[1]], 2),
                (vec![at[2]], 2),
                (vec![at[3]], 2)
            ]
        );
        assert!(pixels.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn active_and_idle_prefix_hits_require_client_and_salt() -> Result<()> {
        let (q, rx) = queue_for(4);
        let a = q.for_client(client("a", false));
        let b = q.for_client(client("b", false));
        let submit = |q: &Queue, salt: &str, limit| {
            let mut r = request(77, 4, limit);
            r.prompt.cache_salt = Some(salt.into());
            q.submit(r)
        };
        let mut s = Scheduler::new(4);
        let mut model = Mock::default();
        let owner = submit(&a, "scope", 6)?;
        s.step(&mut model, &rx);
        assert_eq!(owner.rx.try_recv()??.cached_tokens, 0);
        for (q, salt, expected) in [(&b, "scope", 0), (&a, "other", 0), (&a, "scope", 4)] {
            let job = submit(q, salt, 1)?;
            s.step(&mut model, &rx);
            assert_eq!(job.rx.try_recv()??.cached_tokens, expected);
        }
        assert_eq!(model.copies.len(), 1);
        drop(owner);
        let c = q.for_client(client("c", false));
        let last = submit(&c, "scope", 1)?;
        s.step(&mut model, &rx);
        assert_eq!(last.rx.try_recv()??.cached_tokens, 0);
        assert_eq!(model.copies.len(), 1);
        Ok(())
    }

    #[test]
    #[cfg(not(any(feature = "long-context", feature = "paged-context")))]
    fn concurrency_trial_groups_one_window_in_slot_order_and_replays() -> Result<()> {
        let (q, rx) = queue_for(SLOTS);
        let mut s = Scheduler {
            tuning: crate::Tuning::parse(|k| (k == "NANO_GROUP_PREFILL").then(|| "1".into()))?,
            ..Default::default()
        };
        let mut m = Mock::default();
        for cached in [false, true] {
            let jobs = (0..SLOTS)
                .map(|i| q.submit(request(20 + i as u32, 259 - i, 1)))
                .collect::<Result<Vec<_>>>()?;
            for _ in 0..if cached { SLOTS } else { 1 } {
                s.step(&mut m, &rx);
            }
            assert_eq!(s.short_burst, SLOTS);
            for (i, job) in jobs.iter().enumerate() {
                let chunk = job.rx.try_recv()??;
                assert_eq!(chunk.ids, [20 + i as u32]);
                assert!(chunk.finished);
                assert_eq!(chunk.cached_tokens, if cached { 259 - i } else { 0 });
            }
        }
        Ok(())
    }

    #[test]
    fn concurrency_trial_compares_cost_per_committed_token() {
        for (elapsed, committed, enabled) in [(150, 16, true), (150, 12, false), (110, 8, false)] {
            let mut cost = WideTrial::default();
            cost.record(10_000, SLOTS);
            for _ in 0..8 {
                assert!(!cost.enabled());
                cost.record(100, SLOTS);
            }
            assert!(cost.enabled());
            cost.record(10_000, SLOTS);
            for _ in 0..8 {
                assert!(cost.enabled());
                cost.record(elapsed, committed);
            }
            assert_eq!(cost.enabled(), enabled);
            for _ in 0..8 {
                cost.record(if enabled { 120 } else { 100 }, SLOTS);
            }
            assert!(!cost.enabled());
        }
    }

    #[test]
    #[cfg(not(any(feature = "long-context", feature = "paged-context")))]
    fn concurrency_trial_trace_counts_the_final_call_before_slot_release() -> Result<()> {
        let (q, rx) = queue_for(SLOTS);
        let mut s = Scheduler {
            trace: Some(Vec::new()),
            ..Default::default()
        };
        s.tuning.wide_mtp = true;
        s.tuning.group_prefill = true;
        let clients = (0..SLOTS)
            .map(|i| q.submit(request(42 + i as u32, 13 + i, 12)))
            .collect::<Result<Vec<_>>>()?;
        drop(q);
        let mut m = Mock::default();
        while s.step(&mut m, &rx) {}
        let trace = s.trace.unwrap();
        assert_eq!(trace.len(), 10);
        assert_eq!(trace[0].phase, Some(WidePhase::FirstSingle));
        assert_eq!(trace[8].phase, Some(WidePhase::Baseline));
        assert_eq!(trace[9].phase, Some(WidePhase::FirstPair));
        assert_eq!(trace[9].width, SLOTS);
        assert_eq!(trace[9].proposed, SLOTS);
        assert_eq!(trace[9].accepted, SLOTS);
        assert!(trace[9].wide);
        assert_eq!(s.wide.phase, WidePhase::FirstSingle);
        assert!(clients.iter().all(|c| c.rx.try_iter().count() == 11));
        Ok(())
    }

    #[test]
    fn concurrency_trial_refreshes_an_unusually_fast_initial_baseline() {
        let mut cost = WideTrial::default();
        cost.record(100_000, SLOTS);
        for _ in 0..8 {
            cost.record(40, SLOTS);
        }
        cost.record(100_000, SLOTS);
        for (wide, elapsed, committed) in [
            (true, 63, 12),  // 42 per eight: loses to the early 40
            (false, 46, 8),  // ordinary work became more expensive
            (true, 66, 12),  // 44 now wins against 46
            (true, 72, 12),  // 48 loses
            (false, 48, 8),  // a tie confirms fallback
            (false, 100, 8), // one expensive window is insufficient
            (false, 48, 8),
        ] {
            for _ in 0..8 {
                assert_eq!(cost.enabled(), wide);
                cost.record(elapsed, committed);
            }
        }
        assert!(!cost.enabled());
    }

    #[test]
    fn concurrency_trial_retries_only_after_two_consecutive_cost_increases() {
        let mut cost = WideTrial::default();
        for _ in 0..9 {
            cost.record(30, SLOTS);
        }
        for _ in 0..9 {
            cost.record(51, 12); // 34 per eight
        }
        for (wide, elapsed, committed) in [
            (false, 31, 8), // loss confirmed
            (false, 37, 8), // transient increase
            (false, 34, 8), // tie resets the streak
            (false, 36, 8),
            (false, 42, 8),
            (true, 60, 12), // 40 beats the latest 42
            (true, 75, 12), // new losing price is 50
            (false, 42, 8),
            (false, 46, 8),
            (false, 48, 8),
            (false, 55, 8),
            (false, 51, 8),
        ] {
            for _ in 0..8 {
                assert_eq!(cost.enabled(), wide);
                cost.record(elapsed, committed);
            }
        }
        assert!(cost.enabled());
    }

    #[test]
    fn concurrency_trial_leaves_an_unproductive_verifier_off() {
        let mut cost = WideTrial::default();
        for _ in 0..9 {
            cost.record(30, SLOTS);
        }
        for _ in 0..9 {
            cost.record(50, SLOTS);
        }
        for _ in 0..8 {
            cost.record(30, SLOTS);
        }
        for _ in 0..64 {
            cost.record(60, SLOTS);
            assert!(!cost.enabled());
        }
    }

    #[test]
    #[cfg(not(any(feature = "long-context", feature = "paged-context")))]
    fn concurrency_trial_reserves_next_slot_for_a_pending_cache_hit() -> Result<()> {
        let (q, rx) = queue_for(2);
        let mut s = Scheduler::new(2);
        s.tuning.group_prefill = true;
        let mut m = Mock::default();
        let first = q.submit(request(31, 4, 6))?;
        let other = q.submit(request(32, 4, 6))?;
        let repeat = q.submit(request(31, 4, 6))?;
        s.step(&mut m, &rx);
        assert_eq!(first.rx.try_recv()??.cached_tokens, 0);
        assert!(other.rx.try_recv().is_err());
        s.step(&mut m, &rx);
        assert_eq!(repeat.rx.try_recv()??.cached_tokens, 4);
        assert_eq!(m.copies.len(), 1);
        Ok(())
    }

    #[test]
    #[cfg(not(any(feature = "long-context", feature = "paged-context")))]
    fn concurrency_trial_respects_short_boundaries_and_cache_scope() -> Result<()> {
        for kind in [
            "image", "score", "biased", "sample", "large", "repeat", "append", "salt",
        ] {
            let (q, rx) = queue_for(2);
            let mut s = Scheduler::new(2);
            s.tuning.group_prefill = true;
            let mut m = Mock::default();
            let a = q.submit(request(31, 4, 3))?;
            let mut req = request(32, 5, 1);
            match kind {
                "image" => {
                    let mut images = vec![];
                    let mut ids = vec![32; 3];
                    crate::images::append(&crate::images::fixture(20, 20), &mut ids, &mut images)?;
                    req.prompt.ids = ids.into();
                    req.prompt.images = Some(Attachments::new(images.into()));
                }
                "score" => req.score = true,
                "biased" => {
                    let controls: crate::generation::Controls =
                        serde_json::from_value(serde_json::json!({"logit_bias":{"2":2}}))?;
                    req.generation = controls.prepare(&req.prompt.ids, req.decoding, None, None)?;
                }
                "sample" => req.decoding.temperature = 0.7,
                "large" => req = request(32, BLOCK - 3, 1),
                "append" => req = request(31, 7, 1),
                "repeat" | "salt" => {
                    req = request(31, 4, 1);
                    req.prompt.cache_salt = (kind == "salt").then(|| "another".into());
                }
                _ => unreachable!(),
            }
            let b = q.submit(req)?;
            s.step(&mut m, &rx);
            assert_eq!(a.rx.try_recv()??.ids, [31]);
            if kind != "salt" {
                assert!(b.rx.try_recv().is_err(), "{kind}");
                s.step(&mut m, &rx);
            }
            assert_eq!(
                b.rx.try_recv()??.cached_tokens,
                if matches!(kind, "repeat" | "append") {
                    4
                } else {
                    0
                }
            );
            assert_eq!(m.prefills.len(), if kind == "salt" { 0 } else { 2 });
        }
        Ok(())
    }

    #[test]
    #[cfg(not(any(feature = "long-context", feature = "paged-context")))]
    fn concurrency_trial_only_publishes_successful_live_slots() -> Result<()> {
        for fail_prefill in [false, true] {
            let (q, rx) = queue_for(3);
            let mut s = Scheduler::new(3);
            s.tuning.group_prefill = true;
            let a = q.submit(request(7, 1, 1))?;
            let b = q.submit(request(8, 2, 1))?;
            let c = q.submit(request(9, 3, 1))?;
            let mut m = Mock {
                fail_prefill,
                cancel_in_group: Some(b.states[0].clone()),
                ..Default::default()
            };
            s.step(&mut m, &rx);
            assert!(b.rx.try_recv().is_err());
            for output in [a, c] {
                assert_eq!(output.rx.try_recv()?.is_err(), fail_prefill);
            }
            assert!(s.slots.iter().all(|slot| slot.active.is_none()));
            let counters = q.metrics.render();
            assert!(counters.contains("nosia_group_prefill_batches_total 1\n"));
            s.tuning.group_prefill = false;
            m.fail_prefill = false;
            for i in [1, 3, 2] {
                let retry = q.submit(request(6 + i as u32, i, 1))?;
                s.step(&mut m, &rx);
                assert_eq!(
                    retry.rx.try_recv()??.cached_tokens,
                    if fail_prefill || i == 2 { 0 } else { i }
                );
            }
        }
        Ok(())
    }

    #[test]
    #[cfg(not(any(feature = "long-context", feature = "paged-context")))]
    fn concurrency_trial_wide_checks_every_row_and_returns_sixteen_ids() -> Result<()> {
        for excluded in [false, true] {
            let (q, rx) = queue_for(SLOTS);
            let mut s = Scheduler {
                tuning: crate::Tuning::parse(|k| (k == "NANO_WIDE_MTP").then(|| "1".into()))?,
                ..Default::default()
            };
            let mut m = Mock::default();
            let clients = (0..SLOTS)
                .map(|i| {
                    let mut req = request(42 + i as u32, 13 + i, 12);
                    if excluded && i == 7 {
                        req.decoding.temperature = 0.7;
                    }
                    q.submit(req)
                })
                .collect::<Result<Vec<_>>>()?;
            drop(q);
            while s.step(&mut m, &rx) {}
            for (i, client) in clients.iter().enumerate() {
                let chunks = client.rx.try_iter().collect::<Result<Vec<_>, _>>()?;
                assert_eq!(chunks.iter().any(|c| c.ids.len() == 2), !excluded);
                assert!(chunks.last().unwrap().finished);
                assert_eq!(
                    chunks.into_iter().flat_map(|c| c.ids).collect::<Vec<_>>(),
                    vec![42 + i as u32; 12]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn interactive_priority_yields_to_an_unserved_client_and_oldest_work() -> Result<()> {
        let (q, rx) = queue_for(3);
        let bg = q.for_client(client("background", false));
        let fg = q.for_client(client("interactive", true));
        let a = bg.submit(request(11, 1, 4))?;
        let b = fg.submit(request(22, 4, 4))?;
        let c = fg.submit(request(23, 5, 4))?;
        let mut s = Scheduler::new(3);
        let mut model = Mock::default();
        s.step(&mut model, &rx);
        assert_eq!(b.rx.try_recv()??.ids, [22]);
        s.step(&mut model, &rx);
        assert_eq!(a.rx.try_recv()??.ids, [11]);
        s.step(&mut model, &rx);
        assert_eq!(c.rx.try_recv()??.ids, [23]);
        let (q, rx) = queue_for(1);
        let bg = q.for_client(client("background", false));
        let fg = q.for_client(client("interactive", true));
        let oldest = bg.submit(request(11, 2, 1))?;
        let mut s = Scheduler::new(1);
        for _ in 0..SLOTS {
            let recent = fg.submit(request(22, 1, 1))?;
            s.step(&mut model, &rx);
            assert_eq!(recent.rx.try_recv()??.ids, [22]);
        }
        let _recent = fg.submit(request(22, 1, 1))?;
        s.step(&mut model, &rx);
        assert_eq!(oldest.rx.try_recv()??.ids, [11]);
        Ok(())
    }

    #[derive(Default)]
    struct Mock {
        #[cfg(feature = "paged-context")]
        released: Vec<(usize, bool)>,
        #[cfg(feature = "paged-context")]
        failed_releases: usize,
        validate_grammar: bool,
        draft_counts: Vec<usize>,
        staged: Vec<Staged>,
        committed: Vec<i32>,
        prefills: Vec<(usize, usize, bool, usize)>,
        projected: Vec<usize>,
        cold_pairs: Vec<(usize, usize)>,
        saved: [Checkpoints; SLOTS],
        copies: Vec<(usize, usize, usize)>,
        batches: Vec<Vec<usize>>,
        fail_prefill: bool,
        cancel_in_group: Option<Arc<ChoiceState>>,
        fail_decode: bool,
    }

    impl Model for Mock {
        #[cfg(feature = "paged-context")]
        fn reclaim(&mut self, slot: usize, cached: bool) -> Result<()> {
            self.released.push((slot, cached));
            if self.failed_releases > 0 {
                self.failed_releases -= 1;
                return Err(anyhow!("simulated persistent driver failure"));
            }
            Ok(())
        }
        fn stage(
            &mut self,
            slots: &[usize],
            _: &[u32],
            drafts: &[SparseDraft],
        ) -> Result<Vec<Staged>> {
            self.draft_counts = drafts.iter().map(|d| d.count).collect();
            Ok(self.staged.drain(..slots.len()).collect())
        }
        fn commit(&mut self, _: &[usize], counts: &[i32]) -> Result<()> {
            self.committed = counts.to_vec();
            ensure!(!self.fail_decode, "commit failed");
            Ok(())
        }
        fn select(
            &mut self,
            state: &mut Generation,
            row: usize,
            original: u32,
        ) -> Result<(u32, Option<Selection>)> {
            if self.validate_grammar {
                state.grammar_mut().unwrap().advance(original)?;
                return Ok((original, None));
            }
            Ok((original + 1 + row as u32, None))
        }

        fn project(&mut self, images: &[Image], job: &Job) -> Result<Projected> {
            self.projected.extend(images.iter().map(|im| im.key.start));
            Projected::layout(images, &job.request.prompt.ids)
        }

        fn prefill(
            &mut self,
            slot: usize,
            a: &mut Active,
            end: usize,
            mode: PrefillMode,
        ) -> Result<Option<u32>> {
            assert_eq!(mode == PrefillMode::Resume, a.resume());
            if mode == PrefillMode::ColdPair {
                assert_eq!(end - a.start, 2 * BLOCK);
                self.cold_pairs.push((slot, a.start));
            }
            self.prefills
                .push((slot, a.start, a.resume(), a.scores.len()));
            let ids = &a.job.request.prompt.ids;
            if a.start == 0 || a.resume() {
                if a.resume() {
                    assert!(self.saved[a.source].contains(&a.start));
                    if a.source != slot {
                        self.copies.push((a.source, slot, a.start));
                        self.saved[slot] = self.saved[a.source];
                    }
                }
                crate::engine::plan_checkpoints(&mut self.saved[slot], a.start, ids.len());
            }
            ensure!(!self.fail_prefill, "prefill failed");
            Ok((end == ids.len()).then_some(ids[0]))
        }

        fn checkpoints(&self, slot: usize) -> Result<Checkpoints> {
            Ok(self.saved[slot])
        }

        fn group_prefill(&mut self, inputs: &[(usize, &[u32], usize)]) -> Result<Vec<u32>> {
            if let Some(state) = self.cancel_in_group.take() {
                state.signal.store(CANCELLED, Ordering::Release);
            }
            ensure!(!self.fail_prefill, "group failed");
            assert!((2..=SLOTS).contains(&inputs.len()));
            assert!(inputs.iter().map(|x| x.1.len()).sum::<usize>() <= BLOCK);
            Ok(inputs
                .iter()
                .map(|&(slot, ids, _)| {
                    crate::engine::plan_checkpoints(&mut self.saved[slot], 0, ids.len());
                    ids[0]
                })
                .collect())
        }

        fn decode(
            &mut self,
            slots: &[usize],
            tokens: &[u32],
            remaining: &[usize],
            wide: bool,
        ) -> Result<(Vec<Vec<u32>>, usize)> {
            self.batches.push(slots.to_vec());
            ensure!(!self.fail_decode, "decode failed");
            // Mirror nc_decode with all proposals accepted. Only a singleton
            // can use the full verifier; paired rows share SLOTS scratch rows.
            let width = if slots.len() == 1 {
                remaining[0].min(VERIFY)
            } else if (wide || slots.len() <= SLOTS / 2) && remaining.iter().all(|&n| n >= 2) {
                2
            } else {
                1
            };
            let proposed = slots.len() * (width - 1);
            Ok((tokens.iter().map(|&id| vec![id; width]).collect(), proposed))
        }
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn raw_comparison_prompts_are_valid() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        for i in 0..4 {
            let mut req = super::gpu_tests::case(&tok, i, 0.7)?;
            assert_eq!(req.generation.is_none(), i == 2);
            if let Some(g) = req.generation.as_mut() {
                assert!(g.can_pair());
                g.grammar_mut().unwrap().mask()?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn sparse_drafts_preserve_slot_order_and_target_checks() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        let (q, rx) = queue();
        let mut s = Scheduler::default();
        s.tuning.pairs = true;
        s.tuning.sparse_draft = true;
        let mut model = Mock::default();
        let plain = q.submit(request(1300, 1, 4))?;
        s.step(&mut model, &rx);
        let mut req = super::gpu_tests::case(&tok, 1, 0.7)?;
        req.prompt = prompt(vec![crate::chat::TOOL_CALL], None);
        model.validate_grammar = true;
        let named = q.submit(req)?;
        s.step(&mut model, &rx);
        assert!(plain.rx.try_recv()?.is_ok() && named.rx.try_recv()?.is_ok());
        model.staged = vec![
            Staged {
                first: 1301,
                proposal: 1301,
                second: 1302,
                sparse: 0,
            },
            Staged {
                first: -1,
                proposal: crate::chat::TOOL_CALL,
                second: 1100,
                sparse: 1,
            },
        ];
        s.step(&mut model, &rx);
        assert_eq!(model.draft_counts, [0, 1]);
        assert!(
            q.metrics
                .render()
                .contains("nosia_sparse_draft_tokens_total 1\n")
        );
        assert_eq!(model.committed, [2, 1]);
        assert_eq!(plain.rx.try_recv()??.ids, [1301, 1302]);
        assert!(named.rx.try_recv()?.is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn staged_errors_never_publish_the_invalid_prefix() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        for fail in [false, true] {
            let (q, rx) = queue();
            let mut s = Scheduler::default();
            s.tuning.pairs = true;
            s.tuning.parallel = true;
            let mut model = Mock::default();
            let mut out = Vec::new();
            for i in 0..3 {
                let mut req = request(1200 + i, 1, 3);
                if i != 1 {
                    let g = crate::grammar::Grammar::compile(
                        &tok,
                        Some(&serde_json::json!({"type":"json_object"})),
                        None,
                    )?;
                    req.generation = crate::generation::Controls::default().prepare(
                        &req.prompt.ids,
                        req.decoding,
                        g,
                        None,
                    )?;
                }
                out.push(q.submit(req)?);
                s.step(&mut model, &rx);
                assert!(out[i as usize].rx.try_recv()?.is_ok());
            }
            model.staged = vec![
                Staged {
                    first: 1000,
                    proposal: 1001,
                    second: 2000,
                    sparse: 0,
                },
                Staged {
                    first: 1001,
                    proposal: 1001,
                    second: EOS as i32,
                    sparse: 0,
                },
                Staged {
                    first: 1002,
                    proposal: 1007,
                    second: -1,
                    sparse: 0,
                },
            ];
            model.fail_decode = fail;
            s.step(&mut model, &rx);
            assert_eq!(model.committed, [2, 2, 1]);
            assert!(out[2].rx.try_recv()?.is_err());
            assert!(s.slots[2].cache.is_none());
            if fail {
                assert!(out[0].rx.try_recv()?.is_err());
                assert!(out[1].rx.try_recv()?.is_err());
                assert!(s.slots.iter().all(|slot| slot.cache.is_none()));
            } else {
                assert_eq!(out[0].rx.try_recv()??.ids, [1001, 2002]);
                assert_eq!(out[1].rx.try_recv()??.ids, [1001, EOS]);
            }
        }
        Ok(())
    }

    #[test]
    fn pair_rejects_bad_targets_and_skips_unaccepted_rows() {
        let row = Staged {
            proposal: 1200,
            first: 1200,
            second: 1199,
            sparse: 0,
        };
        assert_eq!(row.resolve(|_, t| Ok(t)).unwrap(), [1200, 1199]);
        let broken = Staged { second: -2, ..row };
        assert!(broken.resolve(|_, t| Ok(t)).is_err());
        for token in [EOS, 1234] {
            assert_eq!(
                broken
                    .resolve(|i, _| {
                        assert_eq!(i, 0);
                        Ok(token)
                    })
                    .unwrap(),
                [token]
            );
        }
        assert!(Staged { first: -1, ..row }.resolve(|_, t| Ok(t)).is_err());
        assert_eq!(row.resolve(|i, t| Ok(t + i as u32)).unwrap(), [1200, 1200]);
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn invalid_second_grammar_token_publishes_neither_token() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        let piece = |text: &str| -> Result<u32> {
            let mut ids = Vec::new();
            tok.encode(text, &mut ids)?;
            assert_eq!(ids.len(), 1);
            Ok(ids[0])
        };
        let mut req = request(piece("{")?, 1, 4);
        let grammar = crate::grammar::Grammar::compile(
            &tok,
            Some(&serde_json::json!({"type":"json_object"})),
            None,
        )?;
        req.generation = crate::generation::Controls::default().prepare(
            &req.prompt.ids,
            req.decoding,
            grammar,
            None,
        )?;
        let name = piece("\"")?;
        let (q, rx) = queue();
        let mut s = Scheduler::default();
        s.tuning.pairs = true;
        let mut model = Mock {
            validate_grammar: true,
            staged: vec![Staged {
                first: name as i32,
                proposal: name,
                second: EOS as i32,
                sparse: 0,
            }],
            ..Mock::default()
        };
        let answer = q.submit(req)?;
        s.step(&mut model, &rx);
        assert_eq!(answer.rx.try_recv()??.ids, [piece("{")?]);
        s.step(&mut model, &rx);
        assert_eq!(model.committed, [1]);
        let Err(error) = answer.rx.try_recv()? else {
            panic!("invalid pair published")
        };
        assert!(error.to_string().contains("outside grammar"));
        assert!(s.slots[0].cache.is_none());
        assert!(answer.rx.try_recv().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn constrained_pair_eligibility() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        let format = serde_json::json!({"type":"json_object"});
        let eligible =
            |width: usize, limit: usize, penalty: f64, top: Option<usize>| -> Result<bool> {
                let mut s = Scheduler::default();
                s.tuning.pairs = true;
                let (q, rx) = queue();
                let mut pending = Vec::new();
                let mut model = Mock::default();
                for i in 0..width {
                    let mut req = request(1200 + i as u32, 1, limit);
                    if i == 0 {
                        let c: crate::generation::Controls = serde_json::from_value(
                            serde_json::json!({"frequency_penalty":penalty}),
                        )?;
                        let g = crate::grammar::Grammar::compile(&tok, Some(&format), None)?;
                        req.generation = c.prepare(&req.prompt.ids, req.decoding, g, top)?;
                    }
                    pending.push(q.submit(req)?);
                    s.step(&mut model, &rx);
                }
                Ok(s.can_pair(&(0..width).collect::<Vec<_>>()))
            };
        assert!(eligible(1, 3, 0., None)?);
        assert!(eligible(4, 3, 0., None)?);
        assert!(!eligible(5, 3, 0., None)?);
        assert!(!eligible(2, 2, 0., None)?);
        assert!(!eligible(2, 4, 0., Some(0))?);
        assert!(!eligible(2, 4, 0.5, None)?);
        let mut s = Scheduler::default();
        s.tuning.pairs = true;
        let (q, rx) = queue();
        let mut model = Mock::default();
        let _plain = q.submit(request(1201, 1, 6))?;
        s.step(&mut model, &rx);
        assert!(!s.can_pair(&[0]));
        // The mock increments the first ID; a real chat BOS would become EOS.
        let mut structured = request(1203, 1, 6);
        let grammar = crate::grammar::Grammar::compile(&tok, Some(&format), None)?;
        structured.generation = crate::generation::Controls::default().prepare(
            &structured.prompt.ids,
            structured.decoding,
            grammar,
            None,
        )?;
        let _grammar = q.submit(structured)?;
        s.step(&mut model, &rx);
        assert!(s.can_pair(&[0, 1]));
        let mut req = request(1202, 1, 6);
        let controls: crate::generation::Controls =
            serde_json::from_value(serde_json::json!({"logit_bias":{"2":2}}))?;
        req.generation = controls.prepare(&req.prompt.ids, req.decoding, None, None)?;
        let _biased = q.submit(req)?;
        s.step(&mut model, &rx);
        assert!(!s.can_pair(&[0, 1, 2]));
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn split_mtp_restarts_mask_indices_after_each_commit() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        let mut s = Scheduler::default();
        s.tuning.pairs = true;
        s.tuning.split_mtp = true;
        let mut model = Mock::default();
        let (q, rx) = queue();
        let mut clients = Vec::new();
        for i in 0..SLOTS {
            let mut req = super::gpu_tests::case(&tok, 0, 0.7)?;
            req.prompt = prompt(vec![1200 + i as u32], None);
            clients.push(q.submit(req)?);
            s.step(&mut model, &rx);
            let first = 1300 + i as i32;
            model.staged.push(Staged {
                first,
                second: first + 100,
                proposal: first as u32 + 1 + 2 * (i as u32 % 4),
                sparse: 0,
            });
        }
        s.step(&mut model, &rx);
        assert!(model.batches.is_empty() && model.staged.is_empty());
        for (i, c) in clients.iter().enumerate() {
            let start = 1301 + i as u32 + 2 * (i as u32 % 4);
            assert_eq!(c.rx.try_iter().last().unwrap()?.ids, [start, start + 101]);
        }
        assert!(
            q.metrics
                .render()
                .contains("vllm:spec_decode_num_accepted_tokens_total 8\n")
        );
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to exercise the unconstrained GPU comparison offline"]
    fn plain_split_probe_exercises_both_cuda_batch_shapes() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        for n in 5..=SLOTS {
            let mut model = Mock::default();
            super::gpu_tests::check_plain_split(&mut model, &tok, n, 0.7)?;
            // 64 tokens including prefill. The mock always accepts a
            // proposal, so each split trial ends with a one-token tail.
            let slots = (0..n).collect::<Vec<_>>();
            let (left, right) = slots.split_at(n.div_ceil(2));
            let mut rounds = model.batches.iter().map(Vec::as_slice);
            for _ in 0..2 {
                for _ in 0..63 {
                    assert_eq!(rounds.next(), Some(slots.as_slice()));
                }
            }
            for _ in 0..2 {
                for _ in 0..31 {
                    assert_eq!(rounds.next(), Some(left));
                    assert_eq!(rounds.next(), Some(right));
                }
                assert_eq!(rounds.next(), Some(slots.as_slice()));
            }
            assert_eq!(rounds.next(), None);
        }
        Ok(())
    }

    #[test]
    fn split_mtp_balances_wide_batches_and_preserves_token_order() -> Result<()> {
        for n in 5..=SLOTS {
            for enabled in [false, true] {
                let (q, rx) = queue();
                let mut s = Scheduler::default();
                let mut model = Mock::default();
                if enabled {
                    s.tuning =
                        crate::Tuning::parse(|k| (k == "NANO_SPLIT_MTP").then(|| "1".into()))?;
                }
                let mut clients = Vec::new();
                for i in 0..n {
                    clients.push(q.submit(request(77 + i as u32, 1, 3))?);
                    s.step(&mut model, &rx);
                }
                s.step(&mut model, &rx);
                let slots: Vec<_> = (0..n).collect();
                if enabled {
                    let (left, right) = slots.split_at(n.div_ceil(2));
                    assert_eq!(model.batches, [left, right]);
                } else {
                    // Above CUDA's pair limit the unsplit batch advances by
                    // one token per slot and needs another decode round.
                    assert_eq!(model.batches, [slots.as_slice()]);
                    assert!(
                        s.slots[..n].iter().all(|slot| {
                            slot.active.as_ref().is_some_and(|a| a.remaining() == 1)
                        })
                    );
                    s.step(&mut model, &rx);
                    assert_eq!(model.batches, [slots.as_slice(), slots.as_slice()]);
                }
                let expected = if enabled { n } else { 0 };
                let metrics = q.metrics.render();
                for counter in ["draft", "accepted"] {
                    assert!(metrics.contains(&format!(
                        "vllm:spec_decode_num_{counter}_tokens_total {expected}\n"
                    )));
                }
                for (i, client) in clients.iter().enumerate() {
                    let ids = client
                        .rx
                        .try_iter()
                        .flat_map(|x| x.unwrap().ids)
                        .collect::<Vec<_>>();
                    assert_eq!(ids, vec![77 + i as u32; 3]);
                }
                assert!(s.slots.iter().all(|slot| slot.active.is_none()));
            }
        }
        Ok(())
    }

    #[test]
    fn split_mtp_keeps_short_tails_and_logprobs_out_of_the_verifier() -> Result<()> {
        let (q, rx) = queue();
        let mut s = Scheduler::default();
        s.tuning.split_mtp = true;
        let mut model = Mock::default();
        let mut clients = Vec::new();
        for i in 0..8 {
            let mut req = request(70 + i, 1, if i == 2 { 2 } else { 3 });
            if i == 5 {
                req.generation = crate::generation::Controls::default().prepare(
                    &req.prompt.ids,
                    req.decoding,
                    None,
                    Some(1),
                )?;
            }
            clients.push(q.submit(req)?);
            s.step(&mut model, &rx);
        }
        drop(clients.pop());
        s.step(&mut model, &rx);
        assert_eq!(model.batches, [vec![2, 5], vec![0, 1, 3], vec![4, 6]]);
        for (i, client) in clients.iter().enumerate() {
            let chunk = client.rx.try_iter().last().unwrap()?;
            assert_eq!(chunk.finished, i != 5);
            if i == 5 {
                assert_eq!(chunk.ids, [78]); // prefill +1, then row 1 in the plain batch
            } else {
                assert_eq!(chunk.ids, vec![70 + i as u32; if i == 2 { 1 } else { 2 }]);
            }
        }
        assert!(
            q.metrics
                .render()
                .contains("vllm:spec_decode_num_draft_tokens_total 5\n")
        );
        Ok(())
    }

    #[test]
    fn constrained_requests_select_their_own_row_and_skip_speculation() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let mut req = request(17, 7, 3);
        let controls = crate::generation::Controls::default();
        req.generation = controls
            .prepare(&req.prompt.ids, req.decoding, None, Some(1))
            .unwrap();
        let a = queue.submit(request(77, 3, 3)).unwrap();
        let b = queue.submit(req).unwrap();
        for _ in 0..4 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(
            a.rx.try_iter()
                .flat_map(|x| x.unwrap().ids)
                .collect::<Vec<_>>(),
            [77, 77, 77]
        );
        assert_eq!(
            b.rx.try_iter()
                .flat_map(|x| x.unwrap().ids)
                .collect::<Vec<_>>(),
            [18, 20, 22]
        );
    }

    #[test]
    fn metrics_track_prefill_replay_and_speculative_generation() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let first = queue.submit(request(17, BLOCK + 1, 4)).unwrap();
        assert!(
            queue
                .metrics
                .render()
                .contains("vllm:num_requests_waiting 1\n")
        );
        scheduler.step(&mut model, &rx);
        let during = queue.metrics.render();
        assert!(during.contains("vllm:num_requests_running 1\n"));
        assert!(during.contains("nosia_prefill_computed_tokens_total 2048\n"));
        assert!(during.contains("vllm:generation_tokens_total 0\n"));
        scheduler.step(&mut model, &rx);
        assert!(
            queue
                .metrics
                .render()
                .contains("vllm:generation_tokens_total 1\n")
        );
        scheduler.step(&mut model, &rx);
        assert_eq!(first.rx.try_iter().count(), 2);
        let _again = queue.submit(request(17, BLOCK + 1, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        let after = queue.metrics.render();
        for line in [
            "vllm:num_requests_waiting 0",
            "vllm:num_requests_running 0",
            "vllm:prompt_tokens_total 4098",
            "vllm:prompt_tokens_cached_total 2049",
            "vllm:prefix_cache_queries_total 4098",
            "vllm:prefix_cache_hits_total 2049",
            "vllm:generation_tokens_total 5",
            "vllm:spec_decode_num_draft_tokens_total 2",
            "vllm:spec_decode_num_accepted_tokens_total 2",
            "vllm:time_to_first_token_seconds_count 2",
            "vllm:inter_token_latency_seconds_count 3",
            "vllm:e2e_request_latency_seconds_count 2",
            "vllm:request_decode_time_seconds_count 1",
            "vllm:request_time_per_output_token_seconds_count 1",
            "vllm:request_prefill_kv_computed_tokens_sum 2049",
            "nosia_kv_cache_used_tokens 2049",
        ] {
            assert!(after.lines().any(|l| l == line), "missing {line}");
        }
        // Other tests can compile grammars and run CUDA between scrapes.
        // Only this queue's counters must be unchanged by rendering them.
        fn queue_samples(report: &str) -> Vec<&str> {
            report
                .lines()
                .filter(|line| {
                    !line.starts_with("nosia_grammar_")
                        && !line.starts_with("nosia_prefix_copy_seconds_")
                        && !line.starts_with("nosia_cuda_upload_seconds_")
                        && !line.starts_with("nosia_paged_cache_mapped_bytes ")
                })
                .collect()
        }
        assert_eq!(
            queue_samples(&after),
            queue_samples(&queue.metrics.render())
        );
    }

    #[test]
    fn metrics_stop_string_is_a_completion() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let output = queue.submit(request(17, 4, 100)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(output.rx.try_recv().unwrap().unwrap().ids, [17]);
        output.stop(0);
        drop(output);
        drop(queue.submit(request(19, 3, 10)).unwrap());
        scheduler.step(&mut model, &rx);
        let text = queue.metrics.render();
        assert!(text.contains("nosia_requests_total{outcome=\"completed\"} 1\n"));
        assert!(text.contains("nosia_requests_total{outcome=\"cancelled\"} 1\n"));
        assert!(text.contains("vllm:e2e_request_latency_seconds_count 1\n"));
    }

    #[test]
    fn metrics_release_cancelled_failed_and_rejected_work() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let _failed = queue.submit(request(7, 1, 1)).unwrap();
        let waiting: Vec<_> = (1..SLOTS)
            .map(|_| queue.submit(request(8, 2, 1)).unwrap())
            .collect();
        assert!(queue.submit(request(9, 1, 1)).is_err());
        drop(waiting);
        model.fail_prefill = true;
        scheduler.step(&mut model, &rx);
        let text = queue.metrics.render();
        for line in [
            "vllm:num_requests_waiting 0",
            "vllm:num_requests_running 0",
            "nosia_requests_total{outcome=\"error\"} 1",
            "nosia_requests_total{outcome=\"rejected\"} 1",
            "nosia_requests_total{outcome=\"cancelled\"} 7",
            "nosia_kv_cache_used_tokens 0",
        ] {
            assert!(text.lines().any(|l| l == line), "missing {line}");
        }
    }

    #[test]
    fn limited_server_queues_work_beyond_its_reserved_caches() {
        for limit in 2..=4 {
            let (queue, rx) = queue();
            let mut scheduler = Scheduler::new(limit);
            let mut model = Mock::default();
            let outputs: Vec<_> = (0..=limit)
                .map(|i| queue.submit(request(10 + i as u32, 1, 3)).unwrap())
                .collect();
            for _ in 0..=limit {
                scheduler.step(&mut model, &rx);
            }
            assert_eq!(model.batches, [(0..limit).collect::<Vec<_>>()]);
            assert!(outputs[limit].rx.try_recv().is_err());
            scheduler.step(&mut model, &rx);
            assert_eq!(
                outputs[limit].rx.try_recv().unwrap().unwrap().cached_tokens,
                0
            );
            assert_eq!(model.prefills.last().unwrap().0, 0);
        }
    }

    #[test]
    #[ignore = "set TEKKEN_JSON for the offline retrieval fixtures"]
    fn archive_probes_cover_distinct_depths_at_the_context_limit() -> Result<()> {
        let tok = crate::Tekken::load(&std::path::PathBuf::from(
            std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        let mut codes = std::collections::HashSet::new();
        let mut offsets = vec![];
        for (percent, code) in crate::gpu_tests::ARCHIVE_CASES {
            let start = crate::CONTEXT * percent / 100;
            let ids = crate::gpu_tests::archive_prompt(&tok, crate::CONTEXT, start, code)?;
            assert!(codes.insert(code));
            offsets.push(percent);
            assert_eq!(ids.len() + 32, crate::CONTEXT);
            crate::validate(&ids, 32)?;
            assert!(crate::validate(&ids, 33).is_err());
            let mut marker = vec![];
            tok.encode(
                &format!("\nThe archive access code is {code}. Remember this code.\n"),
                &mut marker,
            )?;
            assert_eq!(&ids[start..start + marker.len()], marker);
            assert_eq!(
                ids.windows(marker.len()).filter(|w| *w == marker).count(),
                1
            );
            assert_eq!(&ids[ids.len() - 3..], &[4, 34, 35]);
        }
        assert_eq!(offsets, [10, 50, 90, 99]);
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to exercise the exact GPU test prompt without weights"]
    fn boundary_prompt_and_fork() -> Result<()> {
        let tok = crate::Tekken::load(&std::path::PathBuf::from(
            std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        let mut limits = vec![crate::CONTEXT];
        if crate::CONTEXT > 524288 {
            limits.insert(0, 524288);
        }
        for limit in limits {
            let ids = crate::gpu_tests::boundary_prompt(&tok, limit)?;
            let n = ids.len();
            assert_eq!(n + 32, limit);
            assert_eq!(ids[..2], [1, 3]);
            assert_eq!(ids[n - 3..], [4, 34, 35]);
            let mut text = Vec::new();
            for &id in &ids[2..n - 3] {
                assert!(id >= 1000);
                text.extend_from_slice(tok.piece(id)?);
            }
            let text = std::str::from_utf8(&text)?;
            assert_eq!(text.matches("BLUE-48217").count(), 1);
            assert!(
                text.contains("\nThe archive access code is BLUE-48217. Remember this code.\n")
            );
            assert!(text.ends_with("\nWhat is the archive access code? Reply with the code only."));
            crate::validate(&ids, 32)?;
            assert_eq!(crate::validate(&ids, 33).is_err(), limit == crate::CONTEXT);

            let ids: Arc<[u32]> = ids.into();
            let req = || {
                let mut r = request(1, 0, 32);
                r.prompt.ids = ids.clone();
                r.prompt.cache_salt = Some("archive".into());
                r
            };
            let (q, rx) = queue_for(2);
            let mut s = Scheduler::new(2);
            let mut model = Mock::default();
            let first = q.submit(req())?;
            let mut pos = 0;
            while pos < n {
                assert!(s.step(&mut model, &rx));
                assert_eq!(model.prefills.last(), Some(&(0, pos, false, 0)));
                pos = prefill_end(pos, n);
            }
            let calls = model.prefills.len();
            let saved = s.slots[0].checkpoints;
            assert!(saved.windows(2).all(|p| p[0] < p[1]));
            assert_eq!(saved[4], n / BLOCK * BLOCK);
            assert_eq!(saved[5], n);
            for boundary in saved {
                for edit in [boundary - 1, boundary] {
                    if edit == n {
                        continue;
                    }
                    let mut r = req();
                    Arc::make_mut(&mut r.prompt.ids)[edit] ^= 1;
                    let expected = saved
                        .iter()
                        .copied()
                        .filter(|&k| k <= edit)
                        .max()
                        .unwrap_or(0);
                    assert_eq!(s.choose(&r).unwrap().cached, expected);
                }
            }
            let mut separate = req();
            separate.prompt.cache_salt = Some("different".into());
            assert_eq!(s.choose(&separate).unwrap().cached, 0);
            let fork = q.submit(req())?;
            assert!(s.step(&mut model, &rx));
            assert_eq!(model.copies, [(0, 1, n)]);
            assert_eq!(s.slots[1].checkpoints, saved);
            assert_eq!(model.prefills.len(), calls + 1);
            drop(q);
            for _ in 0..=32 {
                if !s.step(&mut model, &rx) {
                    break;
                }
            }
            assert!(s.slots.iter().all(|slot| slot.active.is_none()));
            for (output, cached) in [(first, 0), (fork, n)] {
                let mut generated = 0;
                for chunk in output.rx.try_iter() {
                    let chunk = chunk?;
                    if generated == 0 {
                        assert_eq!(chunk.cached_tokens, cached);
                    }
                    generated += chunk.ids.len();
                    assert_eq!(chunk.finished, generated == 32);
                }
                assert_eq!(generated, 32);
            }
            #[cfg(feature = "paged-context")]
            assert_eq!(model.released, [(0, true), (1, true)]);
            eprintln!(
                "offline context={} prompt={n} prefill_calls={calls} checkpoints={saved:?} fork={n} synthetic_outputs=2x32",
                crate::CONTEXT
            );
        }
        Ok(())
    }

    #[test]
    fn group_adjacent_windows_without_losing_the_last_checkpoint() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let output = queue.submit(request(17, BLOCK * 6 + 43, 1)).unwrap();
        for _ in 0..5 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(
            model
                .prefills
                .iter()
                .map(|p| p.1 / BLOCK)
                .collect::<Vec<_>>(),
            [0, 1, 3, 5, 6]
        );
        assert!(output.rx.try_recv().unwrap().unwrap().finished);
        let again = queue.submit(request(17, BLOCK * 6, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(
            again.rx.try_recv().unwrap().unwrap().cached_tokens,
            BLOCK * 6
        );
    }

    #[test]
    fn singleton_accepts_a_full_verification_step() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let output = queue.submit(request(7, 8, 1 + VERIFY)).unwrap();
        scheduler.step(&mut model, &rx);
        scheduler.step(&mut model, &rx);
        assert_eq!(output.rx.try_recv().unwrap().unwrap().ids, vec![7]);
        let chunk = output.rx.try_recv().unwrap().unwrap();
        assert!(chunk.finished);
        assert_eq!(chunk.ids, vec![7; VERIFY]);
    }

    #[test]
    fn only_saved_boundaries_with_identical_salt() {
        let old = prompt(vec![7; BLOCK * 2 + 5], Some(""));
        let saved = [0, 0, 0, 0, BLOCK * 2, old.ids.len()];
        let mut next = request(7, BLOCK * 2 + 5, 1);
        assert_eq!(old.hit(&next, &saved), 0);
        next.prompt.cache_salt = Some(" ".into());
        assert_eq!(old.hit(&next, &saved), 0);
        next.prompt.cache_salt = Some("".into());
        next.decoding = Decoding::new(Some(0.7), Some(42), Some(40), Some(0.9)).unwrap();
        next.decoding.min_tokens = 1;
        assert_eq!(old.hit(&next, &saved), next.prompt.ids.len());
        next.score = true;
        assert_eq!(old.hit(&next, &saved), 0);
        next.score = false;
        for (len, expected) in [
            (BLOCK * 3, old.ids.len()),
            (BLOCK * 2, BLOCK * 2),
            (BLOCK * 2 - 1, 0),
            (BLOCK, 0),
        ] {
            next.prompt = prompt(vec![7; len], Some(""));
            assert_eq!(old.hit(&next, &saved), expected);
        }
        let mut ids = old.ids.to_vec();
        ids[BLOCK * 2] = 8;
        next.prompt = prompt(ids.clone(), Some(""));
        assert_eq!(old.hit(&next, &saved), BLOCK * 2);
        ids[BLOCK * 2 - 1] = 8;
        next.prompt = prompt(ids, Some(""));
        assert_eq!(old.hit(&next, &saved), 0);
        assert_eq!(
            prompt(vec![7; 15], None).hit(&request(7, 16, 1), &[0, 0, 0, 0, 0, 15]),
            15
        );
        assert_eq!(
            prompt(vec![7; 16], None).hit(&request(7, 15, 1), &[0, 0, 0, 0, 0, 15]),
            0
        );
    }

    #[test]
    fn prompt_end_resume_computes_only_the_suffix() -> Result<()> {
        for active in [false, true] {
            let (q, rx) = queue_for(2);
            let (mut scheduler, mut model) = (Scheduler::new(2), Mock::default());
            let owner = q.submit(request(7, 883, if active { 8 } else { 1 }))?;
            scheduler.step(&mut model, &rx);
            assert_eq!(owner.rx.try_recv()??.cached_tokens, 0);
            let mut next = request(7, 886, 1);
            Arc::make_mut(&mut next.prompt.ids)[883..].copy_from_slice(&[8, 9, 10]);
            let output = q.submit(next)?;
            scheduler.step(&mut model, &rx);
            assert_eq!(output.rx.try_recv()??.cached_tokens, 883);
            let slot = usize::from(active);
            assert_eq!(model.prefills, [(0, 0, false, 0), (slot, 883, true, 0)]);
            assert_eq!(
                model.copies,
                if active { vec![(0, 1, 883)] } else { vec![] }
            );
            assert!(
                q.metrics
                    .render()
                    .contains("nosia_prefill_computed_tokens_total 886\n")
            );
            assert_eq!(scheduler.slots[slot].checkpoints, [0, 0, 0, 0, 0, 886]);
        }
        Ok(())
    }

    #[test]
    fn prompt_end_resume_crossing_a_window_waits_for_the_running_prefill() -> Result<()> {
        let (q, rx) = queue_for(2);
        let (mut scheduler, mut model) = (Scheduler::new(2), Mock::default());
        let owner = q.submit(request(7, BLOCK - 1, 1))?;
        scheduler.step(&mut model, &rx);
        assert!(owner.rx.try_recv()??.finished);
        let long = q.submit(request(8, 3 * BLOCK, 1))?;
        scheduler.step(&mut model, &rx);
        let next = q.submit(request(7, BLOCK + 1, 1))?;
        scheduler.step(&mut model, &rx);
        assert!(long.rx.try_recv()??.finished);
        for _ in 0..2 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(next.rx.try_recv()??.cached_tokens, BLOCK - 1);
        Ok(())
    }

    #[test]
    fn prompt_end_resume_realigns_before_paired_windows() -> Result<()> {
        let (q, rx) = queue_for(1);
        let (mut scheduler, mut model) = (Scheduler::new(1), Mock::default());
        scheduler.tuning.gb10_first_pair = true;
        scheduler.tuning.gb10_fusion = true;
        for (len, cached, starts) in [
            (BLOCK - 1, 0, &[0][..]),
            (BLOCK + 1, BLOCK - 1, &[BLOCK - 1, BLOCK]),
            (BLOCK + 2, BLOCK + 1, &[BLOCK + 1]),
            (
                6 * BLOCK + 1,
                BLOCK + 2,
                &[BLOCK + 2, 2 * BLOCK, 4 * BLOCK, 6 * BLOCK],
            ),
        ] {
            model.prefills.clear();
            let output = q.submit(request(7, len, 1))?;
            for _ in starts {
                scheduler.step(&mut model, &rx);
            }
            assert_eq!(output.rx.try_recv()??.cached_tokens, cached);
            assert_eq!(
                model.prefills.iter().map(|p| p.1).collect::<Vec<_>>(),
                starts
            );
        }
        assert!(model.cold_pairs.is_empty());
        assert_eq!(
            scheduler.slots[0].checkpoints,
            [0, BLOCK, 2 * BLOCK, 4 * BLOCK, 6 * BLOCK, 6 * BLOCK + 1]
        );
        Ok(())
    }

    #[test]
    fn edited_long_prompt_reuses_the_longest_saved_window() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(1), Mock::default());
        let run = |scheduler: &mut Scheduler, model: &mut Mock, req: Request| {
            let output = queue.submit(req).unwrap();
            for _ in 0..250 {
                scheduler.step(model, &rx);
                if let Ok(chunk) = output.rx.try_recv() {
                    return chunk.unwrap().cached_tokens;
                }
            }
            panic!("prefill did not finish")
        };
        let original = || request(7, 500_000, 1);
        assert_eq!(run(&mut scheduler, &mut model, original()), 0);
        let mut edited = original();
        Arc::make_mut(&mut edited.prompt.ids)[350_000] = 8;
        // The third quintile falls in the pair ending at window 147.
        let hit = 147 * BLOCK;
        assert_eq!(run(&mut scheduler, &mut model, edited), hit);
        assert_eq!(run(&mut scheduler, &mut model, original()), hit);
        assert_eq!(run(&mut scheduler, &mut model, original()), 500_000);
        assert_eq!(
            run(&mut scheduler, &mut model, request(7, 499_712, 1)),
            499_712
        );
        assert_eq!(run(&mut scheduler, &mut model, request(7, hit, 1)), hit);
        assert_eq!(
            run(&mut scheduler, &mut model, request(7, hit - 1, 1)),
            99 * BLOCK
        );
    }

    #[test]
    fn first_pair_yields_early_when_other_work_is_known() -> Result<()> {
        for decoding in [true, false] {
            let (q, rx) = queue();
            let mut s = Scheduler::new(2);
            s.tuning.gb10_first_pair = true;
            let mut model = Mock::default();
            let first = q.submit(request(7, 2 * BLOCK, 1))?;
            let other = q.submit(if decoding {
                request(8, 46, 64)
            } else {
                request(8, 4 * BLOCK, 1)
            })?;
            if decoding {
                assert!(s.step(&mut model, &rx));
                assert_eq!(other.rx.try_recv()??.ids, [8]);
                assert!(s.step(&mut model, &rx));
                assert_eq!(model.batches.len(), 1);
            }
            assert!(s.step(&mut model, &rx));
            assert!(
                first.rx.try_recv().is_err(),
                "joined despite competing work"
            );
            let slot = usize::from(decoding);
            assert_eq!(s.slots[slot].active.as_ref().unwrap().start, BLOCK);
            drop(other);
            assert!(s.step(&mut model, &rx));
            assert!(first.rx.try_recv()??.finished);
        }
        Ok(())
    }

    #[test]
    fn multi_session_prefill_admits_a_new_client_after_the_first_pair() -> Result<()> {
        let (q, rx) = queue();
        let mut scheduler = Scheduler::new(2);
        scheduler.tuning.gb10_first_pair = true;
        scheduler.tuning.gb10_fusion = true;
        let mut model = Mock::default();
        let long = q.submit(request(17, 16 * BLOCK, 1))?;
        assert!(scheduler.step(&mut model, &rx));
        let short = q.submit(request(12, 46, 1))?;
        assert!(scheduler.step(&mut model, &rx));
        assert!(short.rx.try_recv()??.finished);
        let progress = |s: &Scheduler| s.slots[0].active.as_ref().unwrap().start;
        assert_eq!(progress(&scheduler), 2 * BLOCK);
        assert!(scheduler.step(&mut model, &rx));
        let next = if crate::CONTEXT == 270336 { 6 } else { 4 };
        assert_eq!(progress(&scheduler), next * BLOCK);
        for _ in 0..if crate::CONTEXT == 270336 { 3 } else { 6 } {
            assert!(scheduler.step(&mut model, &rx));
        }
        assert!(long.rx.try_recv()??.finished);
        if crate::CONTEXT == 270336 {
            assert_eq!(model.cold_pairs, [(0, 0), (0, 28672)]);
        } else {
            assert!(model.cold_pairs.is_empty());
        }
        model.prefills.clear();
        let last = q.submit(request(73, 10 * BLOCK, 1))?;
        let starts = if crate::CONTEXT == 270336 {
            vec![0, 4096, 12288]
        } else {
            vec![0, 4096, 8192, 12288, 16384]
        };
        for _ in &starts {
            assert!(scheduler.step(&mut model, &rx));
        }
        assert!(last.rx.try_recv()??.finished);
        assert_eq!(
            model.prefills.iter().map(|p| p.1).collect::<Vec<_>>(),
            starts
        );
        Ok(())
    }

    #[test]
    fn cold_pair_dispatch_requires_an_idle_text_request_on_270k() -> Result<()> {
        for (pair, fusion, scores, pending) in [
            (true, true, false, false),
            (false, true, false, false),
            (true, false, false, false),
            (true, true, true, false),
            (true, true, false, true),
        ] {
            let (q, rx) = queue();
            let mut scheduler = Scheduler::new(1);
            scheduler.tuning.gb10_first_pair = pair;
            scheduler.tuning.gb10_fusion = fusion;
            let mut model = Mock::default();
            let mut req = request(42, 3 * BLOCK + 1, 1);
            req.score = scores;
            let output = q.submit(req)?;
            let _waiting = pending
                .then(|| q.submit(request(43, 5 * BLOCK, 1)))
                .transpose()?;
            for _ in 0..3 {
                assert!(scheduler.step(&mut model, &rx));
            }
            assert!(output.rx.try_recv()??.finished);
            if crate::CONTEXT == 270336 && pair && fusion && !scores && !pending {
                assert_eq!(model.cold_pairs, [(0, BLOCK)]);
            } else {
                assert!(model.cold_pairs.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn wide_prefill_only_joins_full_uncontested_text_windows() -> Result<()> {
        for (len, score, wide, expected) in [
            (8192, false, true, vec![0]),
            (8192, true, true, vec![0, 2048, 6144]),
            (8193, false, false, vec![0, 4096, 8192]),
            (10241, false, true, vec![0, 2048, 10240]),
            (32768, false, true, vec![0, 8192, 16384, 24576]),
        ] {
            let (q, rx) = queue();
            let mut scheduler = Scheduler::new(1);
            scheduler.tuning.gb10_first_pair = true;
            scheduler.tuning.gb10_fusion = wide;
            let mut model = Mock::default();
            let mut req = request(42, len, 1);
            req.score = score;
            let output = q.submit(req)?;
            loop {
                assert!(scheduler.step(&mut model, &rx));
                if let Ok(chunk) = output.rx.try_recv() {
                    assert!(chunk?.finished);
                    break;
                }
            }
            let starts = model.prefills.iter().map(|p| p.1).collect::<Vec<_>>();
            if crate::CONTEXT == 270336 || !wide || score {
                assert_eq!(starts, expected);
            } else {
                assert!(starts.windows(2).all(|p| p[1] - p[0] <= 2 * BLOCK));
                assert!(len - starts.last().unwrap() <= 2 * BLOCK);
            }
        }
        Ok(())
    }

    #[test]
    fn wide_prefill_keeps_original_steps_on_resumed_prefixes() -> Result<()> {
        let (q, rx) = queue();
        let mut scheduler = Scheduler::new(1);
        scheduler.tuning.gb10_first_pair = true;
        scheduler.tuning.gb10_fusion = true;
        let mut model = Mock::default();
        let first = q.submit(request(17, BLOCK, 1))?;
        assert!(scheduler.step(&mut model, &rx));
        assert!(first.rx.try_recv()??.finished);
        let next = q.submit(request(17, 7 * BLOCK, 1))?;
        for expected in [3 * BLOCK, 5 * BLOCK] {
            assert!(scheduler.step(&mut model, &rx));
            let active = scheduler.slots[0].active.as_ref().unwrap();
            assert_eq!(active.cached, BLOCK);
            assert_eq!(active.start, expected);
        }
        assert!(scheduler.step(&mut model, &rx));
        assert_eq!(next.rx.try_recv()??.cached_tokens, BLOCK);
        assert!(model.cold_pairs.is_empty());
        Ok(())
    }

    #[test]
    fn wide_prefill_tail_plan_saves_three_internal_checkpoints() {
        let length = 12 * BLOCK;
        let mut saved = Checkpoints::default();
        crate::engine::plan_prefix(&mut saved, 0, length, true);
        saved.sort_unstable();
        assert_eq!(saved, [0, 6, 9, 10, 11, 12].map(|n| n * BLOCK));
        if crate::CONTEXT == 270336 {
            assert_eq!(prefill_boundary(8 * BLOCK, length, true, true), length);
        }
    }

    #[test]
    fn wide_prefill_requires_an_observably_empty_input_queue() -> Result<()> {
        for submitting in [true, false] {
            let (q, rx) = queue();
            let mut scheduler = Scheduler::new(1);
            scheduler.tuning.gb10_first_pair = true;
            scheduler.tuning.gb10_fusion = true;
            let mut model = Mock::default();
            let _output = q.submit(request(17, 9 * BLOCK, 1))?;
            assert!(scheduler.step(&mut model, &rx));
            let group = || q.submit_all((0..4).map(|_| request(4, 4, 1)).collect());
            let cancelled = [group()?, group()?];
            let _waiting = q.submit(request(12, 8, 1))?;
            drop(cancelled);
            let guard = submitting.then(|| q.input.lock().unwrap());
            assert!(scheduler.step(&mut model, &rx));
            drop(guard);
            assert_eq!(scheduler.slots[0].active.as_ref().unwrap().start, 3 * BLOCK);
            assert!(model.cold_pairs.is_empty());
        }
        Ok(())
    }

    #[test]
    fn wide_prefill_preserves_image_and_competing_client_boundaries() -> Result<()> {
        for visual in [true, false] {
            let (q, rx) = queue();
            let mut scheduler = Scheduler::new(1);
            scheduler.tuning.gb10_first_pair = true;
            scheduler.tuning.gb10_fusion = true;
            let mut model = Mock::default();
            let mut first = request(42, 4 * BLOCK, 1);
            if visual {
                let mut images = vec![];
                let mut ids = vec![42; 4 * BLOCK - 2];
                crate::images::append(&crate::images::fixture(20, 20), &mut ids, &mut images)?;
                first.prompt.ids = ids.into();
                first.prompt.images = Some(Attachments::new(images.into()));
            }
            let _output = q.submit(first)?;
            let _other = (!visual)
                .then(|| q.submit(request(17, 5 * BLOCK, 1)))
                .transpose()?;
            assert!(scheduler.step(&mut model, &rx));
            let submitted = scheduler.slots[0].active.as_ref().unwrap();
            assert_eq!(submitted.start, if visual { 2 * BLOCK } else { BLOCK });
            assert!(scheduler.step(&mut model, &rx));
            assert!(model.cold_pairs.is_empty());
        }
        Ok(())
    }

    #[test]
    fn scheduler_passes_the_same_prefill_boundary_to_the_model() -> Result<()> {
        let (queue, rx) = queue();
        let mut scheduler = Scheduler::new(1);
        scheduler.tuning.gb10_first_pair = true;
        let mut model = Mock::default();
        for (len, score, starts, cached) in [
            (4096, false, &[0][..], 0),
            (4096, false, &[2048], 2048),
            (4096, true, &[0, 2048], 0),
            (8193, false, &[0, 4096, 8192], 0),
            (6145, false, &[0, 2048, 6144], 0),
        ] {
            let mut req = request(if len == 4096 { 7 } else { len as u32 }, len, 1);
            req.score = score;
            if cached != 0 {
                Arc::make_mut(&mut req.prompt.ids)[cached] = 8;
            }
            model.prefills.clear();
            let output = queue.submit(req)?;
            for _ in starts {
                scheduler.step(&mut model, &rx);
            }
            let chunk = output.rx.try_recv()??;
            assert!(chunk.finished);
            assert_eq!(chunk.cached_tokens, cached);
            assert_eq!(chunk.scores.len(), if score { len } else { 0 });
            assert_eq!(
                model.prefills.iter().map(|p| p.1).collect::<Vec<_>>(),
                starts
            );
        }
        for (len, expected) in [(4096, 2048), (32768, 26624)] {
            let mut saved = Checkpoints::default();
            crate::engine::plan_checkpoints(&mut saved, 0, len);
            assert_eq!(saved.into_iter().filter(|x| *x < len).max(), Some(expected));
        }
        Ok(())
    }

    #[test]
    fn first_pair_preserves_all_planned_checkpoints_and_tails() {
        for blocks in 0..crate::CONTEXT / BLOCK {
            for tail in [0, 1, BLOCK - 1] {
                let len = blocks * BLOCK + tail;
                if len == 0 {
                    continue;
                }
                let regular = prefill_end(0, len);
                assert_eq!(prefill_boundary(0, len, false, false), regular);
                assert_eq!(prefill_boundary(0, len, false, true), regular);
                let paired = blocks > 0 && blocks.is_multiple_of(2);
                let first = prefill_boundary(0, len, true, false);
                assert_eq!(first, if paired { 2 * BLOCK } else { regular });
                let mut saved = Checkpoints::default();
                crate::engine::plan_checkpoints(&mut saved, 0, len);
                let mut calls = 0;
                let mut pos = 0;
                while pos < len {
                    let end = prefill_boundary(pos, len, true, false);
                    assert!(end > pos && end <= len && end - pos <= 2 * BLOCK);
                    if pos > 0 {
                        assert_eq!(end, prefill_end(pos, len));
                    }
                    for at in saved.iter().filter(|&&at| pos < at && at < end) {
                        assert!(paired && *at == pos + BLOCK && end == pos + 2 * BLOCK);
                    }
                    calls += 1;
                    pos = end;
                }
                assert_eq!(calls, blocks.div_ceil(2) + usize::from(tail != 0));
                assert_eq!(prefill_boundary(len, len, true, false), len);
            }
        }
    }

    #[test]
    fn tail_checkpoints_reuse_late_edits_at_fixed_storage() -> Result<()> {
        let cfg = crate::Tuning::parse(|k| (k == "NANO_PREFIX_POLICY").then(|| "tail".into()))?;
        assert_eq!(cfg.banks(), 6);
        let mut saved = Checkpoints::default();
        crate::engine::plan_prefix(
            &mut saved,
            0,
            500_000,
            cfg.prefix == crate::PrefixPolicy::Tail,
        );
        saved.sort_unstable();
        assert_eq!(saved, [249856, 374784, 436224, 466944, 499712, 500000]);
        let original = prompt(vec![9; 500000], None);
        for (edit, expected) in [
            (50_000, 0),
            (250_000, 249_856),
            (450_000, 436_224),
            (490_000, 466_944),
        ] {
            let mut next = request(9, 500_000, 1);
            Arc::make_mut(&mut next.prompt.ids)[edit] = 8;
            assert_eq!(original.hit(&next, &saved), expected);
            next.prompt.cache_salt = Some("different".into());
            assert_eq!(original.hit(&next, &saved), 0);
        }
        Ok(())
    }

    #[test]
    fn tail_resumes_only_preserve_real_banks_up_to_one_million() {
        let mut saved = Checkpoints::default();
        let mut start = 0;
        for blocks in 0..512 {
            for suffix in [1, BLOCK - 1, 0] {
                let n = blocks * BLOCK + suffix;
                if n == 0 {
                    continue;
                }
                let prev = saved;
                crate::engine::plan_prefix(&mut saved, start, n, true);
                for (i, &pos) in saved.iter().enumerate() {
                    if pos == 0 {
                        continue;
                    }
                    assert!(pos <= n && (pos == n || pos.is_multiple_of(BLOCK)));
                    assert!(pos > start || prev.contains(&pos));
                    assert!(!saved[..i].contains(&pos));
                }
                assert!(saved.contains(&n) && saved.contains(&(blocks * BLOCK)));
                start = blocks * BLOCK;
            }
        }
    }

    #[test]
    fn short_prompts_keep_every_window_that_fits() {
        for blocks in 1..=9 {
            let len = blocks * BLOCK + 7;
            let mut saved = Checkpoints::default();
            crate::engine::plan_checkpoints(&mut saved, 0, len);
            let mut end = 0;
            while end < len {
                end = prefill_end(end, len);
                assert!(saved.contains(&end), "{len} missed window {end}");
            }
        }
    }

    #[test]
    fn a_resume_only_keeps_banks_that_were_saved_or_visited() {
        let mut saved = Checkpoints::default();
        let mut start = 0;
        // Extending an even aligned prompt visits different pairs from a
        // fresh run. Several extensions also force the bank limit.
        for n in [
            2 * BLOCK,
            6 * BLOCK + 17,
            9 * BLOCK,
            10 * BLOCK + 1,
            270_335,
            524_287,
        ] {
            let mut available: Vec<_> = saved.into_iter().filter(|&p| p <= start).collect();
            let mut pos = start;
            while pos < n {
                pos = prefill_end(pos, n);
                available.push(pos);
            }
            crate::engine::plan_checkpoints(&mut saved, start, n);
            for (i, &length) in saved.iter().enumerate() {
                if length != 0 {
                    assert!(
                        available.contains(&length),
                        "{length} missing at {start}..{n}"
                    );
                    assert!(!saved[..i].contains(&length));
                }
            }
            start = n / BLOCK * BLOCK;
            assert!(saved.contains(&start) && saved.contains(&n));
        }
    }

    #[test]
    fn cancelling_a_resumed_fork_preserves_only_the_completed_source() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(2), Mock::default());
        let len = 5 * BLOCK + 3;
        let live = queue.submit(request(7, len, 64)).unwrap();
        for _ in 0..4 {
            scheduler.step(&mut model, &rx);
        }
        let mut changed = request(7, len, 1);
        Arc::make_mut(&mut changed.prompt.ids)[3 * BLOCK] = 9;
        let fork = queue.submit(changed).unwrap();
        for _ in 0..=DECODE_STEPS {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.copies, [(0, 1, BLOCK * 3)]);
        assert!(fork.rx.try_recv().is_err());
        drop(fork);
        let again = queue.submit(request(7, len, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(again.rx.try_recv().unwrap().unwrap().cached_tokens, len);
        assert_eq!(model.copies, [(0, 1, BLOCK * 3), (0, 1, len)]);
        assert_eq!(live.rx.try_iter().count(), 1 + DECODE_STEPS);
    }

    #[test]
    fn partial_cancel_and_failed_resume_never_publish_stale_boundaries() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(2), Mock::default());
        let req = || request(7, 5 * BLOCK + 2, 1);
        let partial = queue.submit(req()).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(scheduler.choose(&request(7, BLOCK, 1)).unwrap().cached, 0);
        drop(partial);
        let ready = queue.submit(req()).unwrap();
        for _ in 0..4 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(ready.rx.try_recv().unwrap().unwrap().cached_tokens, 0);
        let mut edited = req();
        Arc::make_mut(&mut edited.prompt.ids)[3 * BLOCK] = 9;
        let failed = queue.submit(edited).unwrap();
        model.fail_prefill = true;
        scheduler.step(&mut model, &rx);
        assert!(failed.rx.try_recv().unwrap().is_err());
        assert_eq!(model.prefills.last().unwrap().1, 3 * BLOCK);
        assert_eq!(scheduler.choose(&req()).unwrap().cached, 0);
    }

    #[test]
    fn active_prompts_share_only_complete_verified_prefixes() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(3), Mock::default());
        let req = |len, limit| {
            let mut r = request(7, len, limit);
            r.prompt.cache_salt = Some("group".into());
            r
        };
        let len = BLOCK * 5 + 13;
        let live = queue.submit(req(len, 40)).unwrap();
        for _ in 0..4 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(live.rx.try_recv().unwrap().unwrap().cached_tokens, 0);
        assert_eq!(scheduler.choose(&request(7, len, 1)).unwrap().cached, 0);
        let mut score = req(len, 1);
        score.score = true;
        assert_eq!(scheduler.choose(&score).unwrap().cached, 0);
        let exact = queue.submit(req(len, 5)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(exact.rx.try_recv().unwrap().unwrap().cached_tokens, len);
        assert_eq!(model.prefills.last().unwrap().0, 1);
        let mut fork = req(3 * BLOCK + 1, 1);
        Arc::make_mut(&mut fork.prompt.ids)[3 * BLOCK] = 10;
        let shorter = queue.submit(fork).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(
            shorter.rx.try_recv().unwrap().unwrap().cached_tokens,
            3 * BLOCK
        );
        assert_eq!(model.prefills.last().unwrap().0, 2);
        // A shorter idle hit must not win over a longer active one.
        assert_eq!(scheduler.choose(&req(len, 1)).unwrap().cached, len);
        assert_eq!(model.copies, [(0, 1, len), (0, 2, BLOCK * 3)]);
        drop(live);
        drop(exact);
        let again = queue.submit(req(len, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(again.rx.try_recv().unwrap().unwrap().cached_tokens, len);
    }

    #[test]
    fn eviction_considers_recomputation_cost_then_age() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(3), Mock::default());
        let long = queue.submit(request(7, BLOCK * 9, 1)).unwrap();
        for _ in 0..5 {
            scheduler.step(&mut model, &rx);
        }
        assert!(long.rx.try_recv().unwrap().unwrap().finished);
        for id in [21, 22] {
            let short = queue.submit(request(id, 1, 1)).unwrap();
            scheduler.step(&mut model, &rx);
            assert!(short.rx.try_recv().unwrap().unwrap().finished);
        }
        let miss = queue.submit(request(90, 2, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert!(miss.rx.try_recv().unwrap().is_ok());
        assert_eq!(model.prefills.last().unwrap().0, 1);
        assert_eq!(scheduler.choose(&request(21, 1, 1)).unwrap().cached, 0);
        assert_eq!(
            scheduler.choose(&request(7, BLOCK * 9, 1)).unwrap().cached,
            BLOCK * 9
        );
    }

    #[test]
    fn resumes_once_reports_actual_hit_and_never_resumes_scores() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        for (len, score, cached, calls) in [
            (BLOCK + 2, false, 0, 2),
            (BLOCK * 3, false, BLOCK + 2, 2),
            (BLOCK * 3, false, BLOCK * 3, 1),
            (BLOCK * 3, true, 0, 2),
        ] {
            let mut req = request(9, len, 1);
            req.score = score;
            let output = queue.submit(req).unwrap();
            for _ in 0..calls {
                scheduler.step(&mut model, &rx);
            }
            let chunk = output.rx.try_recv().unwrap().unwrap();
            assert!(chunk.finished);
            assert_eq!(chunk.cached_tokens, cached);
            assert_eq!(chunk.scores.len(), if score { len } else { 0 });
        }
        assert_eq!(
            &model.prefills[..5],
            &[
                (0, 0, false, 0),
                (0, BLOCK, false, 0),
                (0, BLOCK + 2, true, 0),
                (0, BLOCK * 2, false, 0),
                (0, BLOCK * 3, true, 0)
            ]
        );
        assert_eq!(model.prefills[5], (1, 0, false, BLOCK * 3));
    }

    #[test]
    fn all_ready_slots_decode_together_and_refill_before_next_decode() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let outputs: Vec<_> = (0..SLOTS)
            .map(|i| {
                queue
                    .submit(request(10 + i as u32, 1, if i == 0 { 3 } else { 9 }))
                    .unwrap()
            })
            .collect();
        for _ in 0..=SLOTS {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.batches, vec![(0..SLOTS).collect::<Vec<_>>()]);
        let extra = queue.submit(request(50, 2, 5)).unwrap();
        scheduler.step(&mut model, &rx);
        assert!(scheduler.slots[0].active.is_none());
        scheduler.step(&mut model, &rx);
        assert_eq!(model.prefills.last().unwrap().0, 0);
        assert_eq!(model.batches.len(), 2);
        drop(queue);
        while scheduler.step(&mut model, &rx) {}
        assert_eq!(model.batches[1], model.batches[0]);
        assert_eq!(model.batches[2], model.batches[0]);
        for (i, output) in outputs.iter().enumerate() {
            let ids: Vec<_> = output.rx.try_iter().flat_map(|x| x.unwrap().ids).collect();
            assert_eq!(ids, vec![10 + i as u32; if i == 0 { 3 } else { 9 }]);
        }
        assert_eq!(
            extra
                .rx
                .try_iter()
                .map(|x| x.unwrap().ids.len())
                .sum::<usize>(),
            5
        );
    }

    #[test]
    fn admit_the_next_long_block_after_two_speculative_steps() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let _short = queue.submit(request(8, 3, 64)).unwrap();
        let _long = queue.submit(request(7, BLOCK * 3, 1)).unwrap();
        // First prompt, initial decode, first block of the second prompt.
        for _ in 0..3 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.prefills.len(), 2);
        for _ in 0..3 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.prefills.len(), 3);
        assert_eq!(model.batches.len(), 3);
    }

    #[test]
    fn short_arrival_overtakes_long_prefill_while_decodes_progress() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let long = queue.submit(request(7, BLOCK * 2, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        let short = queue.submit(request(8, 3, 64)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(short.rx.try_recv().unwrap().unwrap().ids, [8]);
        for _ in 0..DECODE_STEPS {
            scheduler.step(&mut model, &rx);
        }
        assert!(model.batches.len() >= 2 && model.batches.iter().all(|b| b == &[1]));
        assert!(long.rx.try_recv().is_err());
        scheduler.step(&mut model, &rx);
        assert_eq!(long.rx.try_recv().unwrap().unwrap().ids, [7]);
    }

    #[test]
    #[cfg(feature = "paged-context")]
    fn paged_release_precedes_idle_and_preserves_only_valid_prompts() -> Result<()> {
        let (q, rx) = queue();
        let mut scheduler = Scheduler::new(1);
        let mut model = Mock::default();
        let a = q.submit(request(12, BLOCK + 1, 16))?;
        scheduler.step(&mut model, &rx);
        assert!(model.released.is_empty());
        drop(a);
        let _b = q.submit(request(7, 37, 1))?;
        scheduler.step(&mut model, &rx);
        assert_eq!(model.released, [(0, false)]);
        let c = q.submit(request(7, 37, 8))?;
        scheduler.step(&mut model, &rx);
        assert_eq!(model.released, [(0, false), (0, true)]);
        assert_eq!(c.rx.try_recv()??.cached_tokens, 37);
        model.fail_decode = true;
        scheduler.step(&mut model, &rx);
        assert!(
            q.metrics
                .render()
                .contains("\nnosia_kv_cache_used_tokens 0\n")
        );
        drop(q);
        assert!(!scheduler.step(&mut model, &rx));
        assert_eq!(model.released, [(0, false), (0, true), (0, false)]);
        assert!(scheduler.slots[0].cache.is_none());
        Ok(())
    }

    #[test]
    #[cfg(feature = "paged-context")]
    fn paged_reclaim_retries_without_cache_then_isolates_failed_slots() -> Result<()> {
        for failures in [1, 2] {
            let (q, rx) = queue_for(2);
            let mut s = Scheduler::new(2);
            let mut model = Mock::default();
            let _a = q.submit(request(9, 53, 1))?;
            s.step(&mut model, &rx);
            model.failed_releases = failures;
            let b = q.submit(request(9, 53, 1))?;
            s.step(&mut model, &rx);
            assert_eq!(model.released, [(0, true), (0, false)]);
            assert_eq!(b.rx.try_recv()??.cached_tokens, 0);
            assert!(
                q.metrics
                    .render()
                    .contains("\nnosia_kv_cache_used_tokens 53\n")
            );
            // Slot 1 was never used and wins the LRU tie after the reset.
            // Only a healthy slot 0 may take the next cold prompt.
            assert!(s.slots[1].cache.is_some());
            assert_eq!(s.slots[0].retired, failures == 2);
            assert_eq!(
                s.choose(&request(10, 12, 1)).unwrap().slot,
                usize::from(failures == 2)
            );
            assert!(q.metrics.render().contains(&format!(
                "\nnosia_paged_cache_retired_sessions {}\n",
                usize::from(failures == 2)
            )));
        }
        Ok(())
    }

    #[test]
    #[cfg(feature = "paged-context")]
    fn paged_unavailable_engine_rejects_work_instead_of_waiting() -> Result<()> {
        let (q, rx) = queue_for(1);
        let mut s = Scheduler::new(1);
        let mut model = Mock::default();
        let _a = q.submit(request(9, 53, 1))?;
        s.step(&mut model, &rx);
        model.failed_releases = 2;
        let b = q.submit(request(9, 53, 1))?;
        s.step(&mut model, &rx);
        assert!(b.rx.try_recv()?.is_err());
        assert!(s.choose(&request(10, 12, 1)).is_none());
        assert!(
            q.metrics
                .render()
                .contains("\nnosia_kv_cache_used_tokens 0\n")
        );
        Ok(())
    }

    #[test]
    fn cancellations_drop_queued_and_partial_work_but_keep_completed_prompts() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        drop(queue.submit(request(8, 1, 1)).unwrap());
        let partial = queue.submit(request(7, BLOCK + 1, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        drop(partial);
        let ready = queue.submit(request(9, 2, 32)).unwrap();
        scheduler.step(&mut model, &rx);
        drop(ready);
        let after = queue.submit(request(9, 2, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(after.rx.try_recv().unwrap().unwrap().cached_tokens, 2);
        assert_eq!(
            scheduler.choose(&request(7, BLOCK + 1, 1)).unwrap().cached,
            0
        );
        assert_eq!(model.prefills.len(), 3);
        assert!(model.batches.is_empty());
    }

    #[test]
    fn engine_errors_release_slots_and_reach_each_affected_client() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let bad = queue.submit(request(7, 1, 1)).unwrap();
        model.fail_prefill = true;
        scheduler.step(&mut model, &rx);
        assert!(bad.rx.try_recv().unwrap().is_err());
        assert_eq!(scheduler.choose(&request(7, 1, 1)).unwrap().cached, 0);
        model.fail_prefill = false;
        let a = queue.submit(request(8, 2, 32)).unwrap();
        let b = queue.submit(request(9, 2, 32)).unwrap();
        model.fail_decode = true;
        for _ in 0..3 {
            scheduler.step(&mut model, &rx);
        }
        for output in [a, b] {
            assert!(output.rx.try_recv().unwrap().is_ok());
            assert!(output.rx.try_recv().unwrap().is_err());
        }
        assert_eq!(scheduler.choose(&request(8, 2, 1)).unwrap().cached, 0);
        assert_eq!(scheduler.choose(&request(9, 2, 1)).unwrap().cached, 0);
        assert!(scheduler.slots.iter().all(|slot| slot.active.is_none()));
    }

    #[test]
    fn one_block_prompts_can_form_a_batch_before_singleton_decode_finishes() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let _a = queue.submit(request(17, BLOCK, 5)).unwrap();
        let _b = queue.submit(request(18, BLOCK - 1, 5)).unwrap();
        for _ in 0..3 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.batches, [vec![0, 1]]);
    }

    #[test]
    fn favors_short_remaining_work_without_starving_a_long_prompt() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let _long = queue.submit(request(7, BLOCK * 3, 1)).unwrap();
        let _medium = queue.submit(request(8, BLOCK, 1)).unwrap();
        let first = queue.submit(request(9, 2, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(first.rx.try_recv().unwrap().unwrap().ids, [9]);
        let mut arrivals = Vec::new();
        for _ in 0..SLOTS {
            arrivals.push(queue.submit(request(10, 1, 1)).unwrap());
            scheduler.step(&mut model, &rx);
        }
        assert!(
            scheduler
                .slots
                .iter()
                .any(|slot| { slot.active.as_ref().is_some_and(|a| a.start == BLOCK) })
        );
    }

    #[test]
    fn full_input_or_output_channels_do_not_stall_the_scheduler() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let slow = queue.submit(request(7, 1, 1024)).unwrap();
        let other: Vec<_> = (1..SLOTS)
            .map(|_| queue.submit(request(8, 1, 1)).unwrap())
            .collect();
        assert!(queue.submit(request(9, 1, 1)).is_err());
        for _ in 0..SLOTS + OUTPUT_CAPACITY {
            scheduler.step(&mut model, &rx);
        }
        assert!(scheduler.slots.iter().all(|slot| slot.active.is_none()));
        assert_eq!(slow.rx.try_iter().count(), OUTPUT_CAPACITY);
        for output in other {
            assert!(output.rx.try_recv().unwrap().unwrap().finished);
        }
    }

    #[test]
    fn eos_is_counted_and_ends_the_chunk_only_after_the_minimum() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let mut req = request(EOS, 1, 6);
        req.decoding.min_tokens = 3;
        let output = queue.submit(req).unwrap();
        scheduler.step(&mut model, &rx);
        scheduler.step(&mut model, &rx);
        assert!(!output.rx.try_recv().unwrap().unwrap().finished);
        let last = output.rx.try_recv().unwrap().unwrap();
        assert_eq!(last.ids, [EOS, EOS]);
        assert!(last.finished);
    }
}
