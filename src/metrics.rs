//! Bounded process-local inference statistics. Nothing here holds a prompt or a client ID.
use crate::{CONTEXT, engine::SLOTS};
use std::{
    fmt::Write,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

// Each engine process serves one model. Only aggregate durations are exported.
pub(crate) struct DurationSummary(Mutex<(u64, u64)>);
pub(crate) static PREFIX_COPY: DurationSummary = DurationSummary(Mutex::new((0, 0)));
pub(crate) static CUDA_UPLOAD: DurationSummary = DurationSummary(Mutex::new((0, 0)));

impl DurationSummary {
    pub fn observe(&self, nanos: u64) {
        let mut value = self.0.lock().unwrap();
        value.0 += nanos;
        value.1 += 1;
    }

    fn write(&self, out: &mut String, name: &str) {
        let (ns, n) = *self.0.lock().unwrap();
        writeln!(
            out,
            "# TYPE nosia_{name}_seconds summary\nnosia_{name}_seconds_sum {}\nnosia_{name}_seconds_count {n}",
            ns as f64 / 1e9
        ).unwrap();
    }
}

const BOUNDS: [f64; 22] = [
    0., 0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1., 2., 5., 10., 20., 30., 60.,
    120., 240., 360., 600.,
];

#[derive(Clone, Default)]
struct Histogram {
    bins: [u64; BOUNDS.len() + 1],
    sum: Duration,
}

impl Histogram {
    fn observe(&mut self, elapsed: Duration) {
        let value = elapsed.as_secs_f64();
        self.bins[BOUNDS.partition_point(|&b| b < value)] += 1;
        self.sum += elapsed;
    }

    fn write(&self, out: &mut String, name: &str) {
        writeln!(out, "# TYPE vllm:{name} histogram").unwrap();
        let mut count = 0;
        for (i, n) in self.bins.iter().enumerate() {
            count += n;
            let upper = BOUNDS
                .get(i)
                .map_or_else(|| "+Inf".to_owned(), f64::to_string);
            writeln!(out, "vllm:{name}_bucket{{le=\"{upper}\"}} {count}").unwrap();
        }
        writeln!(
            out,
            "vllm:{name}_sum {}\nvllm:{name}_count {count}",
            self.sum.as_secs_f64()
        )
        .unwrap();
    }
}

#[derive(Clone, Default)]
struct Snapshot {
    sessions: usize,
    #[cfg(feature = "paged-context")]
    retired: usize,
    waiting: usize,
    running: usize,
    kv: [usize; SLOTS],
    outcomes: [u64; 4],
    quota_rejections: u64,
    computed: u64,
    prompt: u64,
    cached: u64,
    generated: u64,
    drafted: u64,
    grouped_prefills: u64,
    wide_steps: u64,
    sparse_drafted: u64,
    accepted: u64,
    prefill_time: Duration,
    prefills: u64,
    decode_time: Duration,
    per_token_time: Duration,
    decodes: u64,
    ttft: Histogram,
    latency: Histogram,
    inter_token: Histogram,
}

#[derive(Clone)]
pub struct Metrics {
    counters: Arc<Mutex<Snapshot>>,
    pub drain: crate::drain::Drain,
}

impl Metrics {
    #[cfg(feature = "paged-context")]
    pub fn has_sessions(&self) -> bool {
        let s = self.counters.lock().unwrap();
        s.retired < s.sessions
    }

    #[cfg(feature = "paged-context")]
    pub fn invalidate_slot(&self, slot: usize, retired: bool) {
        let mut s = self.counters.lock().unwrap();
        s.kv[slot] = 0;
        s.retired += usize::from(retired);
    }

    pub fn new(sessions: usize) -> Self {
        Self {
            counters: Arc::new(Mutex::new(Snapshot {
                sessions,
                ..Snapshot::default()
            })),
            drain: crate::drain::Drain::default(),
        }
    }

    pub fn quota_rejected(&self) {
        let mut s = self.counters.lock().unwrap();
        s.quota_rejections += 1;
        s.outcomes[Outcome::Rejected as usize] += 1;
    }

    pub fn enqueue(&self) -> Ticket {
        self.counters.lock().unwrap().waiting += 1;
        Ticket {
            metrics: self.clone(),
            submitted: Instant::now(),
            slot: None,
            prefill: Duration::ZERO,
            first: None,
            previous: None,
            decoded: 0,
            retained: 0,
            outcome: Outcome::Cancelled,
        }
    }

    pub fn render(&self) -> String {
        self.render_with(crate::tuning())
    }

    fn render_with(&self, settings: crate::Tuning) -> String {
        // Release the lock before formatting or writing to a client.
        let s = self.counters.lock().unwrap().clone();
        let mut out = String::with_capacity(8192);
        let capacity = s.sessions * CONTEXT;
        let used = s.kv.iter().sum::<usize>();
        macro_rules! metric {
            ($kind:ident, $name:literal, $value:expr) => {
                writeln!(
                    out,
                    concat!("# TYPE ", $name, " ", stringify!($kind), "\n", $name, " {}"),
                    $value
                )
                .unwrap()
            };
        }
        metric!(gauge, "nosia_sessions", s.sessions);
        #[cfg(feature = "paged-context")]
        metric!(gauge, "nosia_paged_cache_retired_sessions", s.retired);
        metric!(gauge, "nosia_draining", u8::from(self.drain.active()));
        metric!(counter, "nosia_quota_rejections_total", s.quota_rejections);
        metric!(
            gauge,
            "nosia_fused_prefill_enabled",
            u8::from(settings.fused_prefill)
        );
        metric!(gauge, "nosia_grammar_cache_mib", settings.grammar_cache_mib);
        metric!(
            gauge,
            "nosia_prefix_snapshots_per_session",
            settings.banks()
        );
        metric!(
            gauge,
            "nosia_prefix_tail_enabled",
            u8::from(settings.prefix == crate::PrefixPolicy::Tail)
        );
        metric!(
            gauge,
            "nosia_prefix_snapshot_bytes_per_session",
            settings.banks() * crate::engine::snapshot_bytes()
        );
        metric!(
            gauge,
            "nosia_constrained_mtp_enabled",
            u8::from(settings.pairs)
        );
        metric!(
            gauge,
            "nosia_split_mtp_enabled",
            u8::from(settings.split_mtp)
        );
        metric!(
            gauge,
            "nosia_group_prefill_enabled",
            u8::from(settings.group_prefill)
        );
        metric!(gauge, "nosia_wide_mtp_enabled", u8::from(settings.wide_mtp));
        metric!(
            counter,
            "nosia_group_prefill_batches_total",
            s.grouped_prefills
        );
        metric!(counter, "nosia_wide_mtp_steps_total", s.wide_steps);
        metric!(
            gauge,
            "nosia_sparse_draft_enabled",
            u8::from(settings.sparse_draft)
        );
        metric!(
            gauge,
            "nosia_parallel_masks_enabled",
            u8::from(settings.parallel)
        );
        metric!(
            gauge,
            "nosia_partial_top_k_enabled",
            u8::from(settings.partial)
        );
        metric!(
            gauge,
            "nosia_fast_top_k_enabled",
            u8::from(settings.fast_top_k)
        );
        metric!(
            gauge,
            "nosia_fast_min_p_enabled",
            u8::from(settings.fast_min_p)
        );
        metric!(gauge, "nosia_default_min_p", settings.default_min_p);
        metric!(
            gauge,
            "nosia_default_temperature",
            settings.default_temperature
        );
        metric!(
            gauge,
            "nosia_default_max_tokens",
            settings.default_max_tokens
        );
        metric!(
            gauge,
            "nosia_precise_prefill_enabled",
            u8::from(settings.precise_prefill)
        );
        // Bits: head shortlist, FFN, mixer Q/K/V, then the mixer gate and output with the
        // attention query and output. The routed experts have no bit.
        metric!(
            gauge,
            "nosia_decode_int4_groups",
            settings.q8_decode.variant()
        );
        metric!(
            gauge,
            "nosia_native_expert_enabled",
            u8::from(settings.native_expert)
        );
        metric!(
            gauge,
            "nosia_gb10_kernels_enabled",
            u8::from(settings.gb10_kernels)
        );
        metric!(
            gauge,
            "nosia_shared_int4_enabled",
            u8::from(settings.shared_int4)
        );
        metric!(
            gauge,
            "nosia_gb10_pipeline_enabled",
            u8::from(settings.gb10_pipeline)
        );
        metric!(
            gauge,
            "nosia_gb10_fusion_enabled",
            u8::from(settings.gb10_fusion)
        );
        metric!(
            gauge,
            "nosia_gb10_projections_enabled",
            u8::from(settings.gb10_projections)
        );
        metric!(
            gauge,
            "nosia_gb10_first_pair_enabled",
            u8::from(settings.gb10_first_pair)
        );
        metric!(
            gauge,
            "nosia_gb10_decode_attention_enabled",
            u8::from(settings.gb10_decode_attention)
        );
        metric!(
            gauge,
            "nosia_gb10_sparse_w2_enabled",
            u8::from(settings.gb10_sparse_w2)
        );
        PREFIX_COPY.write(&mut out, "prefix_copy");
        CUDA_UPLOAD.write(&mut out, "cuda_upload");
        crate::grammar::write_metrics(&mut out);
        metric!(gauge, "nosia_context_tokens", CONTEXT);
        #[cfg(feature = "paged-context")]
        metric!(
            gauge,
            "nosia_paged_cache_mapped_bytes",
            crate::engine::paged_bytes()
        );
        metric!(gauge, "nosia_kv_cache_used_tokens", used);
        metric!(gauge, "vllm:num_requests_waiting", s.waiting);
        metric!(gauge, "vllm:num_requests_running", s.running);
        metric!(
            gauge,
            "vllm:kv_cache_usage_perc",
            used as f64 / capacity as f64
        );
        writeln!(out, "# TYPE vllm:cache_config_info gauge").unwrap();
        write!(
            out,
            "vllm:cache_config_info{{kv_cache_size_tokens=\"{capacity}\""
        )
        .unwrap();
        // Only the long profile reserves all K/V and DSA banks up front.
        if cfg!(feature = "long-context") {
            write!(out, ",kv_cache_memory_bytes=\"{}\"", capacity * 9 * 640 * 2).unwrap();
        }
        writeln!(out, "}} 1").unwrap();
        writeln!(out, "# TYPE nosia_requests_total counter").unwrap();
        for (label, n) in ["completed", "cancelled", "error", "rejected"]
            .iter()
            .zip(s.outcomes)
        {
            writeln!(out, "nosia_requests_total{{outcome=\"{label}\"}} {n}").unwrap();
        }
        metric!(counter, "nosia_prefill_computed_tokens_total", s.computed);
        metric!(counter, "vllm:prompt_tokens_total", s.prompt);
        metric!(counter, "vllm:prompt_tokens_cached_total", s.cached);
        metric!(counter, "vllm:prefix_cache_queries_total", s.prompt);
        metric!(counter, "vllm:prefix_cache_hits_total", s.cached);
        metric!(counter, "vllm:generation_tokens_total", s.generated);
        metric!(
            counter,
            "vllm:spec_decode_num_draft_tokens_total",
            s.drafted
        );
        metric!(counter, "nosia_sparse_draft_tokens_total", s.sparse_drafted);
        metric!(
            counter,
            "vllm:spec_decode_num_accepted_tokens_total",
            s.accepted
        );
        for (name, sum, count) in [
            (
                "request_prefill_time_seconds",
                s.prefill_time.as_secs_f64(),
                s.prefills,
            ),
            (
                "request_prefill_kv_computed_tokens",
                (s.prompt - s.cached) as f64,
                s.prefills,
            ),
            (
                "request_decode_time_seconds",
                s.decode_time.as_secs_f64(),
                s.decodes,
            ),
            (
                "request_time_per_output_token_seconds",
                s.per_token_time.as_secs_f64(),
                s.decodes,
            ),
        ] {
            writeln!(
                out,
                "# TYPE vllm:{name} summary\nvllm:{name}_sum {sum}\nvllm:{name}_count {count}"
            )
            .unwrap();
        }
        s.ttft.write(&mut out, "time_to_first_token_seconds");
        s.latency.write(&mut out, "e2e_request_latency_seconds");
        s.inter_token.write(&mut out, "inter_token_latency_seconds");
        out
    }
}

#[derive(Clone, Copy)]
pub enum Outcome {
    Completed,
    Cancelled,
    Error,
    Rejected,
}

/// Follows a job through both queues and the slot, including every early drop.
pub struct Ticket {
    metrics: Metrics,
    submitted: Instant,
    slot: Option<usize>,
    prefill: Duration,
    first: Option<Instant>,
    previous: Option<Instant>,
    decoded: u32,
    retained: usize,
    pub outcome: Outcome,
}

impl Ticket {
    #[cfg(feature = "paged-context")]
    pub fn metrics(&self) -> Metrics {
        self.metrics.clone()
    }

    pub fn expired(&self) -> bool {
        self.metrics.drain.expired()
    }

    // One ticket records totals for its whole decode batch.
    pub fn speculation(&self, proposed: usize, accepted: usize, sparse: usize) {
        let mut s = self.metrics.counters.lock().unwrap();
        s.drafted += proposed as u64;
        s.sparse_drafted += sparse as u64;
        s.accepted += accepted as u64;
    }

    pub fn grouped_prefill(&self) {
        self.metrics.counters.lock().unwrap().grouped_prefills += 1;
    }

    pub fn wide_step(&self) {
        self.metrics.counters.lock().unwrap().wide_steps += 1;
    }

    pub fn admit(&mut self, slot: usize, cached: usize) {
        self.slot = Some(slot);
        let mut s = self.metrics.counters.lock().unwrap();
        s.waiting -= 1;
        s.running += 1;
        s.kv[slot] = cached;
    }

    pub fn block(&mut self, computed: usize, elapsed: Duration) {
        self.prefill += elapsed;
        let mut s = self.metrics.counters.lock().unwrap();
        s.computed += computed as u64;
        s.kv[self.slot.unwrap()] += computed;
    }

    pub fn emit(&mut self, count: usize, prompt: usize, cached: usize) {
        let now = Instant::now();
        let mut s = self.metrics.counters.lock().unwrap();
        if let Some(last) = self.previous.replace(now) {
            // A speculative batch verifies multiple tokens at once. Distribute
            // the step time over those tokens instead of inserting zero gaps.
            let interval = (now - last) / count as u32;
            for _ in 0..count {
                s.inter_token.observe(interval);
            }
            s.kv[self.slot.unwrap()] += count;
            self.decoded += count as u32;
        } else {
            self.first = Some(now);
            self.retained = prompt;
            s.prompt += prompt as u64;
            s.cached += cached as u64;
            s.prefills += 1;
            s.prefill_time += self.prefill;
            s.ttft.observe(now - self.submitted);
        }
        s.generated += count as u64;
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut s = self.metrics.counters.lock().unwrap();
        if let Some(slot) = self.slot {
            s.running -= 1;
            s.kv[slot] = if matches!(self.outcome, Outcome::Error) {
                0
            } else {
                self.retained
            };
        } else {
            s.waiting -= 1;
        }
        if matches!(self.outcome, Outcome::Completed) {
            s.latency.observe(self.submitted.elapsed());
            if self.decoded > 0 {
                let elapsed = self.previous.unwrap() - self.first.unwrap();
                s.decodes += 1;
                s.decode_time += elapsed;
                s.per_token_time += elapsed / self.decoded;
            }
        }
        s.outcomes[self.outcome as usize] += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_state_is_scrapable_without_client_labels() {
        let m = Metrics::new(4);
        assert!(m.render().contains("\nnosia_draining 0\n"));
        m.drain.begin();
        assert!(m.render().contains("\nnosia_draining 1\n"));
    }

    #[test]
    fn reports_the_precision_switches() {
        use crate::{Q8Decode, Tuning};
        let metrics = Metrics::new(1);
        for (q8_decode, groups) in [(Q8Decode::Off, 15), (Q8Decode::Main, 5), (Q8Decode::All, 1)] {
            for precise_prefill in [false, true] {
                let text = metrics.render_with(Tuning {
                    q8_decode,
                    precise_prefill,
                    ..Default::default()
                });
                for line in [
                    format!("\nnosia_decode_int4_groups {groups}\n"),
                    format!(
                        "\nnosia_precise_prefill_enabled {}\n",
                        u8::from(precise_prefill)
                    ),
                ] {
                    assert_eq!(text.matches(&line).count(), 1, "{line}");
                }
            }
        }
    }

    #[test]
    fn reports_separate_agent_timings() {
        assert!(
            Metrics::new(1)
                .render()
                .contains("\nnosia_grammar_cache_mib ")
        );
        let metrics = Metrics::new(4);
        let text = metrics.render();
        for stage in [
            "grammar_compile",
            "grammar_mask",
            "cuda_upload",
            "prefix_copy",
        ] {
            for suffix in ["sum", "count"] {
                assert!(
                    text.contains(&format!("nosia_{stage}_seconds_{suffix} ")),
                    "{stage}"
                );
            }
        }
        assert!(text.contains("nosia_prefix_snapshots_per_session 6\n"));
        assert!(text.contains("nosia_prefix_tail_enabled 0\n"));
        assert_eq!(text.matches("\nnosia_split_mtp_enabled 0\n").count(), 1);
        assert_eq!(text.matches("\nnosia_gb10_kernels_enabled 0\n").count(), 1);
        assert_eq!(text.matches("\nnosia_shared_int4_enabled 0\n").count(), 1);
        assert_eq!(text.matches("\nnosia_gb10_pipeline_enabled 0\n").count(), 1);
        assert_eq!(text.matches("\nnosia_gb10_fusion_enabled 0\n").count(), 1);
        assert_eq!(
            text.matches("\nnosia_gb10_first_pair_enabled 0\n").count(),
            1
        );
        assert_eq!(
            text.matches("\nnosia_gb10_decode_attention_enabled 0\n")
                .count(),
            1
        );
        assert_eq!(text.matches("\nnosia_fast_min_p_enabled 0\n").count(), 1);
        for name in ["min_p", "temperature", "max_tokens"] {
            let line = format!("\nnosia_default_{name} 0\n");
            assert_eq!(text.matches(&line).count(), 1, "{line}");
        }
        for line in [
            "\nnosia_precise_prefill_enabled 0\n",
            "\nnosia_decode_int4_groups 15\n",
        ] {
            assert_eq!(text.matches(line).count(), 1, "{line}");
        }
        assert_eq!(
            text.matches("\nnosia_gb10_sparse_w2_enabled 0\n").count(),
            1
        );
        assert_eq!(
            text.matches("\nnosia_gb10_projections_enabled 0\n").count(),
            1
        );
        assert!(text.contains("nosia_prefix_snapshot_bytes_per_session "));
        assert_eq!(
            text.contains("nosia_paged_cache_mapped_bytes "),
            cfg!(feature = "paged-context")
        );
    }

    #[test]
    fn metrics_amortize_speculative_batch_intervals() {
        let m = Metrics::new(1);
        let mut ticket = m.enqueue();
        ticket.admit(0, 0);
        ticket.emit(1, 1, 0);
        ticket.previous = Some(Instant::now() - Duration::from_millis(36));
        ticket.emit(4, 1, 0);
        let text = m.render();
        assert!(text.contains("inter_token_latency_seconds_bucket{le=\"0\"} 0\n"));
        assert!(text.contains("inter_token_latency_seconds_count 4\n"));
    }
}
