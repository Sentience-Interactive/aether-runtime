//! Lightweight always-available CPU span profiler.
//!
//! `profile_scope!` and `profile_function!` record `std::time::Instant` spans into
//! a bounded 64-frame ring buffer (`MAX_SPANS_PER_FRAME = 2048`), keeping memory
//! bounded even under high-frame-count bursts.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::Instant;

pub const MAX_BUFFERED_FRAMES: usize = 64;
pub const MAX_SPANS_PER_FRAME: usize = 2048;

static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SPAN_SEQ: AtomicU64 = AtomicU64::new(1);
static PROFILER_INIT: Once = Once::new();
static PROFILER_STATE: OnceLock<Mutex<ProfilerState>> = OnceLock::new();

#[derive(Clone, Debug)]
pub struct SpanRecord {
    pub seq_id: u64,
    pub parent_seq_id: Option<u64>,
    pub name: String,
    pub category: &'static str,
    pub start_ns: u64,
    pub duration_ns: u64,
    pub depth: u16,
    pub thread_id: u64,
    pub thread_name: Arc<str>,
}

#[derive(Clone, Debug)]
pub struct FrameProfileRecord {
    pub frame_index: u64,
    pub cpu_ms: f64,
    pub gpu_ms: f64,
    pub spans: Vec<SpanRecord>,
    pub from_puffin: bool,
}

struct ActiveSpan {
    seq_id: u64,
    parent_seq_id: Option<u64>,
    name: &'static str,
    category: &'static str,
    start: Instant,
    depth: u16,
}

struct ThreadLocalProfiler {
    thread_id: u64,
    thread_name: Arc<str>,
    stack: Vec<ActiveSpan>,
}

thread_local! {
    static HOST_FRAME_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static TLS_PROF: RefCell<ThreadLocalProfiler> = RefCell::new(ThreadLocalProfiler {
        thread_id: NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed),
        thread_name: Arc::from(
            std::thread::current()
                .name()
                .filter(|n| !n.is_empty())
                .unwrap_or("main"),
        ),
        stack: Vec::with_capacity(16),
    });
}

struct ProfilerState {
    epoch: Instant,
    frame_counter: u64,
    open_frame_start: Instant,
    open_frame_spans: Vec<SpanRecord>,
    frames: VecDeque<FrameProfileRecord>,
}

impl ProfilerState {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            epoch: now,
            // Start at 1 so an initial pre-render snapshot reports frame_index >= 1 and
            // subsequent rendered frames monotonically advance above it.
            frame_counter: 1,
            open_frame_start: now,
            open_frame_spans: Vec::with_capacity(128),
            frames: VecDeque::with_capacity(MAX_BUFFERED_FRAMES),
        }
    }
}

fn state() -> &'static Mutex<ProfilerState> {
    PROFILER_STATE.get_or_init(|| Mutex::new(ProfilerState::new()))
}

#[inline]
pub fn is_tracy_enabled() -> bool {
    false
}

#[inline]
pub fn is_puffin_enabled() -> bool {
    false
}

#[inline]
pub fn sanitize_nonneg_f64(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

/// Initialize profiler state (idempotent).
pub fn init() {
    PROFILER_INIT.call_once(|| {
        let _ = state();
    });
}

/// Emit backend frame mark (no-op in pure `aether-scene`).
pub fn emit_backend_frame_mark() {}

/// Begin an explicit host-level frame capture. Nested calls on the same thread are reference-counted.
pub fn begin_host_frame() {
    init();
    let prev = HOST_FRAME_DEPTH.with(|d| {
        let cur = d.get();
        d.set(cur.saturating_add(1));
        cur
    });
    if prev == 0 {
        if let Ok(mut st) = state().lock() {
            st.open_frame_start = Instant::now();
            st.open_frame_spans.clear();
        }
    }
}

/// End an explicit host-level frame capture and commit its spans to the ring buffer.
pub fn end_host_frame(cpu_ms: Option<f64>, gpu_ms: Option<f64>) -> u64 {
    init();
    let remaining = HOST_FRAME_DEPTH.with(|d| {
        let cur = d.get().saturating_sub(1);
        d.set(cur);
        cur
    });
    let idx = {
        let Ok(mut st) = state().lock() else {
            return 1;
        };
        if remaining == 0 {
            commit_open_frame_locked(&mut st, cpu_ms, gpu_ms)
        } else {
            st.frame_counter
        }
    };
    if remaining == 0 {
        emit_backend_frame_mark();
    }
    idx
}

/// Called by `Renderer::frame_stats()` so standalone render loops also advance `frame_index`
/// and commit spans when no outer `begin_host_frame()` is active on the calling thread.
pub fn auto_commit_render_frame(gpu_ms: Option<f64>) -> Option<u64> {
    init();
    if HOST_FRAME_DEPTH.with(|d| d.get() > 0) {
        return None;
    }
    let committed = {
        let Ok(mut st) = state().lock() else {
            return None;
        };
        commit_open_frame_locked(&mut st, None, gpu_ms)
    };
    emit_backend_frame_mark();
    Some(committed)
}

fn commit_open_frame_locked(
    st: &mut ProfilerState,
    cpu_ms_override: Option<f64>,
    gpu_ms_override: Option<f64>,
) -> u64 {
    let now = Instant::now();
    let measured_cpu_ms = now
        .saturating_duration_since(st.open_frame_start)
        .as_secs_f64()
        * 1000.0;
    let cpu_ms = sanitize_nonneg_f64(cpu_ms_override.unwrap_or(measured_cpu_ms));
    let gpu_ms = sanitize_nonneg_f64(gpu_ms_override.unwrap_or(0.0));
    st.open_frame_start = now;
    st.frame_counter = st.frame_counter.saturating_add(1);
    let frame_index = st.frame_counter;
    let spans = std::mem::take(&mut st.open_frame_spans);

    if st.frames.len() >= MAX_BUFFERED_FRAMES {
        st.frames.pop_front();
    }
    st.frames.push_back(FrameProfileRecord {
        frame_index,
        cpu_ms,
        gpu_ms,
        spans,
        from_puffin: false,
    });
    frame_index
}

/// Directly record an externally timed span into the current open frame.
pub fn record_scope(name: &'static str, category: &'static str, start_ns: u64, duration_ns: u64) {
    let Ok(mut st) = state().lock() else {
        return;
    };
    if st.open_frame_spans.len() >= MAX_SPANS_PER_FRAME {
        return;
    }
    let (thread_id, thread_name) = TLS_PROF.with(|tls| {
        let t = tls.borrow();
        (t.thread_id, t.thread_name.clone())
    });
    let seq_id = NEXT_SPAN_SEQ.fetch_add(1, Ordering::Relaxed);
    st.open_frame_spans.push(SpanRecord {
        seq_id,
        parent_seq_id: None,
        name: name.to_string(),
        category,
        start_ns,
        duration_ns,
        depth: 0,
        thread_id,
        thread_name,
    });
}

/// RAII scope guard pushed on entry and committed on drop.
pub struct ScopeGuard {
    active: bool,
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let end = Instant::now();
        let popped = TLS_PROF.with(|tls| {
            let mut t = tls.borrow_mut();
            let span = t.stack.pop()?;
            Some((t.thread_id, t.thread_name.clone(), span))
        });
        let Some((thread_id, thread_name, span)) = popped else {
            return;
        };
        let duration_ns = end.saturating_duration_since(span.start).as_nanos() as u64;
        if let Ok(mut st) = state().lock() {
            if st.open_frame_spans.len() < MAX_SPANS_PER_FRAME {
                let start_ns = span
                    .start
                    .saturating_duration_since(st.epoch)
                    .as_nanos() as u64;
                st.open_frame_spans.push(SpanRecord {
                    seq_id: span.seq_id,
                    parent_seq_id: span.parent_seq_id,
                    name: span.name.to_string(),
                    category: span.category,
                    start_ns,
                    duration_ns,
                    depth: span.depth,
                    thread_id,
                    thread_name,
                });
            }
        }
    }
}

/// Enter a named CPU profiling scope; automatically closes on drop.
#[inline]
pub fn enter_scope(name: &'static str, category: &'static str) -> ScopeGuard {
    init();
    let seq_id = NEXT_SPAN_SEQ.fetch_add(1, Ordering::Relaxed);
    TLS_PROF.with(|tls| {
        let mut t = tls.borrow_mut();
        let parent_seq_id = t.stack.last().map(|p| p.seq_id);
        let depth = t.stack.len().min(u16::MAX as usize) as u16;
        t.stack.push(ActiveSpan {
            seq_id,
            parent_seq_id,
            name,
            category,
            start: Instant::now(),
            depth,
        });
    });
    ScopeGuard { active: true }
}

/// Current monotonic frame index (at least 1).
pub fn current_frame_index() -> u64 {
    state()
        .lock()
        .map(|st| st.frame_counter)
        .unwrap_or(1)
}

/// Snapshot a frame from the ring buffer. If `requested_frame` is `Some(idx)` and present in the
/// ring buffer, returns that frame; otherwise returns the most recent completed frame (or a valid
/// idle frame if none has completed yet).
pub fn snapshot_frame(requested_frame: Option<u64>) -> FrameProfileRecord {
    init();
    let Ok(st) = state().lock() else {
        return FrameProfileRecord {
            frame_index: 1,
            cpu_ms: 0.0,
            gpu_ms: 0.0,
            spans: Vec::new(),
            from_puffin: false,
        };
    };

    let selected = if let Some(req) = requested_frame {
        st.frames
            .iter()
            .rev()
            .find(|f| f.frame_index == req)
            .cloned()
            .or_else(|| st.frames.back().cloned())
    } else {
        st.frames.back().cloned()
    };

    if let Some(rec) = selected {
        return rec;
    }

    FrameProfileRecord {
        frame_index: st.frame_counter,
        cpu_ms: 0.0,
        gpu_ms: 0.0,
        spans: Vec::new(),
        from_puffin: false,
    }
}

/// Record a named profiling scope in Aether's CPU span ring buffer.
#[macro_export]
macro_rules! profile_scope {
    ($name:expr) => {
        $crate::profile_scope!($name, "engine")
    };
    ($name:expr, $category:expr) => {
        let _aether_prof_guard = $crate::profiler::enter_scope($name, $category);
    };
}

/// Record a function-level profiling scope using `module_path!()` / function literal.
#[macro_export]
macro_rules! profile_function {
    () => {
        $crate::profile_scope!(concat!(module_path!(), "::fn"), "function");
    };
    ($category:expr) => {
        $crate::profile_scope!(concat!(module_path!(), "::fn"), $category);
    };
}

/// Emit a frame boundary mark.
#[macro_export]
macro_rules! profile_frame_mark {
    () => {
        $crate::profiler::emit_backend_frame_mark();
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_guard_captures_nested_spans_and_advances_frame_index() {
        begin_host_frame();
        let before = current_frame_index();
        {
            crate::profile_scope!("outer_test_scope", "test");
            {
                crate::profile_scope!("inner_test_scope", "test");
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
        let after = end_host_frame(Some(1.25), Some(0.5));
        assert!(after > before);
        let snap = snapshot_frame(Some(after));
        assert_eq!(snap.frame_index, after);
        assert!(snap.spans.iter().any(|s| s.name == "outer_test_scope"));
        assert!(snap.spans.iter().any(|s| s.name == "inner_test_scope"));
    }
}
