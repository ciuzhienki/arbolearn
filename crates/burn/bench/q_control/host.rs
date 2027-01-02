//! Worker hooks for `gperftools`. Profile the measured calls. Exclude setup, warmup, scoring, and serialization.
use super::Result;
use libloading::os::unix::Library;
use std::ffi::{CString, c_char, c_int};

type Dump = unsafe extern "C" fn(*const c_char);
type Stop = unsafe extern "C" fn();

pub(super) struct Sampler {
    // The shared library is preloaded for the lifetime of this process.
    stop: Stop,
    heap: Option<(usize, Dump)>,
}

impl Sampler {
    pub(super) fn start() -> Result<Self> {
        let path = CString::new(std::env::var("MCTS_BENCH_PROFILE")?)?;
        let block = std::env::var("MCTS_BENCH_HEAP_BLOCK")?.parse::<usize>()?;
        let lib = Library::this();
        // SAFETY: Only address the fixed `gperftools` C API preloaded by `control_profile.py`. Resolve every symbol before starting. The profiler takes a copy of the NUL-terminated prefix during start.
        unsafe {
            if block == 0 {
                let start =
                    lib.get::<unsafe extern "C" fn(*const c_char) -> c_int>(b"ProfilerStart")?;
                let stop = *lib.get::<Stop>(b"ProfilerStop")?;
                if start(path.as_ptr()) == 0 {
                    return Err("could not start gperftools CPU profiler".into());
                }
                Ok(Self { stop, heap: None })
            } else {
                let start = lib.get::<Dump>(b"HeapProfilerStart")?;
                let stop = *lib.get::<Stop>(b"HeapProfilerStop")?;
                let dump = *lib.get::<Dump>(b"HeapProfilerDump")?;
                start(path.as_ptr());
                let sampler = Self {
                    stop,
                    heap: Some((block, dump)),
                };
                sampler.sample(0);
                Ok(sampler)
            }
        }
    }

    pub(super) fn sample(&self, completed: usize) {
        if let Some((block, dump)) = self.heap
            && completed.is_multiple_of(block)
        {
            // SAFETY: The heap profiler is active for the sampler's lifetime.
            unsafe { dump(c"completed calls".as_ptr()) };
        }
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // SAFETY: Each successful start owns exactly one matching stop.
        unsafe { (self.stop)() };
    }
}
