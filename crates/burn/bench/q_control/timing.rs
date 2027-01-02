//! Time only the requested operation after its explicit setup barrier.
use super::Result;
#[cfg(target_os = "linux")]
use super::host;
use std::time::Instant;

// Retain the most recent result until its successor is ready. Dropping the
// previous result, exporting a model and scoring are outside the timer.
pub(super) fn measure<T>(
    times: &mut Vec<u64>,
    count: usize,
    profile: bool,
    mut run: impl FnMut() -> Result<T>,
) -> Result<T> {
    if count == 0 {
        return Err("expected a positive repeat count".into());
    }
    #[cfg(target_os = "linux")]
    let host = (profile && std::env::var_os("MCTS_BENCH_PROFILE").is_some())
        .then(host::Sampler::start)
        .transpose()?;
    #[cfg(target_os = "linux")]
    let profile = profile && host.is_none();
    #[cfg(not(feature = "cuda-fast"))]
    if profile {
        return Err("profiling requires cuda-fast".into());
    }
    #[cfg(feature = "cuda-fast")]
    let range = if profile {
        let context = cudarc::driver::CudaContext::new(0)?;
        context.bind_to_thread()?;
        cudarc::driver::profiler_start()?;
        Some(context)
    } else {
        None
    };
    let result = (|| {
        let mut last = None;
        for _ in 0..count {
            let start = Instant::now();
            let output = run()?;
            times.push(elapsed(start));
            last = Some(output);
            #[cfg(target_os = "linux")]
            if let Some(sampler) = &host {
                sampler.sample(times.len());
            }
        }
        last.ok_or_else(|| "no output".into())
    })();
    #[cfg(feature = "cuda-fast")]
    if let Some(context) = range {
        context.bind_to_thread()?;
        cudarc::driver::profiler_stop()?;
    }
    result
}

pub(super) fn elapsed(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}
