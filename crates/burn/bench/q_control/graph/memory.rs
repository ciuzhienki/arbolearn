//! Run one spec per process with `q_control --memory '<spec>'` on an idle GPU.
//! The extra barriers intentionally make these snapshots unsuitable for timing.
//! Device free bytes include other processes. The samples are not peak usage.
use super::{Engine, Problem, Request, Result, Student, default_device, emit, protocol};
use serde_json::json;

pub(super) fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let (spec, serve) = protocol::arguments(args)?;
    let device = default_device();
    if serve || spec.engine == Engine::Schedule || !arbolearn_burn::profile::eager_cuda(&device) {
        return Err("--memory expects one eager CUDA Burn spec".into());
    }
    let data = Problem::new(spec)?;
    let client = cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: 0 }).client();
    let context = cudarc::driver::CudaContext::new(0)?;
    let cleanup = || {
        client
            .memory_cleanup()
            .map_err(|e| format!("memory cleanup failed {e:?}"))
    };
    let mut samples = Vec::new();
    let mut sample = |phase: &'static str| -> Result<()> {
        device.sync()?;
        let report = client.memory_report(cubecl::MemoryScope::Device);
        // Auxiliary pools include host staging. Preserve their breakdown but
        // keep them out of the device allocator totals.
        let gpu = report
            .streams
            .iter()
            .fold(cubecl::MemoryUsage::default(), |usage, stream| {
                usage.combine(stream.pools.usage())
            });
        let (free, total) = context.mem_get_info()?;
        samples.push(json!({
            "phase":phase, "gpu":gpu, "report":report,
            "device_free_bytes":free, "device_total_bytes":total,
        }));
        Ok(())
    };
    sample("context")?;
    let student = Student::prepare(&data, spec.seed, &mut sample)?;
    sample("inference")?;
    let weights = {
        let mut run = student.session(&data)?;
        drop(student.model.export()?);
        sample("ready")?;
        drop(run(Request::Train(1))?);
        sample("first_fit")?;
        drop(run(Request::Infer(1))?);
        sample("first_infer")?;
        // Check for retained allocations across repeated replays. Return the
        // final online and target weights for numerical comparisons.
        drop(run(Request::Train(3))?);
        drop(run(Request::Infer(3))?);
        sample("repeated")?;
        let weights = run(Request::Verify)?;
        sample("verified")?;
        // The last replay has completed. Drain deferred frees while the
        // graphs still pin their pages, then compare against teardown.
        cleanup()?;
        sample("retained")?;
        weights
    };
    sample("drop_session")?;
    drop(student.evaluation);
    sample("drop_inference")?;
    drop(student.prepared);
    sample("drop_training")?;
    drop(student.model);
    sample("drop_model")?;
    cleanup()?;
    sample("cleanup")?;
    emit(&json!({"spec":spec, "samples":samples, "weights":weights}))
}
