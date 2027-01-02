//! Exercise the actual CUDA service queue without launching foreign GPU work.
use super::{Device, Error, Recording, StreamId};
use burn::tensor::Tensor;
use cubecl::cuda::{CudaDevice, CudaRuntime};
use cubecl_common::device_handle::DeviceHandle;
use cubecl_server::{
    config::{CubeClRuntimeConfig, RuntimeConfig},
    runtime::Runtime,
    stream::WriteScoped,
};
use std::{sync::mpsc, thread, time::Duration};

type Service = DeviceHandle<<CudaRuntime as Runtime>::Server>;
const TIMEOUT: Duration = Duration::from_secs(5);

#[test]
fn a_neighbour_cannot_enter_the_service_during_recording() -> Result<(), Error> {
    let device = Device::cuda(0);
    // The handshake needs a nonblocking submit on a separate service thread.
    if Service::is_blocking() || !crate::_cube::eager_cuda(&device) {
        return Ok(());
    }
    let client = cubecl::Device::Cuda(CudaDevice { index: 0 }).client();
    let service = Service::new(client.service_id().device);
    assert_eq!(service.service_id(), client.service_id());
    let owner = StreamId::current();
    let neighbour = StreamId {
        value: owner
            .value
            .wrapping_add(u64::from(CubeClRuntimeConfig::get().streaming.max_streams)),
    };
    assert_ne!(neighbour, owner);

    let (start, request) = mpsc::channel();
    let (queued, submitted) = mpsc::channel();
    let (report, observed) = mpsc::channel();
    let input = Tensor::<1>::from_floats([2.], &device);
    thread::scope(|scope| {
        scope.spawn(move || {
            if request.recv().is_err() {
                return;
            }
            neighbour.executes(|| {
                service.submit(move |server| {
                    let stream = StreamId::current();
                    let state = server
                        .capturing(stream)
                        .map(|window| (window.owner(), window.is_recording()));
                    let _ = report.send((stream, state));
                });
                service.flush_queue();
            });
            let _ = queued.send(());
        });

        let mut calls = 0;
        let recorded = Recording::new(&device, move || {
            calls += 1;
            if calls == 4 {
                // The first three calls warm up. On the recorded call, wait
                // only for submission. Waiting for execution here would
                // deadlock a recording that owns the CUDA service thread.
                start.send(()).map_err(|_| Error::Cuda("neighbour ready"))?;
                submitted
                    .recv_timeout(TIMEOUT)
                    .map_err(|_| Error::Cuda("probe queued"))?;
            }
            Ok(input.clone() * 2.)
        })?;
        device.sync().map_err(|_| Error::Cuda("draining probe"))?;
        let (stream, state) = observed
            .recv_timeout(TIMEOUT)
            .map_err(|_| Error::Cuda("probe completed"))?;
        assert_eq!(stream, neighbour);
        assert_eq!(state, Some((None, false)), "capture owner {owner:?}");
        drop(recorded);
        Ok(())
    })
}

#[test]
fn fusion_fails_before_any_warmup_or_recording() {
    let device = Device::cuda(0);
    if !crate::_cube::eager_cuda(&device) {
        let result = Recording::<()>::new(&device, || panic!("entered a Fusion recording"));
        assert!(matches!(
            result,
            Err(Error::Cuda("graph capture requires eager CUDA"))
        ));
    }
}
