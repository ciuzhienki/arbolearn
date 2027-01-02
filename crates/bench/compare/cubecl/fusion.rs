//! Standalone Burn Fusion probe. The neighbouring thread reads only CUDA service state.
use burn::{
    backend::{Backend, Cuda, Dispatch},
    tensor::{Device, Tensor},
};
use cubecl::cuda::{CudaDevice, CudaRuntime};
use cubecl_common::device_handle::DeviceHandle;
use cubecl_environment::stream::StreamId;
use cubecl_server::{
    config::{CubeClRuntimeConfig, RuntimeConfig},
    runtime::Runtime,
    stream::WriteScoped,
};
use std::{any::type_name, sync::mpsc, thread, time::Duration};

type Service = DeviceHandle<<CudaRuntime as Runtime>::Server>;
const TIMEOUT: Duration = Duration::from_secs(5);

fn main() {
    assert!(!Service::is_blocking(), "requires a separate CUDA runner");
    let device = Device::cuda(0);
    let client = cubecl::Device::Cuda(CudaDevice { index: 0 }).client();
    let service = Service::new(client.service_id().device);
    assert_eq!(service.service_id(), client.service_id());
    let owner = StreamId::current();
    let slots = u64::from(CubeClRuntimeConfig::get().streaming.max_streams);
    let neighbour = StreamId {
        value: owner.value.checked_add(slots).unwrap(),
    };
    assert_ne!(neighbour, owner);
    println!(
        "{} owner={owner} neighbour={neighbour} slots={slots}",
        type_name::<Cuda>()
    );

    let input = Tensor::<1>::from_floats([2.], &device);
    device.sync().unwrap();
    let dispatch = device.as_dispatch();
    Dispatch::graph_prepare(dispatch).unwrap();
    for _ in 0..3 {
        let output = input.clone() * 2.;
        device.sync().unwrap();
        drop(output);
    }
    Dispatch::graph_start_capture(dispatch).unwrap();
    let (queued, submitted) = mpsc::channel();
    let (report, observed) = mpsc::channel();
    let worker = thread::spawn(move || {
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
    // Wait for submission only. An isolated service can defer the read until stop.
    let submission = submitted.recv_timeout(TIMEOUT);
    let output = input.clone() * 2.;
    let graph = Dispatch::graph_stop_capture(dispatch).unwrap();
    drop(graph);
    drop(output);
    submission.expect("probe submission");
    let (stream, state) = observed.recv_timeout(TIMEOUT).expect("probe execution");
    worker.join().unwrap();
    assert_eq!(stream, neighbour);
    assert_eq!(state, Some((None, false)), "foreign access on {stream}");
}
