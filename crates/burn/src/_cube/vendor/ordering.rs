//! Check the physical dependency with events. Never issue an unordered read of the output.
#![allow(clippy::unwrap_used)]
use super::*;
use crate::_cube::Import;
use burn::{
    backend::Cuda,
    tensor::{Tensor, TensorData},
};
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use cudarc::driver::result::{DriverError, event};
use std::time::Duration;

struct Event(sys::CUevent);

impl Event {
    fn new() -> Self {
        Self(event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING).unwrap())
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: This event is uniquely owned on the CUDA service thread.
        let _ = unsafe { event::destroy(self.0) };
    }
}

// No CUDA calls or waits for another thread. The producer always resumes.
unsafe extern "C" fn delay(_: *mut c_void) {
    std::thread::sleep(Duration::from_millis(150));
}

const VALUE: f32 = 19.;

fn overtakes(split: bool) -> bool {
    let device = crate::Device::cuda(0);
    assert!(crate::_cube::eager_cuda(&device));
    let producer = StreamId::current();
    let consumer = StreamId {
        value: producer.value.wrapping_add(1),
    };
    let input = Tensor::<1>::from_floats([1.], &device);
    let input = Cuda::eager(input.try_into_primitive::<Cuda>().ok().unwrap()).unwrap();
    let service = DeviceHandle::<Server>::new(input.handle.service.device);
    let (dst, base) = if split {
        // The original producer assigned a slice cursor in a separate service call.
        let dst = empty_device_contiguous_dtype(
            input.client.clone(),
            input.device.clone(),
            [1].into(),
            DType::F32,
        );
        (dst, None)
    } else {
        let descriptor = MemoryLayoutDescriptor::contiguous([1].into(), size_of::<f32>());
        let (dst, base) = destination(&input, descriptor).unwrap();
        (dst, Some(base))
    };
    let src = input.handle.binding();
    let out = dst.handle.clone().binding();
    assert_eq!(src.stream, producer);
    assert_eq!(out.stream, producer);
    let early = service
        .submit_blocking(move |server| {
            // A second caller consumes an older tensor between layout selection and launch.
            // Force that interleaving directly on the service, independent of CPU scheduling.
            let other = server
                .write_streams()
                .resolve(consumer, [&src].into_iter())
                .unwrap()
                .current()
                .sys;
            let before_write = Event::new();
            let after_wait = Event::new();
            let mut issued = false;
            let mut write = |stream: CUstream, ptr: sys::CUdeviceptr| {
                assert_ne!(stream, other, "need at least two physical CUDA streams");
                // SAFETY: The scope owns one writable f32 on this live stream.
                // The bounded callback has no borrowed data or external dependencies.
                unsafe {
                    sys::cuLaunchHostFunc(stream, Some(delay), std::ptr::null_mut())
                        .result()
                        .unwrap();
                    event::record(before_write.0, stream).unwrap();
                    sys::cuMemsetD32Async(ptr, VALUE.to_bits(), 1, stream)
                        .result()
                        .unwrap();
                }
                issued = true;
                Ok(())
            };
            if let Some(base) = base {
                Buffers {
                    base,
                    tensors: [src.clone(), src, out.clone()],
                    third: None,
                    scratch: None,
                }
                .launch::<Event>(server, producer, |p| {
                    write(p.stream, p.out as sys::CUdeviceptr)
                });
            } else {
                // Same producer, with the destination already bound before the first wait.
                let resource = server.get_resource(out.clone(), producer).unwrap();
                ExecuteScope::launching(
                    server,
                    KernelId::new::<Event>(),
                    producer,
                    [&src, &src].into_iter(),
                    vec![out.clone()],
                )
                .execute(|server| {
                    let mut streams = server
                        .write_streams()
                        .resolve(producer, [&src, &src].into_iter())?;
                    write(streams.current().sys, resource.resource().ptr)
                })
                .into_result()
                .unwrap();
            }
            assert!(issued);
            let mut streams = server
                .write_streams()
                .resolve(consumer, [&out].into_iter())
                .unwrap();
            assert_eq!(streams.current().sys, other);
            // SAFETY: Both events stay live and their streams belong to this service.
            // A completed consumer marker before the producer marker proves a missing wait.
            unsafe {
                event::record(after_wait.0, other).unwrap();
                event::synchronize(after_wait.0).unwrap();
                let state = event::query(before_write.0);
                if state == Err(DriverError(sys::CUresult::CUDA_ERROR_NOT_READY)) {
                    event::synchronize(before_write.0).unwrap();
                    true
                } else {
                    state.unwrap();
                    false
                }
            }
        })
        .unwrap_or_else(|e| e.resume());
    // Only the producer reads back the actual word, in order after the write.
    let output = Tensor::<1>::from_primitive::<Cuda>(Cuda::import(dst));
    assert_eq!(output.into_data(), TensorData::new(vec![VALUE], [1]));
    early
}

#[test]
#[ignore = "requires eager CUDA and independent physical streams"]
fn binding_and_write_share_one_service_call() {
    let mut old = 0;
    let mut current = 0;
    for split in [true, false, false, true, true, false, false, true] {
        let early = overtakes(split);
        if split {
            old += usize::from(early);
        } else {
            current += usize::from(early);
        }
    }
    eprintln!("consumer overtook producer, split {old}/4, deferred {current}/4");
    assert_eq!(current, 0, "deferred binding missed a producer wait");
    assert!(
        old > 0,
        "inconclusive control, split binding never overtook the producer"
    );
}
