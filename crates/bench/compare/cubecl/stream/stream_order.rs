//! Probe CUDA dependencies without issuing a racing read or write.
use cubecl::{cuda::CudaRuntime, prelude::*, server::Handle};
use cubecl_common::device_handle::DeviceHandle;
use cubecl_environment::stream::StreamId;
use cubecl_server::{runtime::Runtime, stream::WriteScoped};
use cudarc::driver::{result::stream, sys};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

static LOCK: Mutex<()> = Mutex::new(());
static MARKED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn mark(_: *mut std::ffi::c_void) {
    // Never call CUDA or wait for the probing stream here.
    std::thread::sleep(std::time::Duration::from_millis(150));
    MARKED.store(true, Ordering::Release);
}

#[cube(launch)]
fn increment(input: &[f32], output: &mut [f32]) {
    output[0] = input[0] + 5.0f32;
}

fn add_five(client: &Client, input: Handle) -> Handle {
    // SAFETY: Both handles below cover exactly one f32.
    let arg = |handle| unsafe { BufferArg::from_raw_parts(handle, 1) };
    let (output, dest) = if input.can_mut() {
        (input.clone(), BufferArg::alias(0, 1))
    } else {
        let output = client.empty(size_of::<f32>());
        let dest = arg(output.clone());
        (output, dest)
    };
    increment::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        arg(input),
        dest,
    );
    output
}

fn probe(shared: bool) {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    type Server = <CudaRuntime as Runtime>::Server;
    let client = CudaRuntime::client(&Default::default());
    let service = DeviceHandle::<Server>::new(client.service_id().device);
    let owner = StreamId::allocate();
    let other = StreamId::allocate();
    for measured in [false, true] {
        // Warm up the same kernel and allocations before timing the marker.
        let input = owner.executes(|| {
            let x = client.create_from_slice(f32::as_bytes(&[1.0]));
            client.read_one(x.clone()).unwrap();
            assert_eq!(x.stream, owner);
            assert!(x.can_mut());
            x
        });
        let retained = shared.then(|| input.clone());
        if measured {
            MARKED.store(false, Ordering::Release);
            service
                .submit_blocking(move |server| {
                    let mut streams = server
                        .write_streams()
                        .resolve(other, std::iter::empty())
                        .unwrap();
                    // SAFETY: The service owns the stream. The callback has no borrowed state.
                    unsafe {
                        sys::cuLaunchHostFunc(
                            streams.current().sys,
                            Some(mark),
                            std::ptr::null_mut(),
                        )
                        .result()
                        .unwrap();
                    }
                })
                .unwrap_or_else(|e| e.resume());
        }
        let result = other.executes(|| {
            let result = add_five(&client, input);
            // Wait for submission on the service thread without waiting for the GPU.
            client.check([&result]).unwrap();
            result
        });
        if let Some(x) = &retained {
            assert_ne!(x.memory.descriptor().id, result.memory.descriptor().id);
        }
        let target = retained.as_ref().unwrap_or(&result);
        let (allowed, binding) = owner.executes(|| {
            // Reads are always allowed. Query write eligibility before cloning.
            (!shared || target.can_mut(), target.clone().binding())
        });
        let (pending, early) = service
            .submit_blocking(move |server| {
                let pending = !MARKED.load(Ordering::Acquire);
                let mut streams = server
                    .write_streams()
                    .resolve(owner, [&binding].into_iter())
                    .unwrap();
                let a = streams.current().sys;
                let b = streams.get(&other).sys;
                assert_ne!(a, b, "need two independent CUDA streams");

                // SAFETY: The service keeps both streams alive until the closure returns.
                unsafe {
                    stream::synchronize(a).unwrap();
                    let early = !MARKED.load(Ordering::Acquire);
                    stream::synchronize(b).unwrap();
                    (pending, early)
                }
            })
            .unwrap_or_else(|e| e.resume());
        let bytes = owner.executes(|| client.read_one(result).unwrap());
        assert_eq!(f32::from_bytes(&bytes), &[6.0]);
        if measured {
            eprintln!("shared={shared} pending={pending} allowed={allowed} overtook={early}");
            assert!(
                pending,
                "marker expired before probe, retry on an idle device"
            );
            assert!(
                !(allowed && early),
                "owner could access the buffer before the foreign kernel started"
            );
        }
    }
}

#[test]
#[ignore = "requires two independent CUDA streams"]
fn owner_read_waits_for_foreign_write() {
    probe(false);
}

#[test]
#[ignore = "requires two independent CUDA streams"]
fn owner_reuse_waits_for_foreign_read() {
    probe(true);
}

#[test]
#[ignore = "requires two independent CUDA streams"]
fn foreign_read_waits_for_later_owner_write() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    type Server = <CudaRuntime as Runtime>::Server;
    let client = CudaRuntime::client(&Default::default());
    let service = DeviceHandle::<Server>::new(client.service_id().device);
    let owner = StreamId::allocate();
    let reader = StreamId::allocate();
    for measured in [false, true] {
        // A owns two distinct allocations. Complete both uploads before B
        // resolves z. Only z has ever been shared when A later updates x.
        let (x, z) = owner.executes(|| {
            let x = client.create_from_slice(f32::as_bytes(&[1.0]));
            let z = client.create_from_slice(f32::as_bytes(&[2.0]));
            assert_eq!(x.stream, owner);
            assert_eq!(z.stream, owner);
            assert_ne!(x.memory.descriptor().id, z.memory.descriptor().id);
            client.read_one(z.clone()).unwrap();
            (x, z)
        });
        let first = reader.executes(|| z.binding());
        if measured {
            MARKED.store(false, Ordering::Release);
        }
        service
            .submit_blocking(move |server| {
                // Record the earlier wait in the actual stream pool.
                let b = server
                    .write_streams()
                    .resolve(reader, [&first].into_iter())
                    .unwrap()
                    .current()
                    .sys;
                let a = server
                    .write_streams()
                    .resolve(owner, std::iter::empty())
                    .unwrap()
                    .current()
                    .sys;
                assert_ne!(a, b, "need two independent CUDA streams");
                // SAFETY: Both streams belong to the service. The callback
                // has no borrowed state and cannot wait on the consumer.
                unsafe {
                    stream::synchronize(b).unwrap();
                    if measured {
                        sys::cuLaunchHostFunc(a, Some(mark), std::ptr::null_mut())
                            .result()
                            .unwrap();
                    }
                }
            })
            .unwrap_or_else(|e| e.resume());
        let result = owner.executes(|| {
            assert!(x.can_mut());
            let allocation = x.memory.descriptor().id;
            let result = add_five(&client, x);
            assert_eq!(allocation, result.memory.descriptor().id);
            client.check([&result]).unwrap();
            result
        });
        let second = reader.executes(|| result.clone().binding());
        let (pending, early) = service
            .submit_blocking(move |server| {
                let pending = !MARKED.load(Ordering::Acquire);
                let mut streams = server
                    .write_streams()
                    .resolve(reader, [&second].into_iter())
                    .unwrap();
                let b = streams.current().sys;
                let a = streams.get(&owner).sys;
                assert_ne!(a, b, "need two independent CUDA streams");
                // SAFETY: B issues no read. Observe when it would be allowed
                // to consume x, then wait for A before checking the result.
                unsafe {
                    stream::synchronize(b).unwrap();
                    let early = !MARKED.load(Ordering::Acquire);
                    stream::synchronize(a).unwrap();
                    (pending, early)
                }
            })
            .unwrap_or_else(|e| e.resume());
        let bytes = owner.executes(|| client.read_one(result).unwrap());
        assert_eq!(f32::from_bytes(&bytes), &[6.0]);
        if measured {
            eprintln!("owner_write=true pending={pending} in_place=true overtook={early}");
            assert!(
                pending,
                "marker expired before probe, retry on an idle device"
            );
            assert!(!early, "foreign reader missed the later owner write");
        }
    }
}
