//! Isolate CubeCL device submission from the GPU, model and optimizer.
//! Use a separate binary pinned to the CubeCL release under test.
use cubecl_common::{
    device::{DeviceId, DeviceService, ServerUtilitiesHandle},
    device_handle::DeviceHandle,
};
use std::{
    sync::{Arc, Barrier},
    time::{Duration, Instant},
};
struct Service(usize);
impl DeviceService for Service {
    fn init(_: DeviceId) -> Self {
        Self(0)
    }
    fn utilities(&self) -> ServerUtilitiesHandle {
        Arc::new(())
    }
}
fn run(h: &DeviceHandle<Service>, count: usize, work: u32) -> usize {
    for _ in 0..count {
        h.submit(move |s| {
            for _ in 0..work {
                std::hint::spin_loop();
            }
            s.0 += 1;
        });
    }
    h.submit_blocking(|s| std::mem::take(&mut s.0)).unwrap()
}
fn main() {
    let cases: &[(usize, u32)] = match std::env::args().nth(1).as_deref() {
        Some("--stress") => return stress(),
        Some("--drain") => return saturated(),
        // Include both sides of a queue swap and a partially filled tail.
        // The final blocking count itself also reserves a slot.
        Some("--short") => &[
            (1, 0),
            (17, 0),
            (31, 0),
            (32, 0),
            (33, 0),
            (64, 0),
            (257, 0),
            (1024, 0),
            (1024, 25),
        ],
        None => &[(64, 0), (1024, 0), (8192, 0), (8192, 25)],
        _ => panic!("expected --short, --stress or --drain"),
    };
    let dev = DeviceId {
        type_id: 0,
        index_id: 0,
    };
    let service = DeviceHandle::<Service>::new(dev);
    for &(size, work) in cases {
        let mut times = [vec![], vec![]];
        for i in 0..17 {
            for j in 0..2 {
                let m = (i + j) % 2;
                let t = Instant::now();
                let n = if m == 0 {
                    run(&service, size, work)
                } else {
                    service.exclusive(|| run(&service, size, work)).unwrap()
                };
                let dt = t.elapsed().as_nanos();
                assert_eq!(size, n);
                if i > 1 {
                    times[m].push(dt);
                }
            }
        }
        for (i, t) in times.iter_mut().enumerate() {
            t.sort_unstable();
            println!(
                "n={size} work={work} exclusive={i} median_us={:.2} max_us={:.2}",
                t[t.len() / 2] as f64 / 1e3,
                t[t.len() - 1] as f64 / 1e3
            );
        }
    }
    drop(service);
    DeviceHandle::<Service>::shutdown(dev);
}

struct State(Vec<usize>);
impl DeviceService for State {
    fn init(_: DeviceId) -> Self {
        Self(vec![0; 32])
    }
    fn utilities(&self) -> ServerUtilitiesHandle {
        Arc::new(())
    }
}
fn stress() {
    let id = DeviceId {
        type_id: 0,
        index_id: 1,
    };
    for n in [1, 2, 3, 8, 17, 32] {
        let t = Instant::now();
        let mut total = 0;
        for cycle in 0..5 {
            let h = DeviceHandle::<State>::new(id);
            let go = Arc::new(Barrier::new(n));
            let jobs = vec![h.clone(); n]
                .into_iter()
                .enumerate()
                .map(|(i, q)| {
                    let b = go.clone();
                    std::thread::spawn(move || {
                        b.wait();
                        let start = (cycle * 7 + 3 * i) % 19;
                        let size = 1024 + start;
                        for turn in 0..size {
                            q.submit(move |s| {
                                assert_eq!(s.0[i], turn);
                                if i == 0 && turn % 149 == 9 {
                                    std::thread::sleep(Duration::from_micros(100));
                                }
                                s.0[i] += 1;
                            });
                            if turn % 137 == start {
                                assert_eq!(q.submit_blocking(move |s| s.0[i]).unwrap(), turn + 1);
                            }
                            if turn % 67 == start {
                                q.flush_queue();
                            }
                        }
                        let done = q
                            .exclusive(|| q.submit_blocking(move |s| s.0[i]).unwrap())
                            .unwrap();
                        assert_eq!(done, size);
                        done
                    })
                })
                .collect::<Vec<_>>();
            let count = jobs.into_iter().map(|j| j.join().unwrap()).sum::<usize>();
            assert_eq!(
                h.submit_blocking(|s| s.0.iter().sum::<usize>()).unwrap(),
                count
            );
            total += count;
            drop(h);
            DeviceHandle::<State>::shutdown(id);
        }
        println!("producers={n} ok={total} elapsed={:?}", t.elapsed());
    }
}

// Stop the consumer at a known point, fill its second buffer, then
// enqueue on more producers than slots. All waiters must finish, the
// unflushed tail must drain and a recreated service must start clean.
fn saturated() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::sync_channel,
    };
    const SLOTS: usize = 32; // CHANNEL_MAX_TASK in cubecl-common 0.11.4
    let dev = DeviceId {
        type_id: 0,
        index_id: 2,
    };
    let max_wait = Duration::from_secs(15);
    for n in [1, 2, 7, SLOTS + 1] {
        let counts = Arc::new(AtomicUsize::new(0));
        let server = DeviceHandle::<Service>::new(dev);
        let (ready, wait) = sync_channel(0);
        let (restart, pause) = sync_channel(0);
        server.submit(move |s| {
            assert_eq!(s.0, 0);
            ready.send(()).unwrap();
            pause.recv_timeout(max_wait).unwrap();
        });
        server.flush_queue();
        wait.recv_timeout(max_wait).unwrap();
        for _ in 0..SLOTS {
            server.submit(|s| s.0 += 1);
        }
        let arrived = Arc::new(Barrier::new(n + 1));
        let senders = (0..n)
            .map(|i| {
                let h = server.clone();
                let b = arrived.clone();
                let seen = counts.clone();
                std::thread::spawn(move || {
                    b.wait();
                    for _ in 0..(SLOTS + i) {
                        let done = seen.clone();
                        h.submit(move |s| {
                            assert!(s.0 >= SLOTS);
                            done.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                })
            })
            .collect::<Vec<_>>();
        arrived.wait();
        std::thread::sleep(Duration::from_millis(8));
        assert_eq!(counts.load(Ordering::Relaxed), 0);
        restart.send(()).unwrap();
        drop(server);
        for t in senders {
            t.join().unwrap();
        }
        // CubeCL asks callers to release their client handles before shutdown.
        DeviceHandle::<Service>::shutdown(dev);
        let received = counts.load(Ordering::Relaxed);
        assert_eq!(received, n * SLOTS + n * (n - 1) / 2);
        println!("drained producers={n} replies={received}");
    }
}
