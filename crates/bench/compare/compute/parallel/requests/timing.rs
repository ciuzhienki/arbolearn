//! Charge every request through the synchronous return of a full host action vector.

use crate::{Cell, Table, cpu};
use arbolearn::rng::Rng;
use std::{hint::black_box, time::Instant};

#[derive(Clone, Copy)]
enum Method {
    Dp,
    Lazy,
    One,
    Host(usize),
    #[cfg(feature = "cuda")]
    Device(usize),
}

enum Ready {
    Cached(Vec<u32>),
    One(Table),
    Host(Table, cpu::Tree),
    #[cfg(feature = "cuda")]
    Device(Box<crate::gpu::Device>),
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Self::Dp => "dp",
            Self::Lazy => "lazy",
            Self::One => "one",
            Self::Host(32) => "c32",
            Self::Host(128) => "c128",
            #[cfg(feature = "cuda")]
            Self::Device(32) => "g32",
            #[cfg(feature = "cuda")]
            Self::Device(128) => "g128",
            _ => unreachable!(),
        }
    }

    fn fresh(self, p: &Cell, starts: &[(u32, u32)]) -> Vec<u32> {
        if matches!(self, Self::Lazy) {
            return cpu::subset(p.seed, starts);
        }
        let table = cpu::generate(p.width, p.seed);
        match self {
            Self::Dp => cpu::choose(&cpu::exact(&table), starts),
            Self::Lazy => unreachable!(),
            Self::One => cpu::one(&table, starts),
            Self::Host(b) => cpu::k(&table, starts, b),
            #[cfg(feature = "cuda")]
            Self::Device(b) => crate::gpu::Device::new(&table, p.n, b).run(starts),
        }
    }

    fn prepare(self, p: &Cell) -> Ready {
        if matches!(self, Self::Lazy) {
            return Ready::Cached(cpu::lazy(p.seed));
        }
        let table = cpu::generate(p.width, p.seed);
        match self {
            Self::Dp => Ready::Cached(cpu::exact(&table)),
            Self::Lazy => unreachable!(),
            Self::One => Ready::One(table),
            Self::Host(b) => Ready::Host(table, cpu::Tree::new(p.width, p.n, b)),
            #[cfg(feature = "cuda")]
            Self::Device(b) => Ready::Device(Box::new(crate::gpu::Device::new(&table, p.n, b))),
        }
    }

    // Named arrays in one request. The caller supplies the same root and key slice in all cases.
    fn bytes(self, p: &Cell, resident: bool) -> (usize, usize) {
        let n = p.n;
        let table = cpu::table_bytes(p.width);
        let host = match self {
            Self::Dp | Self::Lazy if resident => 4 * if p.width == 4 { 2352 } else { 1024 },
            Self::Dp => table + cpu::exact_bytes(p.width),
            Self::Lazy => cpu::lazy_bytes(),
            Self::One => table,
            Self::Host(b) => table + cpu::k_bytes(p.width, b, n),
            #[cfg(feature = "cuda")]
            Self::Device(b) => {
                let device = table + n * (36 * (b + 1) + 12 + 8 * (p.width + 2));
                return (12 * n + if resident { 0 } else { table }, device);
            }
        };
        (host + 4 * n, 0)
    }
}

struct Arm {
    method: Method,
    scope: &'static str,
    state: Option<Ready>,
}

impl Arm {
    fn new(p: &Cell, method: Method, resident: bool) -> Self {
        let (host, device) = method.bytes(p, resident);
        let (scope, state, setup) = if resident {
            let t = Instant::now();
            let ready = method.prepare(p);
            let ns = t.elapsed().as_nanos();
            #[cfg(feature = "cuda")]
            if let Ready::Device(ref gpu) = ready {
                assert_eq!(gpu.bytes(), device);
            }
            ("resident", Some(ready), ns)
        } else {
            ("fresh", None, 0)
        };
        println!(
            "layout {} {scope} {} {setup} {host} {device}",
            p.key,
            method.name()
        );
        Self {
            method,
            scope,
            state,
        }
    }

    fn decide(&mut self, p: &Cell, starts: &[(u32, u32)]) -> Vec<u32> {
        match &mut self.state {
            None => self.method.fresh(p, starts),
            Some(Ready::Cached(actions)) => cpu::choose(actions, starts),
            Some(Ready::One(t)) => cpu::one(t, starts),
            Some(Ready::Host(t, tree)) => tree.run(t, starts),
            #[cfg(feature = "cuda")]
            Some(Ready::Device(gpu)) => gpu.run(starts),
        }
    }
}

fn csv(entries: impl Iterator<Item = u32>) -> String {
    entries.map(|v| v.to_string()).collect::<Vec<_>>().join(",")
}

pub fn run(p: &Cell, gpu: bool, groups: usize) {
    let key = &p.key;
    println!("setup {key} {} {} {} {}", p.width, p.n, p.seed, p.order);
    let mut methods = vec![Method::Dp];
    if p.width == 32 {
        methods.push(Method::Lazy);
    }
    methods.extend([Method::One, Method::Host(32), Method::Host(128)]);
    #[cfg(feature = "cuda")]
    if gpu {
        methods.extend([Method::Device(32), Method::Device(128)]);
    }
    #[cfg(not(feature = "cuda"))]
    assert!(!gpu);
    let mut arms = Vec::new();
    for resident in [false, true] {
        for &method in &methods {
            arms.push(Arm::new(p, method, resident));
        }
    }
    let mut rng = Rng::new(p.order);
    let mut order: Vec<_> = (0..arms.len()).collect();
    for group in 0..=groups {
        let starts = cpu::request(p.width, p.n, p.seed, group);
        for i in (1..order.len()).rev() {
            order.swap(i, rng.index(i + 1).unwrap());
        }
        // Keep formatting and action verification outside both halves of the paired schedule.
        let mut rows = Vec::with_capacity(2 * arms.len());
        for turn in 0..2 {
            for (rank, &id) in order.iter().enumerate() {
                let arm = &mut arms[id];
                let t = Instant::now();
                let actions = black_box(arm.decide(p, &starts));
                let ns = t.elapsed().as_nanos();
                rows.push((turn, rank, id, ns, actions));
            }
            order.reverse();
        }
        let states = csv(starts.iter().map(|s| s.0));
        let keys = csv(starts.iter().map(|s| s.1));
        println!("request {key} {group} {states} {keys}");
        for (turn, rank, id, ns, actions) in rows {
            let arm = &arms[id];
            assert!(ns > 0 && actions.len() == p.n);
            assert!(actions.iter().all(|&a| (a as usize) < p.width));
            let csv = csv(actions.into_iter());
            println!(
                "clock {key} {group} {turn} {rank} {} {} {ns} {csv}",
                arm.scope,
                arm.method.name()
            );
        }
    }
}
