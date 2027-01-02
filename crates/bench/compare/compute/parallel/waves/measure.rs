//! One whitespace-delimited line per independent timing cell on standard input.
//! See protocol.md for the distinction between a model row and a GPU launch.

mod adapter;
mod bounds;
mod fixed;
mod flat;
#[cfg(feature = "cuda")]
mod gpu;
#[path = "../segments/kernel.rs"]
mod kernel;
#[path = "../segments/layout.rs"]
mod layout;
#[cfg(feature = "cuda")]
mod timing;
mod world;

use arbolearn::rng::Rng;
use bounds::height;
use layout::Buffer;
use std::{
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};
use world::{World, build};

const C: f64 = 0.25;

pub struct Panel {
    pub key: String,
    pub budget: usize,
    pub map: World,
    pub starts: Vec<(u32, u32)>,
}

fn csv<T: ToString>(v: &[T]) -> String {
    v.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

impl Panel {
    fn parse(line: &str) -> Self {
        let fields = line.split_ascii_whitespace().collect::<Vec<_>>();
        assert_eq!(fields.len(), 5);
        let key = fields[0].to_owned();
        let width = fields[1].parse().unwrap();
        let budget = fields[2].parse().unwrap();
        let rows = fields[3].parse().unwrap();
        let seed: u32 = fields[4].parse().unwrap();
        assert!(matches!(budget, 32 | 128) && matches!(rows, 1 | 64 | 1024));
        let map = build(width, seed);
        let mut rng = Rng::new(u64::from(seed) + 0xa03218b300000000);
        let mut ids: Vec<_> = (0..map.roots as u32).collect();
        let mut starts = Vec::new();
        for _ in 0..rows {
            let j = rng.index(ids.len()).unwrap();
            starts.push((ids.swap_remove(j), rng.next_u64() as u32));
        }
        Self {
            key,
            budget,
            map,
            starts,
        }
    }

    fn check(&self) -> Controls {
        let t = &self.map.table;
        let key = &self.key;
        let n = self.budget + 1;
        let limit = height(t, self.budget);
        let lanes = self.starts.len();
        let start = Instant::now();
        let packed = adapter::pack(t);
        let (roots, config) = adapter::plan(&self.starts, self.budget);
        let pack_ns = start.elapsed().as_nanos();
        let mut buffer = Buffer::new(t.width, self.budget, &self.starts);
        let mut cpu = Vec::new();
        for repeat in 0..4 {
            let start = Instant::now();
            let direct = self
                .starts
                .iter()
                .map(|&(s, _)| {
                    let p = t.edges + s as usize * t.width;
                    let mut a = 0;
                    for j in 1..t.width {
                        if t.table[p + j] > t.table[p + a] {
                            a = j;
                        }
                    }
                    a as u32
                })
                .collect::<Vec<_>>();
            let z = start.elapsed().as_nanos();
            let start = Instant::now();
            let exact = self
                .starts
                .iter()
                .map(|&(s, _)| {
                    let q = &self.map.q[s as usize * t.width..][..t.width];
                    let mut a = 0;
                    for i in 1..t.width {
                        if q[i] > q[a] {
                            a = i;
                        }
                    }
                    a as u32
                })
                .collect::<Vec<_>>();
            let dp = start.elapsed().as_nanos();
            let start = Instant::now();
            let t16 = packed.search_actions(&roots, config, 1).unwrap();
            let ts = start.elapsed().as_nanos();
            let start = Instant::now();
            buffer.cpu(t, C);
            let chosen = (0..lanes)
                .map(|lane| {
                    let mut a = 0;
                    for i in 1..t.width {
                        if buffer.policies[lane + lanes * i] > buffer.policies[lane + lanes * a] {
                            a = i;
                        }
                    }
                    a as u32
                })
                .collect::<Vec<_>>();
            let k = start.elapsed().as_nanos();
            let start = Instant::now();
            let f4 = flat::cpu(t, &self.starts, self.budget, 4);
            let short = start.elapsed().as_nanos();
            let start = Instant::now();
            let f8 = flat::cpu(t, &self.starts, self.budget, 8);
            let long = start.elapsed().as_nanos();
            let t16 = t16.into_iter().map(|x| u32::try_from(x).unwrap()).collect();
            let decisions = black_box(vec![direct, exact, t16, chosen, f4, f8]);
            if repeat == 0 {
                cpu = decisions;
            } else {
                assert_eq!(cpu, decisions);
            }
            println!("cpu {key} {repeat} {z} {dp} {ts} {k} {short} {long}");
        }
        let (name, strong) = fixed::selected(t.width, config);
        let start = Instant::now();
        let tuned = if name == "T16" {
            cpu[2].clone()
        } else {
            packed
                .search_actions(&roots, strong, 1)
                .unwrap()
                .into_iter()
                .map(|x| u32::try_from(x).unwrap())
                .collect()
        };
        let ns = if name == "T16" {
            0
        } else {
            start.elapsed().as_nanos()
        };
        println!("fixed {key} {name} {ns}");
        let mut levels = vec![0usize; limit + 1];
        let mut padding = 0;
        for i in 0..n * lanes {
            let tag = buffer.tree[i + 3 * lanes * n] + buffer.tree[i + 4 * lanes * n];
            assert!((1..=limit + 1).contains(&(tag as usize)));
            levels[(tag - 1) as usize] += 1;
            if i >= lanes && buffer.tree[i + 2 * n * lanes] as usize >= t.edges - t.width {
                padding += 1;
            }
        }
        let host = &self.map;
        let table_bytes = 4 * t.table.len() + 8 * t.data.len();
        println!(
            "model {key} {} {} {table_bytes} {} {} {} {} {pack_ns} {padding} {}",
            t.width,
            self.budget,
            host.table_ns,
            host.dp_ns,
            host.dp_edges,
            host.dp_bytes,
            csv(&levels)
        );
        for (lane, &(s, seed)) in self.starts.iter().enumerate() {
            let r = buffer.output(t, lane);
            assert_eq!(r.action as u32, cpu[3][lane]);
            let q = &self.map.q[s as usize * t.width..][..t.width];
            let ticks = q
                .iter()
                .map(|&v| {
                    assert_eq!((v * 32.).fract(), 0.);
                    (v * 32.) as i32
                })
                .collect::<Vec<_>>();
            println!(
                "root {key} {lane} {s} {seed} {} {} {} {} {} {} {} {} {}",
                csv(&ticks),
                csv(&cpu.iter().map(|v| v[lane]).collect::<Vec<_>>()),
                r.depth,
                r.value,
                csv(&r.counts),
                csv(&r.policy),
                buffer.policies[lanes * t.width + lane],
                buffer.values[lane],
                tuned[lane]
            );
        }
        Controls { cpu, buffer, tuned }
    }
}

pub struct Controls {
    pub cpu: Vec<Vec<u32>>,
    pub buffer: Buffer,
    pub tuned: Vec<u32>,
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    for line in io::stdin().lock().lines() {
        let p = Panel::parse(&line.unwrap());
        if mode == "cpu" {
            black_box(p.check());
            continue;
        }
        #[cfg(feature = "cuda")]
        match mode.as_str() {
            "paired" => timing::paired(&p, &p.check(), 16),
            "quick" => timing::paired(&p, &p.check(), 1),
            name => timing::profile(&p, name),
        }
        #[cfg(not(feature = "cuda"))]
        panic!("CUDA support is required for this comparison");
    }
}
