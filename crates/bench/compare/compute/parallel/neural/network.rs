//! Predict whole trees and compare against alternative dispatch schedules.
//! Usage: network <weights> cpu|quick|paired|<load-name> < cells

#[path = "../waves/adapter.rs"]
mod adapter;
#[path = "../waves/bounds.rs"]
mod bounds;
#[cfg(feature = "cuda")]
mod device;
#[path = "../waves/fixed.rs"]
mod fixed;
#[path = "../waves/flat.rs"]
mod flat;
#[path = "../segments/kernel.rs"]
mod kernel;
#[path = "../segments/layout.rs"]
mod layout;
pub mod model;
pub mod one;
#[cfg(feature = "cuda")]
mod runner;
#[path = "../waves/world.rs"]
mod world;

use arbolearn::rng::Rng;
use layout::Buffer;
use model::{Model, STATES};
use std::{
    hint::black_box,
    io::{self, BufRead},
    path::Path,
    time::Instant,
};
use world::{World, build};

const C: f64 = 0.25;

pub struct Panel {
    name: String,
    starts: Vec<(u32, u32)>,
    budget: usize,
    depth: usize,
    map: World,
    features: Vec<f32>,
    old: Vec<u32>,
}

fn csv<T: ToString>(v: &[T]) -> String {
    v.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn measured<R>(op: impl FnOnce() -> R) -> (R, u128) {
    let then = Instant::now();
    let result = black_box(op());
    (result, then.elapsed().as_nanos())
}

impl Panel {
    fn new(line: &str, model: &Model, held_out: bool) -> Self {
        let items = line.split_ascii_whitespace().collect::<Vec<_>>();
        assert_eq!(items.len(), 5);
        let name = items[0].to_owned();
        assert_eq!(items[1], "32");
        let budget = items[2].parse().unwrap();
        let lanes = items[3].parse().unwrap();
        let seed: u32 = items[4].parse().unwrap();
        assert!(!(0x4e4e_0000..0x4e4e_0080).contains(&seed));
        assert!(matches!(budget, 32 | 128) && matches!(lanes, 1 | 64 | 1024));
        if held_out {
            assert_eq!(seed >> 24, 0x72);
        }
        let mut map = build(32, seed);
        let mut rng = Rng::new(u64::from(seed) + 0xf83102dc00000000);
        let mut ids: Vec<_> = (0..map.roots as u32).collect();
        let mut starts = Vec::new();
        for _ in 0..lanes {
            let i = rng.index(ids.len()).unwrap();
            starts.push((ids.swap_remove(i), rng.next_u64() as u32));
        }
        let t = &mut map.table;
        let depth = bounds::height(t, budget);
        let mut baseline = Buffer::new(32, budget, &starts);
        baseline.cpu(t, C);
        let old = actions(&baseline);
        let (features, ns) = measured(|| model::features(seed));
        let (_, init) = measured(|| {
            for s in 0..STATES {
                t.data[t.edges + s] = model.value(&features, s);
            }
        });
        assert!(t.data[t.edges..].iter().all(|v| v.is_finite()));
        println!(
            "setup {name} {seed} {budget} {lanes} {depth} {} {} {} {} {ns} {init}",
            map.table_ns, map.dp_ns, map.dp_bytes, map.dp_edges
        );
        Self {
            name,
            starts,
            budget,
            depth,
            map,
            features,
            old,
        }
    }

    // Assign every node its feature-based prediction before propagating. To
    // measure CPU work in the same model units, time fresh and deduplicated evaluations
    // on the identical list of requests without including the oracle table.
    fn reference(&self, model: &Model) -> Reference {
        let name = &self.name;
        let t = &self.map.table;
        let n = self.starts.len() * (self.budget + 1);
        let (table, pack_ns) = measured(|| adapter::pack(t));
        let (roots, config) = adapter::plan(&self.starts, self.budget);
        let (_, tuned) = fixed::selected(32, config);
        let mut buffer = Buffer::new(32, self.budget, &self.starts);
        buffer.cpu(t, C);
        let targets = buffer.tree[n..2 * n].to_owned();
        let mut distinct = vec![false; STATES];
        let mut levels = vec![0usize; self.depth + 1];
        for (id, &s) in targets.iter().enumerate() {
            assert!((s as usize) < STATES - 1);
            distinct[s as usize] = true;
            let h = buffer.tree[3 * n + id] + buffer.tree[4 * n + id];
            assert!(h > 0 && h as usize <= levels.len());
            levels[h as usize - 1] += 1;
        }
        let distinct = distinct.iter().filter(|&&b| b).count();
        let mut reached = vec![false; STATES];
        for &(s, _) in &self.starts {
            for &child in &t.table[s as usize * 32..][..32] {
                assert!((child as usize) < STATES - 1);
                reached[child as usize] = true;
            }
        }
        let successors = reached.iter().filter(|&&ok| ok).count();
        println!(
            "layout {name} {n} {distinct} {} {pack_ns} {successors}",
            csv(&levels)
        );
        let convert = |a: Vec<i64>| {
            a.into_iter()
                .map(|v| u32::try_from(v).unwrap())
                .collect::<Vec<_>>()
        };
        let mut decisions = Vec::new();
        let mut prices = vec![0.; STATES];
        let mut seen = vec![false; STATES];
        for repeat in 0..4 {
            let (_, full) = measured(|| {
                for (s, value) in prices.iter_mut().enumerate() {
                    *value = model.value(&self.features, s);
                }
                black_box(&prices);
            });
            assert_eq!(&prices, &t.data[t.edges..]);
            prices.fill(f64::NAN);
            let (_, each) = measured(|| {
                for &s in &targets {
                    let s = s as usize;
                    prices[s] = model.value(&self.features, s);
                }
                black_box(&prices);
            });
            assert!(
                targets
                    .iter()
                    .all(|&s| prices[s as usize] == t.data[t.edges + s as usize])
            );
            prices.fill(f64::NAN);
            let (_, unique) = measured(|| {
                seen.fill(false);
                for &s in &targets {
                    let s = s as usize;
                    if !seen[s] {
                        prices[s] = model.value(&self.features, s);
                        seen[s] = true;
                    }
                }
                black_box(&prices);
            });
            assert!(
                targets.iter().all(
                    |&s| seen[s as usize] && prices[s as usize] == t.data[t.edges + s as usize]
                )
            );
            assert_eq!(seen.iter().filter(|&&x| x).count(), distinct);
            let (online, single) = measured(|| one::online(t, &self.starts, model, &self.features));
            let (step, cached) = measured(|| one::cpu(t, &self.starts));
            assert_eq!(online, step);
            let (v, k) = measured(|| {
                buffer.cpu(t, C);
                actions(&buffer)
            });
            let (a, t16) = measured(|| table.search_actions(&roots, config, 1).unwrap());
            let (c, t4) = measured(|| table.search_actions(&roots, tuned, 1).unwrap());
            let (f, short) = measured(|| flat::cpu(t, &self.starts, self.budget, 4));
            let (g, long) = measured(|| flat::cpu(t, &self.starts, self.budget, 8));
            let result = vec![v, step, convert(a), convert(c), f, g];
            if repeat == 0 {
                decisions = result;
            } else {
                assert_eq!(decisions, result);
            }
            println!(
                "cpu {name} {repeat} {full} {each} {unique} {single} {cached} {k} {t16} {t4} {short} {long}"
            );
        }
        for (i, &(s, key)) in self.starts.iter().enumerate() {
            let root = s as usize;
            let q = &self.map.q[root * 32..][..32];
            let actual = q.iter().map(|v| (32. * v) as i32).collect::<Vec<_>>();
            let estimated = (0..32)
                .map(|a| {
                    let ix = root * 32 + a;
                    t.data[ix] + t.data[t.edges + t.table[ix] as usize]
                })
                .collect::<Vec<_>>();
            let mut labels = decisions.iter().map(|d| d[i]).collect::<Vec<_>>();
            labels.push(self.old[i]);
            let prior = &t.table[t.edges + root * 32..][..32];
            labels.push(
                prior
                    .iter()
                    .position(|v| v == prior.iter().max().unwrap())
                    .unwrap() as u32,
            );
            let out = buffer.output(t, i);
            assert_eq!(labels[0] as usize, out.action);
            println!(
                "row {name} {i} {s} {key} {} {} {} {} {} {} {}",
                csv(&actual),
                csv(&labels),
                csv(&out.counts),
                csv(&out.policy),
                t.data[t.edges + root],
                out.value,
                csv(&estimated)
            );
        }
        Reference { decisions, buffer }
    }
}

fn actions(b: &Buffer) -> Vec<u32> {
    (0..b.lanes)
        .map(|lane| {
            let mut best = 0;
            for j in 1..32 {
                if b.policies[lane + j * b.lanes] > b.policies[lane + best * b.lanes] {
                    best = j;
                }
            }
            best as u32
        })
        .collect()
}

pub struct Reference {
    pub decisions: Vec<Vec<u32>>,
    pub buffer: Buffer,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("trained model");
    let (model, load_ns) = measured(|| Model::read(Path::new(&path)).unwrap());
    #[cfg(not(feature = "cuda"))]
    let _ = load_ns;
    let mode = args.next().unwrap_or_else(|| "cpu".into());
    assert!(args.next().is_none());
    for line in io::stdin().lock().lines() {
        let p = Panel::new(&line.unwrap(), &model, mode != "quick" && mode != "cpu");
        if mode == "cpu" {
            black_box(p.reference(&model));
            continue;
        }
        #[cfg(feature = "cuda")]
        match mode.as_str() {
            "quick" => runner::paired(&p, &model, &p.reference(&model), 1, load_ns),
            "paired" => runner::paired(&p, &model, &p.reference(&model), 16, load_ns),
            name => runner::profile(&p, &model, name),
        }
        #[cfg(not(feature = "cuda"))]
        panic!("CUDA support is required for device experiments");
    }
}
