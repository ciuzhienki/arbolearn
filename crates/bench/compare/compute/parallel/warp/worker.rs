//! Compare backward passes on identical trees, resident inputs, and predictions.

mod algebra;
#[path = "../waves/bounds.rs"]
mod bounds;
#[cfg(feature = "cuda")]
mod device;
#[cfg(feature = "cuda")]
mod finish;
#[path = "../segments/kernel.rs"]
mod kernel;
#[path = "../segments/layout.rs"]
pub mod layout;
#[path = "../neural/model.rs"]
pub mod model;
#[cfg(feature = "cuda")]
#[path = "../neural/device_kernel.rs"]
mod original;
mod simulate;
mod stage;
#[cfg(feature = "cuda")]
mod timing;
#[path = "../waves/world.rs"]
pub mod world;

use arbolearn::rng::Rng;
use layout::Buffer;
use model::{Model, STATES};
use std::{
    io::{self, BufRead},
    path::Path,
};

const C: f64 = 0.25;

fn csv<T: ToString>(v: &[T]) -> String {
    v.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

pub fn max_diff<'a>(a: impl Iterator<Item = &'a f64>, b: impl Iterator<Item = &'a f64>) -> f64 {
    a.zip(b).fold(0., |err, (x, y)| {
        let delta = (x - y).abs();
        assert!(delta.is_finite());
        err.max(delta)
    })
}

pub struct Panel {
    key: String,
    budget: usize,
    height: usize,
    map: world::World,
    starts: Vec<(u32, u32)>,
    features: Option<Vec<f32>>,
    reference: Buffer,
}

impl Panel {
    fn read(line: &str, model: &Model, formal: bool) -> Self {
        let f = line.split_ascii_whitespace().collect::<Vec<_>>();
        assert_eq!(f.len(), 6);
        let key = f[0].to_owned();
        let w = f[1].parse().unwrap();
        let b = f[2].parse().unwrap();
        let lanes: usize = f[3].parse().unwrap();
        let seed: u32 = f[4].parse().unwrap();
        let mode = f[5];
        assert!(matches!(w, 4 | 32) && matches!(b, 32 | 128) && matches!(lanes, 1 | 64 | 1024));
        assert!(mode == "local" || (mode == "net" && w == 32));
        if formal {
            assert_eq!(seed >> 24, 0x75);
        }
        let mut map = world::build(w, seed);
        let mut rng = Rng::new(u64::from(seed) + 0xa03218b300000000);
        let mut ids = (0..map.roots as u32).collect::<Vec<_>>();
        let starts = (0..lanes)
            .map(|_| {
                let pos = rng.index(ids.len()).unwrap();
                (ids.swap_remove(pos), rng.next_u64() as u32)
            })
            .collect::<Vec<_>>();
        let t = &mut map.table;
        let features = (mode == "net").then(|| {
            let x = model::features(seed);
            assert_eq!(t.edges, STATES * 32);
            for s in 0..STATES {
                t.data[t.edges + s] = model.value(&x, s);
            }
            x
        });
        let height = bounds::height(t, b);
        let mut reference = Buffer::new(w, b, &starts);
        reference.cpu(t, C);
        let n = (b + 1) * lanes;
        let mut levels = vec![0usize; height + 1];
        let mut reached = vec![false; t.edges / w];
        for i in 0..n {
            let state = reference.tree[n + i] as usize;
            if mode == "net" {
                assert!(state < STATES - 1);
            }
            reached[state] = true;
            let tag = reference.tree[3 * n + i] + reference.tree[4 * n + i];
            levels[tag as usize - 1] += 1;
        }
        let unique = reached.into_iter().filter(|&x| x).count();
        println!(
            "setup {key} {w} {b} {lanes} {seed} {mode} {height} {unique} {}",
            csv(&levels)
        );
        Self {
            key,
            budget: b,
            height,
            map,
            starts,
            features,
            reference,
        }
    }

    fn check(&self) {
        let t = &self.map.table;
        let mut temp = Buffer::new(t.width, self.budget, &self.starts);
        temp.tree.copy_from_slice(&self.reference.tree);
        let n = temp.tree.len() / 5;
        assert!(self.height <= self.budget);
        assert!(self.features.is_none() || t.width == 32);
        for variant in 0..=2 {
            if variant == 1 && t.width == 4 {
                continue;
            }
            simulate::replay(t, &mut temp, C, variant);
            let a = max_diff(temp.values[..n].iter(), self.reference.values[..n].iter());
            let b = max_diff(temp.policies.iter(), self.reference.policies.iter());
            if variant == 0 {
                assert_eq!(a.max(b), 0.);
            }
            assert!(a.max(b) <= 1e-9, "host discrepancy: {a} {b}");
        }
        for (lane, &(s, k)) in self.starts.iter().enumerate() {
            let begin = s as usize * t.width;
            let q = self.map.q[begin..begin + t.width]
                .iter()
                .map(|v| (32. * v) as i32)
                .collect::<Vec<_>>();
            let out = self.reference.output(t, lane);
            println!(
                "row {} {lane} {s} {k} {} {} {} {} {}",
                self.key,
                csv(&q),
                out.action,
                csv(&out.counts),
                csv(&out.policy),
                out.value
            );
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let model = Model::read(Path::new(&args.next().expect("weight file"))).unwrap();
    let mode = args.next().expect("mode");
    assert!(args.next().is_none());
    let mut seen = std::collections::BTreeSet::new();
    for line in io::stdin().lock().lines() {
        let p = Panel::read(
            &line.unwrap(),
            &model,
            !matches!(mode.as_str(), "quick" | "cpu"),
        );
        assert!(seen.insert(p.key.clone()));
        match mode.as_str() {
            "cpu" => p.check(),
            #[cfg(feature = "cuda")]
            "quick" | "paired" => {
                p.check();
                timing::paired(&p, &model, if mode == "quick" { 1 } else { 16 });
            }
            #[cfg(feature = "cuda")]
            s @ ("g" | "s" | "a" | "w") => timing::sustain(&p, &model, s),
            _ => panic!("unsupported mode"),
        }
    }
    assert!(!seen.is_empty());
}
