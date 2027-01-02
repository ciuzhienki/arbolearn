//! Fresh action sets for a common student. Only the scorer sees the multiplier.

use arbolearn::rng::Rng;
use std::collections::BTreeMap;

pub const D: usize = 8;
pub type Feature = [f64; D];
const HIGH: u64 = 45_605_201;
const LOW: u64 = 6_171_993;

pub struct Menu {
    pub count: Vec<u64>,
    pub p: Vec<f64>,
    pub features: Vec<Feature>,
    pub low: u64,
    pub high: u64,
    pub seed: u64,
}

pub struct Query {
    pub menu: Menu,
    pub teacher: Vec<u64>,
    pub truth: Vec<f64>,
    pub ids: Vec<usize>,
}

pub fn dot(a: &Feature, b: &Feature) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn normalize(mut v: Vec<f64>) -> Vec<f64> {
    let total = v.iter().sum::<f64>();
    assert!(total > 0. && total.is_finite());
    for x in &mut v {
        *x /= total;
    }
    v
}

impl Menu {
    pub fn student(&self, theta: &Feature) -> Vec<f64> {
        let mut logits: Vec<_> = self.features.iter().map(|f| dot(theta, f)).collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (z, p) in logits.iter_mut().zip(&self.p) {
            *z = (*z - max).exp() * p;
        }
        normalize(logits)
    }
}

impl Query {
    fn new(
        rows: Vec<(u64, Feature, u64)>,
        low: u64,
        high: u64,
        rng: &mut Rng,
        ids: Vec<usize>,
    ) -> Self {
        let mut count = vec![];
        let mut features = vec![];
        let mut teacher = vec![];
        for (w, x, m) in rows {
            assert!(w > 0 && (low..=high).contains(&m));
            assert!(x.iter().all(|value| value.abs() <= 1.));
            count.push(w);
            features.push(x);
            teacher.push(m);
        }
        let p = normalize(count.iter().map(|&x| x as f64).collect());
        let truth = normalize(
            count
                .iter()
                .zip(&teacher)
                .map(|(&w, &m)| w as f64 * m as f64)
                .collect(),
        );
        Self {
            menu: Menu {
                count,
                p,
                features,
                low,
                high,
                seed: rng.next_u64(),
            },
            teacher,
            truth,
            ids,
        }
    }
}

fn signed(rng: &mut Rng) -> f64 {
    2. * rng.open01() - 1.
}

fn multiplier(score: f64) -> u64 {
    assert!(score.abs() <= 1.);
    ((1 << 24) as f64 * score.exp()).round_ties_even() as u64
}

fn preferences(rng: &mut Rng) -> Feature {
    let mut f: Feature = std::array::from_fn(|_| signed(rng));
    let sum: f64 = f.iter().map(|x| x.abs()).sum();
    f.iter_mut().for_each(|x| *x /= sum);
    f
}

fn choice(case: &str, w: &Feature, drift: f64, rng: &mut Rng) -> Query {
    let (n, span, skew, exact) = match case {
        "flat" => (256, 0.019, false, true),
        "choice" => (128, 0.95, false, true),
        "shift" => (128, 0.95, false, false),
        "skew" => (128, 1., true, false),
        "small" => (16, 0.20, false, false),
        _ => panic!("unknown case"),
    };
    let mut rows = Vec::with_capacity(n);
    let low = match case {
        "small" => 26_000_000,
        "skew" => 1_500_000,
        _ => LOW,
    };
    for i in 0..n {
        let f = std::array::from_fn(|_| signed(rng));
        let count = if skew {
            (200_000. / ((i + 1) as f64).powf(1.4)).round() as u64
        } else if case == "flat" {
            1
        } else {
            (100. * (1.4 * f[0] - f[1]).exp()).round() as u64
        };
        let linear = dot(w, &f) * drift;
        let score = if exact {
            linear
        } else {
            0.62 * linear + 0.25 * f[2] * f[3] + 0.13 * signed(rng)
        };
        let m = if case == "small" {
            (37_000_000. * (span * score).exp()).round_ties_even() as u64
        } else if skew {
            (8_000_000. * (1.55 * score).exp()).round_ties_even() as u64
        } else {
            multiplier(span * score)
        };
        if case == "flat" {
            assert!((16_445_005..=17_116_138).contains(&m));
        }
        rows.push((count, f, m));
    }
    Query::new(rows, low, HIGH, rng, vec![])
}

// Charge levels are normalized to one unit. A positive rate sells stored
// energy, a negative one purchases energy. The final carry pays a salvage value.
fn trade(change: f64, price: f64) -> f64 {
    price
        * if change >= 0. {
            0.9 * change
        } else {
            change / 0.9
        }
}

fn storage(rng: &mut Rng) -> Query {
    let start = rng.open01();
    let now = 1.5 + signed(rng);
    let future = 1.5 + 0.6 * signed(rng);
    let salvage = 0.9 + 0.7 * signed(rng);
    let leak = 0.12 * rng.open01();
    let mut rows = Vec::new();
    for j in 0..41 {
        let target = j as f64 / 40.;
        let change = start - target;
        let features = [
            target,
            target * target,
            change.abs(),
            change * now / 2.5,
            target * future / 2.1,
            target * salvage / 1.6,
            target * leak / 0.12,
            (2. * target - 1.).abs(),
        ];
        let count = (1024. * (-3. * change.abs()).exp()).round() as u64;
        // A scenario-specific one-step maximization with a ramp constraint.
        let mut value = trade(change, now) - start * now;
        for (prob, shock) in [(0.2, -0.75), (0.6, 0.), (0.2, 0.75)] {
            let held = target * (1. - leak);
            let mut best = f64::NEG_INFINITY;
            for k in 0..41 {
                let next = k as f64 / 40.;
                if (held - next).abs() <= 0.4 {
                    let q = trade(held - next, future + shock) + 0.95 * salvage * next;
                    best = best.max(q);
                }
            }
            value += prob * 0.95 * best;
        }
        rows.push((count, features, multiplier(value.tanh())));
    }
    Query::new(rows, LOW, HIGH, rng, vec![])
}

type Reading = (usize, [f64; 6]);

pub struct Airfoil {
    groups: Vec<Vec<Reading>>,
}

impl Airfoil {
    pub fn load(file: &str) -> Self {
        let raw = std::fs::read_to_string(file).unwrap();
        let mut groups = BTreeMap::new();
        for (id, line) in raw.lines().enumerate() {
            let row: [f64; 6] = line
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let key: [u64; 4] = std::array::from_fn(|j| row[j + 1].to_bits());
            groups.entry(key).or_insert_with(Vec::new).push((id, row));
        }
        assert_eq!(groups.len(), 106);
        let mut groups: Vec<_> = groups.into_values().collect();
        Rng::new(4670).shuffle(&mut groups);
        Self { groups }
    }

    fn split(&self, panel: usize, rng: &mut Rng) -> (Vec<Reading>, Vec<Reading>) {
        let mut subset: Vec<_> = self.groups.iter().skip(panel).step_by(4).collect();
        rng.shuffle(&mut subset);
        let (test, train) = subset.split_at(8);
        let pool = |groups: &[&Vec<Reading>]| {
            groups
                .iter()
                .copied()
                .flatten()
                .copied()
                .collect::<Vec<_>>()
        };
        (pool(train), pool(test))
    }
}

fn airfoil(pool: &[Reading], rng: &mut Rng) -> Query {
    let mut candidates: Vec<_> = (0..pool.len()).collect();
    rng.shuffle(&mut candidates);
    let mut ids = vec![];
    let mut rows = vec![];
    let focus = signed(rng);
    for &i in &candidates[..32] {
        let (id, [hz, angle, chord, velocity, thickness, db]) = pool[i];
        ids.push(id);
        let freq = (hz / 2000.).ln() / 3.;
        let diff = ((freq - focus) / 2.).abs();
        let speed = velocity / 72.;
        let features = [
            freq,
            angle / 23.,
            chord / 0.31,
            speed,
            thickness / 0.06,
            freq * freq,
            freq * speed,
            diff,
        ];
        let count = (1024. * (-3. * diff).exp()).round() as u64;
        let score = ((125. - db) / 10.).tanh();
        rows.push((count, features, multiplier(score)));
    }
    Query::new(rows, LOW, HIGH, rng, ids)
}

pub struct World {
    pub train: Vec<Query>,
    pub test: Vec<Query>,
}

impl World {
    pub fn new(case: &str, seed: u64, air: Option<&Airfoil>, panel: usize, steps: usize) -> Self {
        let mut rng = Rng::new(seed);
        let w = preferences(&mut rng);
        let data = air.map(|a| a.split(panel, &mut rng));
        let mut sample = |test: bool, index: usize| {
            let drift = if case == "shift" && !test && index < steps / 2 {
                -1.
            } else {
                1.
            };
            match case {
                "storage" => storage(&mut rng),
                "airfoil" => {
                    let (train, eval) = data.as_ref().unwrap();
                    airfoil(if test { eval } else { train }, &mut rng)
                }
                _ => choice(case, &w, drift, &mut rng),
            }
        };
        let test = (0..64).map(|i| sample(true, i)).collect();
        let train = (0..steps).map(|i| sample(false, i)).collect();
        Self { train, test }
    }
}
