//! Use the same four-action sample and paths as the scalar particle tree.

#[path = "../../width/defaults/method.rs"]
mod method;

use arbolearn::{
    model::{self, Evaluator, Input, ModelSearch, Prediction, Transition},
    redraw::{self, Method},
    utility::ZeroSum,
};
use std::{
    io::{self, BufRead, Write},
    time::Instant,
};

const GOLD: u64 = 0x9e37_79b9_7f4a_7c15;

fn mix(k: u64) -> u64 {
    let a = k.wrapping_add(GOLD);
    let b = (a ^ (a >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let c = (b ^ (b >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    c ^ (c >> 31)
}

fn edge(key: u64, arm: usize) -> u64 {
    mix(key ^ GOLD.wrapping_mul(arm as u64 + 1))
}

fn uniform(key: u64) -> f64 {
    ((mix(key) >> 12) as f64 + 0.5) / ((1u64 << 52) as f64)
}

fn normal(key: u64) -> f64 {
    (-2. * uniform(key).ln()).sqrt() * (std::f64::consts::TAU * uniform(key ^ GOLD)).cos()
}

#[derive(Clone, Copy)]
struct Handle {
    key: u64,
    depth: usize,
    x: f64,
    y: f64,
}

struct World {
    a: f64,
    b: f64,
    delay: bool,
    prior: bool,
    critic: bool,
    noisy: bool,
}

#[derive(Clone, Copy)]
struct Row {
    state: Handle,
    actions: [f64; 4],
}

struct Model<'a> {
    world: &'a World,
    calls: usize,
    predictions: usize,
    depth: usize,
    lengths: usize,
    menu: [f64; 4],
    first: Option<(usize, f64, f64, f64, f64)>,
}

impl Model<'_> {
    fn predict(&mut self, state: Handle) -> Prediction<Row, usize, ZeroSum> {
        self.predictions += 1;
        let Handle { key, x, y, .. } = state;
        let mu = if self.world.prior { -0.4 * x } else { 0. };
        let actions = std::array::from_fn(|i| mu + 0.5 * normal(edge(key, i) ^ 0x1324_632d));
        if state.depth == 0 {
            self.menu = actions;
        }
        let value = if self.world.critic {
            -(x * x + y * y) / 16.
        } else {
            0.
        };
        Prediction::Decision {
            handle: Row { state, actions },
            player: 0,
            value: ZeroSum(value),
            actions: vec![0, 1, 2, 3],
            priors: vec![1.; 4],
        }
    }
}

impl Evaluator<Row, usize, ZeroSum> for Model<'_> {
    fn evaluate(
        &mut self,
        batch: &[&Input<Row, usize>],
        out: &mut Vec<Transition<Row, usize, ZeroSum>>,
    ) {
        for input in batch {
            self.calls += 1;
            let w = self.world;
            let s = input.parent.state;
            let arm = input.action;
            let u = input.parent.actions[arm];
            let key = edge(s.key, arm);
            let noise = if w.noisy {
                0.25 * normal(key ^ 0xfd82_3416)
            } else {
                0.
            };
            let x = w.a * s.x + if w.delay { s.y } else { w.b * u } + noise;
            let y = if w.delay { w.b * u } else { 0. };
            let reward = -(s.x * s.x + 0.25 * u * u) / 32.;
            if self.calls == 1 {
                self.first = Some((arm, u, x, y, reward));
            }
            let depth = s.depth + 1;
            self.depth = self.depth.max(depth);
            self.lengths += depth;
            out.push(Transition {
                reward: ZeroSum(reward),
                discount: 0.875,
                child: self.predict(Handle { key, x, y, depth }),
            });
        }
    }
}

fn run(w: &World, start: Handle, name: &str, budget: usize, out: &mut impl Write) {
    let clock = Instant::now();
    let (rule, alias) = match &name[..1] {
        "W" => (Method::Redraw, format!("T{}", &name[1..])),
        "M" => (Method::Greedy, format!("T{}", &name[1..])),
        _ => (Method::Mean, name.to_owned()),
    };
    redraw::select(rule);
    let (config, plan) = method::plan(&alias, budget as u32, start.key);
    let mut model = Model {
        world: w,
        calls: 0,
        predictions: 0,
        depth: 0,
        lengths: 0,
        menu: [0.; 4],
        first: None,
    };
    let mut tree = ModelSearch::new(&model.predict(start), config).unwrap();
    tree.begin(plan).unwrap();
    model::single(&mut tree, &mut model, 1, || false).unwrap();
    let outcome = tree.outcome();
    let action = outcome.played_action().unwrap();
    let ns = clock.elapsed().as_nanos();
    let counts = [0, 1, 2, 3].map(|a| outcome.action_visits(a).unwrap().0);
    assert_eq!(counts.iter().sum::<u64>(), budget as u64);
    assert_eq!((model.calls, model.predictions), (budget, budget + 1));
    assert!(counts[action] > 0);
    let [m, n, o, p] = counts;
    let [i, j, k, l] = model.menu;
    let (a, u, x, y, reward) = model.first.unwrap();
    writeln!(
        out,
        "{name} {action} {} {} {} {} {ns} {m} {n} {o} {p} {i} {j} {k} {l} {a} {u} {x} {y} {reward}",
        model.calls, model.predictions, model.depth, model.lengths
    )
    .unwrap();
}

fn main() {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let f: Vec<_> = line.split_whitespace().collect();
        let start = Handle {
            key: f[0].parse().unwrap(),
            x: f[3].parse().unwrap(),
            y: f[4].parse().unwrap(),
            depth: 0,
        };
        let w = World {
            a: f[1].parse().unwrap(),
            b: f[2].parse().unwrap(),
            delay: f[5] == "1",
            prior: f[6] == "1",
            critic: f[7] == "1",
            noisy: f[8] == "1",
        };
        for &name in &f[10..] {
            run(&w, start, name, f[9].parse().unwrap(), &mut out);
        }
        out.flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream() {
        assert_eq!(mix(0), 0xe220_a839_7b1d_cdaf);
        assert!(uniform(0) > 0.);
        assert!(uniform(u64::MAX) < 1.);
    }
}
