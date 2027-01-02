//! Trace the two CPU search APIs on the disagreement set. No GPU or patched kernels.

#[path = "../waves/adapter.rs"]
mod adapter;
#[path = "../waves/fixed.rs"]
mod fixed;
#[allow(dead_code)]
#[path = "../segments/kernel.rs"]
mod kernel;
#[allow(dead_code)]
#[path = "../segments/layout.rs"]
mod layout;
#[path = "../../width/defaults/method.rs"]
mod method;
#[allow(dead_code)]
#[path = "../waves/world.rs"]
mod world;

use arbolearn::{
    model::{self, Evaluator, Input, ModelSearch},
    utility::ZeroSum,
};
use arbolearn_device as device;
use layout::Table;
use std::io::{self, BufRead};

// State row and one-based expansion number. Zero denotes the initial prediction.
type Handle = (usize, usize);
type Prediction = model::Prediction<Handle, usize, ZeroSum>;
type Transition = model::Transition<Handle, usize, ZeroSum>;

struct Trace<'a> {
    table: &'a Table,
    expansions: Vec<(usize, usize)>,
}

impl Trace<'_> {
    fn step(&mut self, (s, parent): Handle, a: usize) -> (Handle, f64) {
        self.expansions.push((parent, a));
        let e = s * self.table.width + a;
        (
            (self.table.table[e] as usize, self.expansions.len()),
            self.table.data[e],
        )
    }

    fn predict(&self, h: Handle) -> Prediction {
        let t = self.table;
        let start = t.edges + t.width * h.0;
        Prediction::Decision {
            handle: h,
            player: t.table[2 * t.edges + h.0] as u8,
            value: ZeroSum(t.data[t.edges + h.0]),
            actions: (0..t.width).collect(),
            priors: t.table[start..start + t.width]
                .iter()
                .map(|p| *p as f32)
                .collect(),
        }
    }

    fn vector(&self, q: f64) -> Vec<f64> {
        if self.table.width == 4 {
            vec![q, -q]
        } else {
            vec![q]
        }
    }

    fn batch(&self, state: Handle) -> device::Prediction<Handle> {
        let Prediction::Decision {
            player,
            value,
            priors,
            ..
        } = self.predict(state)
        else {
            unreachable!()
        };
        device::Prediction {
            state,
            player: player.into(),
            chance: false,
            value: self.vector(value.0),
            priors: priors.into_iter().map(|w| Some(w.into())).collect(),
        }
    }

    fn report(&mut self, budget: usize) {
        assert_eq!(self.expansions.len(), budget);
        for (parent, a) in self.expansions.drain(..) {
            print!(" {parent}.{a}");
        }
    }
}

impl Evaluator<Handle, usize, ZeroSum> for Trace<'_> {
    fn evaluate(&mut self, batch: &[&Input<Handle, usize>], out: &mut Vec<Transition>) {
        for input in batch {
            let (state, r) = self.step(input.parent, input.action);
            out.push(Transition {
                reward: ZeroSum(r),
                discount: 1.,
                child: self.predict(state),
            });
        }
    }
}

fn compare(t: &Table, start: usize, key: u32, name: &str, budget: usize) {
    let root = (start, 0);
    let mut trace = Trace {
        table: t,
        expansions: vec![],
    };
    let (roots, mut cfg) = adapter::plan(&[(start as u32, key)], budget);
    if name != "T16" {
        let (control, fixed) = fixed::selected(t.width, cfg);
        assert_eq!(control, name);
        cfg = fixed;
    }
    let packed = adapter::pack(t).search(&roots, cfg).unwrap();
    let model = device::BatchedModel::new(vec![trace.batch(root)]).unwrap();
    let outcomes = model
        .search(&[device::Root::new(0)], cfg, |batch, out| {
            for input in batch {
                let (state, r) = trace.step(*input.state, input.action);
                out.push(device::Transition {
                    reward: trace.vector(r),
                    discount: 1.,
                    child: trace.batch(state),
                });
            }
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(outcomes, packed);
    let first = &packed[0];
    print!("{}", first.action.unwrap());
    trace.report(budget);

    let (config, plan) = method::plan(name, budget as u32, key.into());
    let mut tree = ModelSearch::new(&trace.predict(root), config).unwrap();
    tree.begin(plan).unwrap();
    model::single(&mut tree, &mut trace, 1, || false).unwrap();
    let result = tree.outcome();
    print!(" {}", result.played_action().unwrap());
    trace.report(budget);
    let mut gap = 0.0_f64;
    for edge in result.root_node().edges() {
        if let Some(q) = edge.value() {
            gap = gap.max((first.qvalues[edge.action][0] - q.0).abs());
        }
    }
    println!(" {gap:e}");
}

fn main() {
    let mut t = Table::new(4, 2);
    t.row(0, 0, 0., &[(1, 1, 0.), (1, 2, 0.)]);
    t.row(1, 0, -1., &[(1, 3, 1.); 2]);
    t.row(2, 0, 1., &[(1, 3, 0.); 2]);
    t.row(3, 0, 0., &[(1, 3, 0.); 2]);
    compare(&t, 0, 0, "T16", 6);

    for line in io::stdin().lock().lines().map(Result::unwrap) {
        let fields: Vec<_> = line.split_whitespace().collect();
        let n = |i: usize| fields[i].parse::<u32>().unwrap();
        let t = world::build(n(0) as usize, n(2)).table;
        compare(&t, n(3) as usize, n(4), fields[5], n(1) as usize);
    }
}
