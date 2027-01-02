//! Compare fixed allocation, two experimental backups, and recursive improvement
//! on one finite transition model. The last state can be an absorbing padding row.

mod kernel;
mod layout;
#[path = "../../width/defaults/method.rs"]
mod method;
#[cfg(test)]
mod tests;

use arbolearn::{
    model::{self, Evaluator, Input, ModelSearch, Prediction, Transition},
    redraw::{self, Method},
    utility::ZeroSum,
};
use layout::{Buffer, Output, Table};
use std::{
    io::{self, BufRead, Write},
    time::Instant,
};

type Handle = (usize, usize);

struct Model<'a> {
    t: &'a Table,
    depth: usize,
    calls: usize,
    padding: usize,
}

impl Model<'_> {
    fn prediction(&self, handle: Handle) -> Prediction<Handle, usize, ZeroSum> {
        let t = self.t;
        let s = handle.0;
        let offset = t.edges + t.width * s;
        Prediction::Decision {
            handle,
            player: t.table[2 * t.edges + s] as u8,
            value: ZeroSum(t.data[t.edges + s]),
            actions: (0..t.width).collect(),
            priors: t.table[offset..offset + t.width]
                .iter()
                .map(|w| *w as f32)
                .collect(),
        }
    }
}

impl Evaluator<Handle, usize, ZeroSum> for Model<'_> {
    fn evaluate(
        &mut self,
        batch: &[&Input<Handle, usize>],
        out: &mut Vec<Transition<Handle, usize, ZeroSum>>,
    ) {
        self.calls += batch.len();
        for input in batch {
            let (s, depth) = input.parent;
            self.depth = self.depth.max(depth + 1);
            self.padding += usize::from(s + 1 == self.t.edges / self.t.width);
            let e = s * self.t.width + input.action;
            out.push(Transition {
                reward: ZeroSum(self.t.data[e]),
                discount: 1.,
                child: self.prediction((self.t.table[e] as usize, depth + 1)),
            });
        }
    }
}

fn search(t: &Table, name: &str, budget: usize, seed: u32) -> (Output, usize) {
    if let Some(c) = name.strip_prefix('K') {
        let mut buf = Buffer::new(t.width, budget, &[(0, seed)]);
        buf.cpu(t, c.parse().unwrap());
        let last = t.edges - t.width;
        let n = budget + 1;
        let padding = buf.tree[2 * n + 1..3 * n]
            .iter()
            .filter(|&&edge| edge as usize >= last)
            .count();
        return (buf.output(t, 0), padding);
    }
    let (rule, alias) = match &name[..1] {
        "W" => (Method::Redraw, format!("T{}", &name[1..])),
        "M" => (Method::Greedy, format!("T{}", &name[1..])),
        _ => (Method::Mean, name.to_owned()),
    };
    redraw::select(rule);
    let (config, plan) = method::plan(&alias, budget as u32, u64::from(seed));
    let mut model = Model {
        t,
        depth: 0,
        calls: 0,
        padding: 0,
    };
    let mut tree = ModelSearch::new(&model.prediction((0, 0)), config).unwrap();
    tree.begin(plan).unwrap();
    model::single(&mut tree, &mut model, 1, || false).unwrap();
    let outcome = tree.outcome();
    assert_eq!(model.calls, budget);
    let mut policy = vec![0.; t.width];
    for (a, p) in outcome.improved_policy() {
        policy[a] = p;
    }
    let counts: Vec<u32> = (0..t.width)
        .map(|a| outcome.action_visits(a).unwrap().0 as u32)
        .collect();
    assert_eq!(counts.iter().sum::<u32>() as usize, budget);
    (
        Output {
            action: outcome.played_action().unwrap(),
            depth: model.depth,
            value: outcome.value().0,
            counts,
            policy,
        },
        model.padding,
    )
}

fn join<T: ToString>(items: &[T]) -> String {
    items
        .iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn main() {
    let mut lines = io::stdin().lock().lines();
    let mut out = io::BufWriter::new(io::stdout().lock());
    while let Some(header) = lines.next() {
        let header = header.unwrap();
        let h: Vec<_> = header.split_ascii_whitespace().collect();
        assert_eq!(h.len(), 6);
        let width = h[1].parse().unwrap();
        let states = h[2].parse().unwrap();
        let budget: usize = h[3].parse().unwrap();
        let seed = h[4].parse().unwrap();
        assert!((1..=4096).contains(&budget));
        let mut t = Table::new(states, width);
        for s in 0..states {
            let line = lines.next().unwrap().unwrap();
            let row = line.split_ascii_whitespace().collect::<Vec<_>>();
            assert_eq!(row.len(), 2 + 3 * width);
            let entries: Vec<_> = row[2..]
                .as_chunks::<3>()
                .0
                .iter()
                .map(|e| {
                    (
                        e[0].parse().unwrap(),
                        e[1].parse().unwrap(),
                        e[2].parse().unwrap(),
                    )
                })
                .collect();
            t.row(
                s,
                row[0].parse().unwrap(),
                row[1].parse().unwrap(),
                &entries,
            );
        }
        for name in h[5].split(',') {
            let start = Instant::now();
            let (r, padding) = search(&t, name, budget, seed);
            let ns = start.elapsed().as_nanos();
            writeln!(
                out,
                "{}\t{name}\t{}\t{budget}\t{}\t{ns}\t{}\t{}\t{}\t{}\t{padding}",
                h[0],
                r.action,
                budget + 1,
                r.depth,
                r.value,
                join(&r.counts),
                join(&r.policy)
            )
            .unwrap();
        }
        out.flush().unwrap();
    }
}
