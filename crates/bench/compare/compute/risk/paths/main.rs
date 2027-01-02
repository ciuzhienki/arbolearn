//! Generate paid transition banks or replay frozen banks without resampling.

extern crate self as arbolearn;
#[allow(dead_code)]
mod forward;
mod model;
#[allow(dead_code)]
pub mod rng;
mod score;
#[allow(dead_code)]
mod task;

use model::{Plan, fit, route};
use rng::Rng;
use std::io::{self, BufRead};
use task::{Law, Task};

fn shuffled(n: usize, r: &mut Rng) -> Vec<usize> {
    let mut v = (0..n).collect::<Vec<_>>();
    for i in (1..n).rev() {
        let j = rng::index(r, i + 1);
        v.swap(i, j);
    }
    v
}

fn orders(task: Task, seed: u64) -> [Vec<usize>; 3] {
    let mut r = Rng::new(seed);
    let (n, p) = (task.live(), task.primitives());
    let states = shuffled(n, &mut r);
    let actions = shuffled(p, &mut r);
    let mut spread = Vec::new();
    let mut group = Vec::new();
    for &a in &actions {
        for &s in &states {
            spread.push(s * p + a);
        }
    }
    for &s in &states {
        for &a in &actions {
            group.push(s * p + a);
        }
    }
    [shuffled(n * p, &mut r), spread, group]
}

fn hex(x: &[u8]) -> String {
    x.iter()
        .flat_map(|&b| [b >> 4, b & 15])
        .map(|v| char::from_digit(v.into(), 16).unwrap())
        .collect()
}

fn bank(i: usize, seed: u64) -> String {
    let mut r = Rng::new(seed);
    let law = match i % 5 {
        3 => Law {
            task: Task::Bridge,
            level: 0.02 + 0.10 * r.open01(),
        },
        4 => Law::draw(3, &mut r),
        b => Law::draw(b, &mut r),
    };
    let mut bytes = Vec::new();
    for s in 0..law.task.live() {
        for a in 0..law.task.primitives() {
            for _ in 0..8 {
                let step = law.sample(s, a, &mut r);
                bytes.push(step.dest as u8 + 64 * u8::from(step.fell));
            }
        }
    }
    format!("{i} {} {}", law.level, hex(&bytes))
}

fn diagnose(law: &Law, policy: &[usize]) -> [u8; 3] {
    let n = law.task.live();
    let mut graph = vec![0; n];
    for (s, &a) in policy.iter().enumerate() {
        assert!(a < law.task.primitives());
        for (step, p) in law.edges(s, a) {
            if p > 0. {
                graph[s] |= 1u64 << step.dest;
            }
        }
    }
    let reset = law.task.reset();
    let mut seen = 1 << reset;
    loop {
        let before = seen;
        for (s, &edges) in graph.iter().enumerate() {
            if seen & (1 << s) != 0 {
                seen |= edges;
            }
        }
        if seen == before {
            break;
        }
    }
    [
        seen & (1 << n) == 0,
        seen & !route(&graph) != 0,
        graph[reset] == 1 << reset,
    ]
    .map(u8::from)
}

fn report(law: &Law, cap: usize, label: &str, order: usize, x: &Plan, policy: &[usize]) {
    let [none, trap, lock] = diagnose(law, policy);
    let y = score::evaluate(law, policy);
    let actions: Vec<_> = policy.iter().map(|&v| v as u8).collect();
    let z = forward::forward(law.task == Task::Cliff, law.level, &actions);
    for (&a, b) in y.iter().zip(z) {
        assert!((a - b).abs() < 1e-8);
    }
    let digits: String = actions.iter().map(|a| char::from(b'0' + a)).collect();
    let calls = 2 * law.task.live() * law.task.primitives() + x.trace.len();
    println!(
        "{cap} {label} {order} {calls} {} {} {} {} .{} {digits} {none} {trap} {lock} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
        x.missing,
        x.scans,
        x.edits,
        x.solves,
        hex(&x.trace),
        y[0],
        y[1],
        y[2],
        y[3],
        y[4],
        y[5]
    );
}

fn measure(i: usize, seed: u64, line: &str, config: &str) {
    let row: Vec<_> = line.split_whitespace().collect();
    assert_eq!(i, row[0].parse().unwrap());
    let task = if i % 5 < 2 { Task::Cliff } else { Task::Bridge };
    let law = Law {
        task,
        level: row[1].parse().unwrap(),
    };
    let bank: Vec<_> = (0..row[2].len())
        .step_by(2)
        .map(|k| u8::from_str_radix(&row[2][k..k + 2], 16).unwrap())
        .collect();
    let k = task.live() * task.primitives();
    assert_eq!(bank.len(), 8 * k);
    let o = orders(task, seed);
    let fit_order = |order: usize, extra, directed, ssp| {
        fit(
            task.primitives(),
            &o[order],
            extra,
            directed,
            ssp,
            |s, t| bank[8 * s + t],
        )
    };
    println!("{line}");
    for (j, cap) in [4, 2].into_iter().enumerate() {
        let extra = Some(k.div_ceil(cap));
        if config == "select" {
            for order in 0..3 {
                let x = fit_order(order, extra, false, false);
                report(&law, cap, "U", order, &x, &x.repaired);
            }
            continue;
        }
        let order = usize::from(config.as_bytes()[j] - b'0');
        let r = fit_order(0, extra, false, false);
        report(&law, cap, "R", 0, &r, &r.repaired);
        for (label, raw, ssp) in [("U", "RawU", "SU"), ("A", "RawA", "SA")] {
            let x = fit_order(order, extra, label == "A", true);
            report(&law, cap, label, order, &x, &x.repaired);
            report(&law, cap, raw, order, &x, &x.raw);
            report(&law, cap, ssp, order, &x, &x.shortest);
        }
        if cap == 2 {
            for (label, count) in [("B", Some(0)), ("StopU", None), ("StopA", None)] {
                let x = fit_order(order, count, label == "StopA", false);
                report(&law, 0, label, order, &x, &x.repaired);
            }
        }
    }
}

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let seed: u64 = args[1].parse().unwrap();
    let count: usize = args[2].parse().unwrap();
    let mut input = io::stdin().lock().lines();
    for i in 0..count * 5 {
        let key = seed ^ ((i as u64) << 1);
        let line = if args[4] == "generate" {
            bank(i, key)
        } else {
            input.next().unwrap().unwrap()
        };
        measure(i, key ^ 1, &line, &args[3]);
    }
}
