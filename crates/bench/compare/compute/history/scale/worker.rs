//! Record all decisions and exact returns. No method sees another world's labels.

#[cfg(test)]
mod checks;
#[path = "../sites/dynamics.rs"]
mod dynamics;
mod judge;
mod local;
#[allow(dead_code)]
#[path = "../sites/planner.rs"]
mod planner;
#[allow(dead_code)]
#[path = "../task.rs"]
mod task;

use dynamics::{Law, Policy, Tape};
use judge::Judge;
use std::io::{self, BufRead, Write};
use std::time::Instant;

const ARMS: usize = 8;
type Clock = [u128; 4];

struct Evaluator {
    positions: Judge,
    tables: [dynamics::Table; 42],
    best: [[f64; 6]; 42],
}

fn starts(table: &dynamics::Table, actions: &[usize; 6]) -> [f64; 6] {
    let mut steps = [0.; 8];
    for i in (0..6).rev() {
        let row = table[3 * i + actions[i]];
        let next = 2 * (i / 2 + 1);
        steps[i] = row.r + task::GAMMA * ((1. - row.p) * steps[next] + row.p * steps[next + 1]);
    }
    std::array::from_fn(|i| steps[i])
}

impl Evaluator {
    fn new(law: Law) -> Self {
        let tables = std::array::from_fn(|i| law.rows(dynamics::target(i)).map(|v| v.expected()));
        let best = tables.map(|table| starts(&table, &dynamics::act(&table)));
        Self {
            positions: Judge::new(law),
            tables,
            best,
        }
    }

    fn worst(&self, actions: &Policy) -> (f64, u8) {
        let mut worst = (f64::NEG_INFINITY, 0);
        for (j, row) in actions.iter().enumerate() {
            let values = starts(&self.tables[j], row);
            for (k, v) in values.iter().enumerate() {
                let regret = self.best[j][k] - v;
                assert!(regret.is_finite() && regret >= -1e-10);
                if regret > worst.0 {
                    worst = (regret, (6 * j + k) as u8);
                }
            }
        }
        worst
    }
}

fn pack(policy: &Policy) -> [u8; 63] {
    let mut bytes = [0; 63];
    for (j, &a) in policy.iter().flatten().enumerate() {
        assert!(a < 3);
        bytes[j / 4] |= (a as u8) << (2 * (j % 4));
    }
    bytes
}

fn record(out: &mut Vec<u8>, judge: &Evaluator, clock: &mut Clock, id: usize, policy: &Policy) {
    let now = Instant::now();
    let score = judge.positions.score(policy);
    let (worst, k) = judge.worst(policy);
    clock[2] += 1;
    clock[3] += now.elapsed().as_nanos();
    out.push(id as u8);
    for x in [score.mean, score.peak, score.outer_mean, score.outer_peak] {
        out.extend(x.to_le_bytes());
    }
    out.extend([score.pos as u8, score.outer_pos as u8]);
    out.extend(worst.to_le_bytes());
    out.push(k);
    out.extend(pack(policy));
}

struct Campaign {
    controls: Vec<usize>,
    common: [u128; 4],
    clocks: [[[Clock; ARMS]; 2]; 2],
}

impl Campaign {
    fn job(&mut self, seeds: [u64; 3], ramp: bool, body: &mut Vec<u8>) {
        let [law, seed, order] = seeds;
        let first = Law::new(ramp, law);
        let mut smooth = first;
        smooth.sign = 0.;
        body.clear();
        body.extend(b"SCL1");
        for s in seeds {
            body.extend(s.to_le_bytes());
        }
        let now = Instant::now();
        let tapes = [Tape::new(first, seed, 80), Tape::new(smooth, seed, 80)];
        self.common[0] += now.elapsed().as_nanos();
        let now = Instant::now();
        let counts = [140, 280].map(|b| planner::allocate(&tapes[0], order, b, 7, None).counts);
        self.common[1] += now.elapsed().as_nanos();
        for (world, task) in [first, smooth].into_iter().enumerate() {
            let now = Instant::now();
            let judge = Evaluator::new(task);
            self.common[2] += now.elapsed().as_nanos();
            for (j, b) in [140, 280].into_iter().enumerate() {
                let counts = &counts[j];
                let clocks = &mut self.clocks[world][j];
                body.extend(counts.map(|n| n as u8));
                let now = Instant::now();
                let data = tapes[world].observe(counts);
                self.common[3] += now.elapsed().as_nanos();
                if self.controls.is_empty() {
                    let now = Instant::now();
                    let candidates = local::all(b, counts, &data);
                    clocks[0][0] += 1;
                    clocks[0][1] += now.elapsed().as_nanos();
                    for (id, actions) in candidates.iter().enumerate() {
                        record(body, &judge, &mut clocks[0], id, actions);
                    }
                } else {
                    for (k, clock) in clocks.iter_mut().enumerate() {
                        let id = self.controls[j * ARMS + k];
                        let now = Instant::now();
                        let actions = local::one(id, b, counts, &data);
                        clock[0] += 1;
                        clock[1] += now.elapsed().as_nanos();
                        record(body, &judge, clock, id, &actions);
                    }
                }
            }
        }
    }
}

fn main() -> io::Result<()> {
    let controls: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let development = controls.is_empty();
    assert!(development || controls.len() == 2 * ARMS);
    let mut work = Campaign {
        controls,
        common: [0; 4],
        clocks: [[[[0; 4]; ARMS]; 2]; 2],
    };
    let mut n: usize = 0;
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut body = Vec::new();
    for line in io::stdin().lock().lines() {
        let seeds: [u64; 3] = line?
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        work.job(seeds, n.is_multiple_of(2), &mut body);
        out.write_all(&body)?;
        n += 1;
    }
    assert!(n > 0 && n.is_multiple_of(2));
    out.flush()?;
    let [sample, allocate, judge, retrieve] = work.common;
    eprintln!("{n} {sample} {allocate} {judge} {retrieve}");
    for clocks in work.clocks.iter().flatten() {
        for [fits, time, calls, score] in clocks.iter().take(if development { 1 } else { ARMS }) {
            eprintln!("{fits} {time} {calls} {score}");
        }
    }
    Ok(())
}
