//! Branch from the training prefix before consuming any reserved observations.
// usage: worker TRAINING RESERVED INITIAL LAYOUT TASK BLIND AUDIT N1 T1 N2 T2

#[allow(dead_code)]
#[path = "../average.rs"]
mod average;
#[allow(dead_code)]
#[path = "../learn.rs"]
mod learn;
#[path = "../loss.rs"]
mod loss;
#[path = "../regions/task.rs"]
mod task;

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use std::io::{self, Write};
use std::time::Instant;
use task::{GAMMA, Sample, TEST, TRAIN, midpoint};

const RULES: [Rule; 7] = [
    Rule::Uniform,
    Rule::Ema(0.25),
    Rule::Ema(0.5),
    Rule::Swa(2),
    Rule::Swa(3),
    Rule::Swa(5),
    Rule::Swa(7),
];
type Batch = [[Sample; 3]; TRAIN];
type Table = [(f64, u16); 90];
type Policy = [u8; TRAIN];

fn timed<T>(ns: &mut u128, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let value = f();
    *ns += start.elapsed().as_nanos();
    value
}

fn accumulate(data: &mut Table, batch: &Batch) {
    for ((sum, n), v) in data.iter_mut().zip(batch.iter().flatten()) {
        *sum += v.reward;
        *n += v.next.map_or(0, |i| (i % 2) as u16);
    }
}

fn backup(data: &Table, n: usize, i: usize, v: &[f64; TRAIN]) -> f64 {
    let (sum, count) = data[i];
    let mut q = sum / n as f64;
    if i % 18 < 12 {
        let j = i / 6 * 2 + 2;
        let p = f64::from(count) / n as f64;
        q += GAMMA * ((1. - p) * v[j] + p * v[j + 1]);
    }
    q
}

fn rank(policies: &[Policy; 7], data: &Table, n: usize, anchor: usize) -> (u8, [f64; 7]) {
    let values = policies.each_ref().map(|pi| {
        let mut v = [0.; TRAIN];
        for i in (0..TRAIN).rev() {
            v[i] = backup(data, n, i * 3 + pi[i] as usize, &v);
        }
        v.iter().sum::<f64>() / TRAIN as f64
    });
    let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let winner = std::iter::once(anchor)
        .chain(0..7)
        .find(|&j| best - values[j] <= 1e-10)
        .unwrap();
    (winner as u8, values)
}

fn greedy<T: PartialOrd>(q: [T; 3]) -> u8 {
    (1..3).fold(0, |a, b| if q[b] > q[a] { b } else { a }) as u8
}

fn tables(xs: [f64; 5], data: &Table, n: usize, offset: usize, ns: &mut [u128], out: &mut Vec<u8>) {
    let q = timed(&mut ns[0], || {
        let mut v = [f64::NEG_INFINITY; TRAIN];
        let mut q = [0.; 90];
        for i in (0..90).rev() {
            q[i] = backup(data, n, i, &v);
            v[i / 3] = v[i / 3].max(q[i]);
        }
        q
    });
    let coeffs: [[f64; 3]; 18] = timed(&mut ns[1], || {
        // Regress in an orthogonal basis before converting back to powers of x.
        let dot = |a: [f64; 5], b: [f64; 5]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mean = dot(xs, [1.; 5]) / 5.;
        let second = dot(xs, xs) / 5.;
        let u = xs.map(|x| x - mean);
        let slope = dot(u, xs.map(|x| x * x)) / dot(u, u);
        let w = xs.map(|x| x * x - second - slope * (x - mean));
        std::array::from_fn(|j| {
            let y = std::array::from_fn(|i| q[18 * i + j]);
            let a = dot(w, y) / dot(w, w);
            let b = dot(u, y) / dot(u, u) - slope * a;
            [dot(y, [1.; 5]) / 5. - mean * b - second * a, b, a]
        })
    });
    let mut actions = [[0u8; TEST]; 2];
    for k in 0..2 {
        let method = (k + offset) % 2;
        actions[method] = timed(&mut ns[2 + method], || {
            let left = if xs[1] == 0.25 { 18 } else { 36 };
            std::array::from_fn(|i| {
                let x = midpoint(i);
                greedy(std::array::from_fn(|a| {
                    let j = i % 6 * 3 + a;
                    if method == 0 {
                        let p = 2. * (x - 0.25);
                        (1. - p) * q[left + j] + p * q[left + j + 18]
                    } else {
                        let [c, b, a] = coeffs[j];
                        c + x * (b + a * x)
                    }
                }))
            })
        });
    }
    out.extend(actions.into_iter().flatten());
}

struct History {
    end: usize,
    means: [Average; 7],
    checkpoints: Vec<Model>,
    times: [u128; 15],
}

impl History {
    fn new(end: usize) -> Self {
        Self {
            end,
            means: RULES.map(|r| Average::new(r, 9)),
            checkpoints: Vec::new(),
            times: [0; 15],
        }
    }

    fn observe(&mut self, i: usize, online: &Model, audit: bool) {
        if i < self.end / 3 || i > self.end || !i.is_multiple_of(self.end / 12) {
            return;
        }
        for (j, avg) in self.means.iter_mut().enumerate() {
            timed(&mut self.times[j], || avg.push(online, &[])).unwrap();
        }
        if audit {
            self.checkpoints.push(*online);
        }
    }

    fn emit(&mut self, blind: bool, offset: usize, out: &mut Vec<u8>) -> [Policy; 7] {
        let models: [&Model; 7] = self
            .means
            .each_ref()
            .map(|m| m.weights().unwrap().try_into().unwrap());
        let mut ties = [0u8; 7];
        let train = timed(&mut self.times[7], || {
            std::array::from_fn(|j| {
                std::array::from_fn(|i| {
                    let q = scores(models[j], i);
                    let a = greedy(q);
                    ties[j] += u8::from(q.iter().filter(|&&x| x == q[a as usize]).count() > 1);
                    a
                })
            })
        });
        out.extend(train.iter().flatten());
        out.extend(ties);
        if blind {
            let mut held = [[0u8; TEST]; 7];
            let mut forecasts = [[[0f32; 3]; TEST]; 7];
            let mut equal = [0u8; 7];
            for k in 0..7 {
                let j = (k + offset) % 7;
                held[j] = timed(&mut self.times[8 + j], || {
                    forecasts[j] = std::array::from_fn(|i| scores(models[j], TRAIN + i));
                    forecasts[j].map(|q| {
                        let a = greedy(q);
                        equal[j] += u8::from(q.iter().filter(|&&v| v == q[a as usize]).count() > 1);
                        a
                    })
                });
            }
            out.extend(held.iter().flatten());
            out.extend(equal);
            if !self.checkpoints.is_empty() {
                for x in forecasts.into_iter().flatten().flatten() {
                    out.extend(x.to_le_bytes());
                }
            }
        }
        if !self.checkpoints.is_empty() {
            assert_eq!(self.checkpoints.len(), 9);
            for z in self.checkpoints.iter().flatten() {
                out.extend(z.to_le_bytes());
            }
        }
        train
    }
}

fn main() -> io::Result<()> {
    let args: Vec<u64> = std::env::args()
        .skip(1)
        .map(|v| v.parse().unwrap())
        .collect();
    let &[
        training,
        reserved,
        init,
        layout,
        task_id,
        blind,
        audit,
        ref fixed @ ..,
    ] = args.as_slice()
    else {
        panic!("worker arguments")
    };
    assert!(
        (0..4).all(|i| !args[..i].contains(&args[i]))
            && task_id < 2
            && blind < 2
            && audit < 2
            && fixed.len() == 4
            && fixed.iter().all(|&j| j < 7)
    );
    let xs = task::support(layout);
    task::ANCHORS.set(xs).unwrap();
    let mut out = b"HLD\x01".to_vec();
    for &arg in &args {
        out.extend(arg.to_le_bytes());
    }
    let (mut observations, mut subset, mut hold) =
        ([(0., 0u16); 90], [(0., 0u16); 90], [(0., 0u16); 90]);
    let mut validation: Vec<Batch> = Vec::with_capacity(168);
    let mut costs = [0u128; 6];
    let mut learner = timed(&mut costs[2], || Learner::new(init, loss::LOSSES[0]));
    let mut histories = [252, 336, 504, 672].map(History::new);
    let mut times = Vec::new();
    for step in 1..=504 {
        let row = timed(&mut costs[0], || {
            task::batch(task_id == 1, training, step - 1)
        });
        timed(&mut costs[3], || accumulate(&mut observations, &row));
        if step % 3 == 0 {
            timed(&mut costs[5], || accumulate(&mut subset, &row));
        }
        timed(&mut costs[2], || learner.advance(&row));
        // The short full history diverges at step 252. Never feed it the remaining X samples.
        for history in &mut histories[if step <= 252 { 0 } else { 2 }..] {
            history.observe(learner.step, &learner.online, audit == 1);
        }
        if step % 252 != 0 {
            continue;
        }
        let i = if step == 252 { 0 } else { 2 };
        let mut ns = [0u128; 17];
        let offset = ((layout >> 1) % 7) as usize;
        let reduced = histories[i].emit(blind == 1, offset, &mut out);
        let count = step / 3;
        for j in validation.len()..count {
            let row = timed(&mut costs[1], || task::batch(task_id == 1, reserved, j));
            timed(&mut costs[4], || accumulate(&mut hold, &row));
            validation.push(row);
        }
        ns[..6].copy_from_slice(&costs);
        let mut full = timed(&mut ns[6], || learner.clone());
        for row in &validation {
            timed(&mut ns[7], || full.advance(row));
            histories[i + 1].observe(full.step, &full.online, audit == 1);
        }
        let extended = histories[i + 1].emit(blind == 1, offset, &mut out);
        for data in [&observations, &subset, &hold] {
            for &(reward, next) in data {
                out.extend(reward.to_le_bytes());
                out.extend(next.to_le_bytes());
            }
        }
        let pooled = timed(&mut ns[8], || {
            std::array::from_fn(|j| (observations[j].0 + hold[j].0, observations[j].1 + hold[j].1))
        });
        let mut chosen_times = [0u128; 4];
        for (k, (data, n)) in [
            (&hold, count),
            (&subset, count),
            (&observations, step),
            (&pooled, step + count),
        ]
        .into_iter()
        .enumerate()
        {
            let policies = if k == 3 { &extended } else { &reduced };
            let (choice, values) = timed(&mut ns[9 + k], || {
                rank(policies, data, n, fixed[i + usize::from(k == 3)] as usize)
            });
            chosen_times[k] = histories[i + usize::from(k == 3)].times[8 + choice as usize];
            out.push(choice);
            for score in values {
                out.extend(score.to_le_bytes());
            }
        }
        if blind == 1 {
            tables(
                xs,
                &pooled,
                step + count,
                (layout >> 1) as usize,
                &mut ns[13..],
                &mut out,
            );
        }
        times.extend(ns);
        times.extend(histories[i].times);
        times.extend(histories[i + 1].times);
        times.extend(chosen_times);
    }
    eprintln!("{} {}", size_of::<Table>(), size_of::<Batch>());
    for value in times {
        eprintln!("{value}");
    }
    io::stdout().lock().write_all(&out)
}

#[test]
fn relative_windows_and_target_phase() {
    let mut online = [0.; learn::PARAMS];
    for (end, aligned) in [(252, 3), (336, 9), (504, 5), (672, 9)] {
        let mut history = History::new(end);
        for i in 1..=end {
            online[0] = i as f64;
            history.observe(i, &online, true);
        }
        let steps: Vec<_> = history.checkpoints.iter().map(|m| m[0] as usize).collect();
        assert_eq!(steps.len(), 9);
        assert_eq!((steps[0], steps[8]), (end / 3, end));
        assert_eq!(steps.iter().filter(|&&i| i % 28 == 0).count(), aligned);
    }
}

#[test]
fn ranking_depends_only_on_the_supplied_table() {
    let mut policies = [[0; 30]; 7];
    policies[2] = [1; 30];
    let mut table = [(0., 0); 90];
    assert_eq!(rank(&policies, &table, 84, 5).0, 5);
    table[1].0 = 1.;
    assert_eq!(rank(&policies, &table, 84, 5).0, 2);
}
