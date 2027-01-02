//! Each method returns four scored draws. Targets and call schedules differ.

pub mod baselines;
pub mod input;
#[path = "../../../../../../../examples/posterior/sampler.rs"]
pub mod sampler;
#[path = "../../../../../../../examples/posterior/service.rs"]
pub mod service;

use arbolearn::rl::planning::{Measured, Model, Planner};
use arbolearn::rl::{Discrete, Policy, planning::ActionValues};
use arbolearn::rng::Rng;
use baselines::{Dense, literal, sequential};
use input::{HIGH, Inputs, LOW, Row};
use service::{Label, Sample, Teacher, four, query};
use std::{env, hint::black_box, path::Path, time::Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Mode {
    Teacher,
    Literal,
    Dense,
    Direct,
    Raw,
    Linear,
    Previous,
    Growing,
    Full,
    Cache,
    Lazy,
}

const MODES: [Mode; 11] = [
    Mode::Teacher,
    Mode::Literal,
    Mode::Dense,
    Mode::Direct,
    Mode::Raw,
    Mode::Linear,
    Mode::Previous,
    Mode::Growing,
    Mode::Full,
    Mode::Cache,
    Mode::Lazy,
];

struct Work<'a> {
    data: &'a Inputs,
    high: u64,
}

struct Output {
    label: Label<usize>,
    initial: usize,
    batches: usize,
    rows: usize,
    tickets: usize,
}

impl Work<'_> {
    fn sample(&self, r: usize, a: usize, q: f64) -> Sample<usize> {
        Sample {
            action: a,
            score: q,
            multiplier: self.data.multiplier(r, a, q),
        }
    }

    fn score(&self, r: usize, a: usize) -> Sample<usize> {
        self.sample(r, a, self.data.score(r, a))
    }

    fn dense(&self, row: &Row) -> Dense {
        let scores = row
            .root
            .actions
            .iter()
            .map(|&a| self.score(row.root.state, a))
            .collect();
        Dense::build(row, scores)
    }

    fn execute<M: Model<usize, usize, Utility = f64>>(
        &self,
        mode: Mode,
        row: &Row,
        planner: &mut Planner<Measured<M>, usize>,
        cache: &[Dense],
        rng: &mut Rng,
    ) -> Output {
        let mut rows = 0;
        let mut tickets = 0;
        let obs = &row.root;
        let r = obs.state;
        let bounds = (LOW, self.high);
        let multiplier = |a, q| self.data.multiplier(r, a, q);
        let label = match mode {
            Mode::Teacher => {
                Teacher {
                    planner,
                    prior: |_: &Discrete<usize, usize>, a: usize| row.prior[a],
                    bounds,
                    multiplier,
                }
                .act(obs, rng)
                .unwrap()
                .info
            }
            Mode::Previous => baselines::previous(row, bounds, rng, |paid| {
                rows = paid.len();
                paid.iter().map(|&a| self.score(r, a)).collect()
            }),
            Mode::Literal | Mode::Raw | Mode::Growing | Mode::Linear => {
                let linear = matches!(mode, Mode::Growing | Mode::Linear);
                let result = literal(row, bounds, rng, linear, |paid| {
                    if matches!(mode, Mode::Literal | Mode::Growing) {
                        query(planner, obs, &obs.actions, paid)
                            .unwrap()
                            .into_iter()
                            .map(|(a, q)| self.sample(r, a, q))
                            .collect()
                    } else {
                        rows = paid.len();
                        paid.iter().map(|&a| self.score(r, a)).collect()
                    }
                });
                tickets = result.1;
                result.0
            }
            Mode::Dense => {
                let scores = planner
                    .one_step()
                    .values(&[obs])
                    .unwrap()
                    .pop()
                    .unwrap()
                    .values
                    .into_iter()
                    .map(|(a, q)| self.sample(r, a, q))
                    .collect();
                Dense::build(row, scores).draw(rng)
            }
            Mode::Direct => {
                four(&obs.actions, &row.prior, bounds, rng, multiplier, |paid| {
                    rows = paid.len();
                    Ok(paid.iter().map(|&a| (a, self.data.score(r, a))).collect())
                })
                .unwrap()
                .info
            }
            Mode::Full => {
                rows = row.prior.len();
                self.dense(row).draw(rng)
            }
            Mode::Cache => cache[r].draw(rng),
            Mode::Lazy => sequential(row, self.high, rng, |a| {
                rows += 1;
                self.score(r, a)
            }),
        };
        let counts = planner.evaluator.take_counts();
        let batches = if mode == Mode::Lazy {
            rows
        } else {
            usize::from(rows > 0)
        };
        Output {
            label,
            initial: counts.initial_rows,
            rows: rows + counts.recurrent_rows,
            batches: batches + counts.recurrent_batches,
            tickets,
        }
    }
}

fn fold(acc: &mut u64, x: u64) {
    *acc = acc
        .rotate_left(17)
        .wrapping_add(x)
        .wrapping_mul(0x9e3779b97f4a7c15);
}

#[derive(Default)]
struct Summary {
    initial: usize,
    batches: usize,
    rows: usize,
    tickets: usize,
    longest: usize,
    chosen: f64,
    loss: f64,
    worst: f64,
    digest: u64,
}

impl Summary {
    fn push(&mut self, row: &Row, out: &Output) {
        self.initial += out.initial;
        self.batches += out.batches;
        self.rows += out.rows;
        self.tickets += out.tickets;
        self.longest = self.longest.max(out.tickets);
        self.chosen += out.label.draws[0].score;
        let v = out.label.value;
        assert!((-1. - 1e-11..=1. + 1e-11).contains(&v));
        let error = (v - row.mean).abs();
        self.loss += error * error;
        self.worst = self.worst.max(error);
        fold(&mut self.digest, v.to_bits());
        for s in out.label.draws {
            assert_eq!(s.multiplier, row.multipliers[s.action]);
            assert_eq!(s.score.to_bits(), row.scores[s.action].to_bits());
            for x in [s.action as u64, s.multiplier, s.score.to_bits()] {
                fold(&mut self.digest, x);
            }
        }
    }
}

fn endpoint_count(row: &Row, high: u64, seed: u64) -> (usize, usize) {
    let mut rng = Rng::new(seed);
    let plan =
        service::sampler::Plan::draw(&row.prior, LOW, high, 4, &mut || rng.next_u64()).unwrap();
    let tickets = plan.lists().iter().map(Vec::len).sum();
    assert!(tickets <= 8 * plan.needs().len());
    (tickets, plan.needs().len())
}

fn block(work: &Work<'_>, pair: usize, seed: u64, repeats: usize) {
    let mut order = MODES;
    let mut shuffle = Rng::new(seed);
    shuffle.shuffle(&mut order);
    let n = work.data.rows.len() * repeats;
    let seeds = (0..n).map(|_| shuffle.next_u64()).collect::<Vec<_>>();
    let row = |i: usize| &work.data.rows[i % work.data.rows.len()];
    let audit: Vec<_> = seeds
        .iter()
        .enumerate()
        .map(|(i, &s)| endpoint_count(row(i), work.high, s))
        .collect();

    let mut answers = std::collections::BTreeMap::new();
    for pass in 0..2 {
        if pass == 1 {
            order.reverse();
        }
        for (position, mode) in order.into_iter().enumerate() {
            let mut output = Vec::with_capacity(n);
            let mut planner = Planner::new(
                Measured::new(ActionValues::new(|&s: &usize, a: usize| {
                    work.data.score(s, a)
                })),
                0,
            );
            let (cache, setup) = if mode == Mode::Cache {
                let start = Instant::now();
                let saved = work
                    .data
                    .rows
                    .iter()
                    .map(|r| work.dense(r))
                    .collect::<Vec<_>>();
                black_box(&saved);
                (saved, start.elapsed().as_nanos())
            } else {
                (Vec::new(), 0)
            };
            let start = Instant::now();
            for (i, &s) in seeds.iter().enumerate() {
                let mut rng = Rng::new(s);
                output.push(work.execute(mode, black_box(row(i)), &mut planner, &cache, &mut rng));
            }
            black_box(&output);
            let elapsed = start.elapsed().as_nanos();
            let mut totals = Summary::default();
            for (i, out) in output.iter_mut().enumerate() {
                if matches!(mode, Mode::Teacher | Mode::Direct | Mode::Previous) {
                    assert_eq!(out.rows, audit[i].1);
                    out.tickets = audit[i].0;
                }
                if matches!(
                    mode,
                    Mode::Teacher | Mode::Literal | Mode::Growing | Mode::Dense
                ) {
                    assert_eq!((out.initial, out.batches), (1, 1));
                }
                assert!(out.rows <= row(i).prior.len());
                totals.push(row(i), out);
            }
            let family = match mode {
                Mode::Teacher | Mode::Direct => 0,
                Mode::Literal | Mode::Raw => 1,
                Mode::Dense | Mode::Full | Mode::Cache => 2,
                Mode::Lazy => 3,
                Mode::Linear | Mode::Growing => 4,
                Mode::Previous => 5,
            };
            // The matching calls must agree on every scalar and sample.
            let actual: Vec<_> = output.into_iter().map(|out| out.label).collect();
            if let Some(expected) = answers.get(&family) {
                assert_eq!(expected, &actual);
            } else {
                answers.insert(family, actual);
            }
            let Summary {
                initial,
                batches,
                rows,
                tickets,
                longest,
                chosen,
                loss,
                worst,
                digest,
            } = totals;
            println!(
                "{pair}\t{pass}\t{position}\t{mode:?}\t{seed}\t{n}\t{initial}\t{batches}\t{rows}\t{tickets}\t{longest}\t{digest:016x}\t{chosen}\t{loss}\t{worst}\t{setup}\t{elapsed}"
            );
        }
    }
    for (a, b) in [(0, 5), (1, 4)] {
        for (left, right) in answers[&a].iter().zip(&answers[&b]) {
            assert_eq!(left.draws, right.draws);
        }
    }
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let data = Path::new(&args[1]);
    let arm = args[2].as_str();
    let map = args[3].parse::<u32>().unwrap();
    let count = args[4].parse::<usize>().unwrap();
    let repeats = args[5].parse::<usize>().unwrap();
    let setup = Instant::now();
    let inputs = match arm {
        "online" | "lookup" | "loose" => Inputs::stations(data, map, count, arm == "online"),
        "boards" => Inputs::boards(data),
        _ => panic!("unknown work"),
    };
    let prepare = setup.elapsed().as_nanos();
    assert_eq!(inputs.rows.len(), count);
    let high = if arm == "loose" { HIGH * 256 } else { HIGH };
    let work = Work {
        data: &inputs,
        high,
    };
    let slots = inputs.rows.iter().map(|r| r.prior.len()).sum::<usize>();
    let minimum: f64 = inputs
        .rows
        .iter()
        .map(|r| {
            let p: u64 = r.prior.iter().sum();
            r.prior
                .iter()
                .map(|&i| {
                    let u = u128::from(i) * u128::from(high);
                    let v = u128::from(p - i) * u128::from(LOW);
                    1. - (v as f64 / (u + v) as f64).powi(4)
                })
                .sum::<f64>()
        })
        .sum::<f64>();
    // The exact law uses integer multipliers. Separate the change from evaluating a real exponential at the same supplied scores.
    let mut tv = 0f64;
    let mut gap = 0f64;
    for row in &inputs.rows {
        let real = row
            .prior
            .iter()
            .zip(&row.scores)
            .map(|(&p, q)| p as f64 * q.exp());
        let fixed = row
            .prior
            .iter()
            .zip(&row.multipliers)
            .map(|(&p, &m)| p as f64 * m as f64);
        let (z, t) = (real.clone().sum::<f64>(), fixed.clone().sum::<f64>());
        let drift = real.zip(fixed).map(|(x, y)| x / z - y / t);
        tv = tv.max(drift.clone().map(f64::abs).sum::<f64>() / 2.);
        gap = gap.max(
            drift
                .zip(&row.scores)
                .map(|(d, &q)| d * q)
                .sum::<f64>()
                .abs(),
        );
    }
    println!("ROOTS\t{count}\t{slots}\t{minimum}\t{prepare}\t{tv}\t{gap}");
    for (pair, s) in args[6..].iter().enumerate() {
        block(&work, pair, s.parse::<u64>().unwrap(), repeats);
    }
}
