//! Separate prepared readouts from complete calls on the frozen CPU network.

use crate::input::{HIGH, Inputs, LOW, Row};
use crate::sampler::Plan;
use crate::service::{ForTraining, Sample, Teacher};
use crate::{Literal, baseline::original, dense::Dense};
use arbolearn::rl::control::Collector;
use arbolearn::rl::planning::{ActionValues, Measured, Planner};
use arbolearn::rl::{Discrete, Policy};
use arbolearn::rng::Rng;
use std::{hint::black_box, time::Instant};

pub struct Observation {
    pub plan: Plan,
    pub old: Literal,
    pub m: Vec<u64>,
    pub q: Vec<f64>,
    pub seed: u64,
    pub root: usize,
}

impl Observation {
    pub fn new(row: &Row, root: usize, seed: u64, other: &mut Rng) -> Self {
        let mut draw = Rng::new(seed);
        let plan = Plan::draw(&row.prior, LOW, HIGH, 4, &mut || draw.next_u64()).unwrap();
        let paid = plan.needs();
        let m = paid.iter().map(|&i| row.multipliers[i]).collect::<Vec<_>>();
        let q = paid.iter().map(|&i| row.scores[i]).collect();
        let old = Literal::new(&plan, &row.prior, &m, other);
        Self {
            plan,
            old,
            m,
            q,
            seed,
            root,
        }
    }

    fn evaluate(&self, name: &str) {
        let Self {
            plan, old, m, q, ..
        } = self;
        match name {
            "Legacy" => {
                black_box(old.signed());
            }
            "Two" => {
                black_box((old.signed(), plan.value(m, q).unwrap()));
            }
            "Scalar" => {
                black_box(plan.value(m, q).unwrap());
            }
            "Joint" => {
                black_box(plan.training(m, q).unwrap());
            }
            "Biased" => {
                black_box((old.fill(), plan.value(m, q).unwrap()));
            }
            _ => unreachable!(),
        }
    }
}

fn live(data: &Inputs, packets: &[Observation], name: &str) -> (u128, usize, usize) {
    let model = ActionValues::new(|s: &usize, a| data.score(*s, a));
    let mut planner = Planner::new(Measured::new(model), 0);
    let start = Instant::now();
    let mut cache: Option<(usize, Dense)> = None;
    for packet in packets {
        let state = packet.root;
        let row = black_box(&data.rows[state]);
        let obs = &row.root;
        let mut rng = Rng::new(packet.seed);
        let multiplier = |a, q| data.multiplier(state, a, q);
        if name == "Original" {
            let old = original(row, &mut rng, |paid| {
                crate::service::query(&mut planner, obs, &obs.actions, paid)
                    .unwrap()
                    .into_iter()
                    .map(|(action, score)| Sample {
                        action,
                        score,
                        multiplier: multiplier(action, score),
                    })
                    .collect()
            });
            black_box(old);
        } else if matches!(name, "Full" | "Cache") {
            if let Some((s, table)) = &cache
                && *s == state
            {
                black_box(table.draw(&mut rng));
                continue;
            }
            let values = planner
                .one_step()
                .values(&[obs])
                .unwrap()
                .pop()
                .unwrap()
                .values;
            let scores = values
                .into_iter()
                .map(|(action, score)| Sample {
                    action,
                    score,
                    multiplier: multiplier(action, score),
                })
                .collect();
            let table = Dense::build(row, scores);
            black_box(table.draw(&mut rng));
            if name == "Cache" {
                cache = Some((state, table));
            }
        } else {
            let teacher = Teacher {
                planner: &mut planner,
                prior: |_: &Discrete<usize, usize>, i: usize| row.prior[i],
                bounds: (LOW, HIGH),
                multiplier,
            };
            if name == "Teacher" {
                let mut actor = teacher;
                black_box(actor.act(obs, &mut rng).unwrap());
            } else {
                assert_eq!(name, "Record");
                let mut actor = Collector::new(ForTraining::new(teacher));
                black_box(actor.act(obs, &mut rng).unwrap());
            }
        }
    }
    drop(cache);
    let elapsed = start.elapsed().as_nanos();
    let work = planner.evaluator.take_counts();
    let calls = if name == "Cache" {
        data.rows.len()
    } else {
        packets.len()
    };
    assert_eq!(work.initial_rows, calls);
    assert_eq!(work.initial_batches, calls);
    assert_eq!(work.recurrent_batches, calls);
    (elapsed, work.initial_rows, work.recurrent_rows)
}

pub fn time(data: &Inputs, packets: &[Observation], online: bool, seed: u64) {
    let mut rng = Rng::new(seed);
    let mut methods = vec!["Legacy", "Two", "Joint", "Scalar", "Biased"];
    if online {
        methods.extend(["Teacher", "Record", "Full", "Cache", "Original"]);
    }
    for warm in 0..2 {
        rng.shuffle(&mut methods);
        for reverse in 0..2 {
            if reverse == 1 {
                methods.reverse();
            }
            for name in &methods {
                let (elapsed, initial, successors) =
                    if matches!(*name, "Teacher" | "Record" | "Full" | "Cache" | "Original") {
                        live(data, packets, name)
                    } else {
                        let start = Instant::now();
                        for packet in packets {
                            black_box(packet).evaluate(name);
                        }
                        (start.elapsed().as_nanos(), 0, 0)
                    };
                println!("TIME {warm} {reverse} {name} {elapsed} {initial} {successors}");
            }
        }
    }
}
