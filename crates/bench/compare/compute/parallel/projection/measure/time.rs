//! Pair a prepared readout clock with a separate end-to-end service clock.

use crate::{
    Observation, Rng,
    certify::proposal,
    control::{Paid, joint},
    dense::Dense,
    gain::{EIGHT, FOUR, TWO},
    input::{HIGH, Inputs, LOW},
    policy::center,
    sampler::Plan,
    service::{ForTraining, Sample, Teacher, query},
};
use arbolearn::rl::{
    Discrete, Policy,
    control::Collector,
    planning::{ActionValues, Measured, Planner},
};
use std::{hint::black_box, time::Instant};

const PREPARED: [&str; 10] = [
    "Joint2",
    "Joint8",
    "Joint4",
    "Stages4",
    "Double",
    "Stages2",
    "Stages8",
    "Reverse",
    "Forward",
    "Certified",
];
const LIVE: [&str; 9] = [
    "Teacher",
    "Record",
    "Coupled",
    "Full",
    "Cache",
    "LiveJoint2",
    "LiveJoint8",
    "LiveJoint4",
    "LiveStages",
];

fn read(
    data: &Inputs,
    boxes: &[Observation],
    counts: &[Paid],
    name: &str,
    c: [u64; 3],
) -> (u128, usize, usize) {
    let start = Instant::now();
    for (pkt, p) in boxes.iter().zip(counts) {
        let Observation { plan, m, q, .. } = black_box(pkt);
        let p = black_box(p);
        let gain = match name {
            "Joint2" => joint(plan, p, m, q, c[0], TWO),
            "Joint4" => joint(plan, p, m, q, c[1], FOUR),
            "Joint8" => joint(plan, p, m, q, c[2], EIGHT),
            "Stages4" => plan.improvement_on(m, q, FOUR).unwrap(),
            "Double" => plan.value(m, q).unwrap() - plan.value(&vec![c[2]; q.len()], q).unwrap(),
            "Stages2" => plan.improvement(m, q).unwrap(),
            "Stages8" => plan.improvement_on(m, q, EIGHT).unwrap(),
            "Reverse" => {
                black_box(plan.redistribute(&data.rows[pkt.root].prior, m).unwrap());
                continue;
            }
            "Forward" => center(p, m),
            "Certified" => {
                black_box(proposal(p.total, &p.counts, m, LOW, HIGH));
                continue;
            }
            _ => unreachable!(),
        };
        black_box(gain);
    }
    (start.elapsed().as_nanos(), 0, 0)
}

fn live(data: &Inputs, boxes: &[Observation], name: &str, c: [u64; 3]) -> (u128, usize, usize) {
    let model = ActionValues::new(|s: &usize, a| data.score(*s, a));
    let mut planner = Planner::new(Measured::new(model), 0);
    let start = Instant::now();
    let mut cache: Option<(usize, Dense)> = None;
    for pkt in boxes {
        let i = pkt.root;
        let row = black_box(&data.rows[i]);
        let obs = &row.root;
        let mut rng = Rng::new(pkt.seed);
        let mult = |a, q| data.multiplier(i, a, q);
        if name == "Cache" || name == "Full" {
            if let Some((old, table)) = &cache
                && *old == i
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
                    multiplier: mult(action, score),
                })
                .collect();
            let table = Dense::build(row, scores);
            black_box(table.draw(&mut rng));
            if name == "Cache" {
                cache = Some((i, table));
            }
        } else if name.starts_with("Live") {
            let plan = Plan::draw(&row.prior, LOW, HIGH, 4, &mut || rng.next_u64()).unwrap();
            let replies = query(&mut planner, obs, &obs.actions, plan.needs()).unwrap();
            let scores = replies.iter().map(|&(_, q)| q).collect::<Vec<_>>();
            let m = replies.iter().map(|&(a, q)| mult(a, q)).collect::<Vec<_>>();
            let gain = if name == "LiveStages" {
                plan.improvement(&m, &scores).unwrap()
            } else {
                let (offsets, center) = match name {
                    "LiveJoint2" => (TWO, c[0]),
                    "LiveJoint4" => (FOUR, c[1]),
                    "LiveJoint8" => (EIGHT, c[2]),
                    _ => unreachable!(),
                };
                joint(
                    &plan,
                    &Paid::new(&row.prior, &plan),
                    &m,
                    &scores,
                    center,
                    offsets,
                )
            };
            let slots = plan.finish(&m, &mut || rng.next_u64()).unwrap();
            let samples: [(usize, f64); 4] = std::array::from_fn(|j| replies[slots[j]]);
            black_box((gain, samples));
        } else {
            let teacher = Teacher {
                planner: &mut planner,
                prior: |_: &Discrete<usize, usize>, i: usize| row.prior[i],
                bounds: (LOW, HIGH),
                multiplier: mult,
            };
            if name == "Teacher" {
                let mut actor = teacher;
                black_box(actor.act(obs, &mut rng).unwrap());
            } else {
                let settings = ForTraining::new(teacher);
                let actor = if name == "Coupled" {
                    settings.with_coupling()
                } else {
                    settings
                };
                black_box(Collector::new(actor).act(obs, &mut rng).unwrap());
            }
        }
    }
    drop(cache);
    let elapsed = start.elapsed().as_nanos();
    let work = planner.evaluator.take_counts();
    let calls = if name == "Cache" {
        data.rows.len()
    } else {
        boxes.len()
    };
    let n = if name == "Cache" || name == "Full" {
        calls * 32
    } else {
        boxes.iter().map(|x| x.plan.needs().len()).sum()
    };
    assert_eq!(
        (
            work.initial_rows,
            work.initial_batches,
            work.recurrent_batches,
            work.recurrent_rows
        ),
        (calls, calls, calls, n)
    );
    (elapsed, calls, n)
}

pub fn measure(
    data: &Inputs,
    boxes: &[Observation],
    counts: &[Paid],
    online: bool,
    seed: u64,
    c: [u64; 3],
) {
    let mut rng = Rng::new(seed);
    let mut order = PREPARED.to_vec();
    if online {
        order.extend(LIVE);
    }
    for round in 0..=2 {
        rng.shuffle(&mut order);
        for reverse in 0..2 {
            if reverse == 1 {
                order.reverse();
            }
            for name in &order {
                let (ns, calls, n) = if PREPARED.contains(name) {
                    read(data, boxes, counts, name, c)
                } else {
                    live(data, boxes, name, c)
                };
                if round > 0 {
                    println!("CLOCK {round} {reverse} {name} {ns} {calls} {n}");
                }
            }
        }
    }
}
