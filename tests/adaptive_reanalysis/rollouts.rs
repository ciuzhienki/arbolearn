//! Independent labels and capped policy comparisons use disjoint random streams.

use super::{GAMMA, Mdp, Policy, Rng};
use arbolearn_validation::PairedGate;
use std::ops::RangeInclusive;

pub(super) const PREFIX: usize = 64;
const PAIRS: usize = 128;
const REFERENCES: usize = 4;

// A forced first action obtains a calibration label. An independent
// continuation coin supplies gamma in expectation, retaining task discounts.
// Whole-policy comparisons use the actual discounts over a fixed prefix.
fn rollout(task: &Mdp, policy: &Policy, forced: Option<(usize, usize)>, seed: u64) -> (f64, usize) {
    let mut dynamics = Rng::new(seed);
    let mut actions = dynamics.fork();
    let mut survival = dynamics.fork();
    let mut s = forced.map_or(task.start(), |(s, _)| s);
    let mut weight = 1.;
    let mut total = 0.;
    let mut work = 0;
    let limit = if forced.is_some() { 512 } else { PREFIX };
    for i in 0..limit {
        let a = forced.filter(|_| i == 0).map_or_else(
            || actions.weighted_index(policy[s].iter().copied()).unwrap(),
            |(_, a)| a,
        );
        let step = task.sample(s, a, &mut dynamics).unwrap();
        work += 1;
        total += weight * step.reward;
        if step.end.done() || step.discount == 0. {
            break;
        }
        weight *= step.discount;
        if forced.is_some() {
            if survival.weighted_index([GAMMA, 1. - GAMMA].into_iter()) != Some(0) {
                break;
            }
        } else {
            weight *= GAMMA;
        }
        s = step.observation.state;
    }
    (total, work)
}

// Common scenarios across actions within a state. The labels are never
// supplied to the held-out policy test. Pay for all legal branches.
pub(super) fn references(task: &Mdp, policy: &Policy, seed: u64) -> (Vec<Vec<f64>>, usize) {
    let mut rng = Rng::new(seed);
    let mut y = vec![vec![0.; task.actions()]; task.states()];
    let mut work = 0;
    for (s, row) in y.iter_mut().enumerate() {
        for _ in 0..REFERENCES {
            let seed = rng.next_u64();
            for &a in task.legal(s).unwrap() {
                let (sample, n) = rollout(task, policy, Some((s, a)), seed);
                row[a] += sample / REFERENCES as f64;
                work += n;
            }
        }
    }
    (y, work)
}

#[derive(Default)]
pub(super) struct Choice {
    pub mean: usize,
    pub gate: usize,
    pub observed_gain: f64,
    pub all_steps: usize,
    pub gate_steps: usize,
}

pub(super) fn choose(
    task: &Mdp,
    policies: &[Policy],
    bounds: RangeInclusive<f64>,
    seed: u64,
) -> Choice {
    // One step first, then centered action means, then cross-fitted gaps.
    // A duplicate cannot improve the policy and costs no additional trials.
    let mut ids = Vec::new();
    for i in [0, 3, 5] {
        if !ids.iter().any(|&j| policies[j] == policies[i]) {
            ids.push(i);
        }
    }
    if ids.len() == 1 {
        return Choice::default();
    }
    let mut rng = Rng::new(seed);
    let rows = (0..PAIRS)
        .map(|_| {
            let scenario = rng.next_u64();
            ids.iter()
                .map(|&i| rollout(task, &policies[i], None, scenario))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // Every remaining return, including zero, lies in the declared interval.
    // Therefore the unseen suffix can erase at most this much expected gain.
    let margin = (*bounds.end() - *bounds.start()) * GAMMA.powi(PREFIX as i32);
    let race = PairedGate::new(bounds, 0.05)
        .unwrap()
        .with_margin(margin)
        .unwrap()
        .race_on(0..ids.len(), &rows, |&i, row| Ok::<_, ()>(row[i].0))
        .unwrap();
    let mut out = Choice {
        gate: ids[race.index],
        ..Choice::default()
    };
    for (i, &id) in ids.iter().enumerate() {
        let mut delta = 0.;
        for (k, row) in rows.iter().enumerate() {
            delta += row[i].0 - row[0].0;
            out.all_steps += row[i].1;
            if k < race.episodes[i] {
                out.gate_steps += row[i].1;
            }
        }
        let gain = delta / PAIRS as f64;
        if gain > margin && gain > out.observed_gain {
            out.observed_gain = gain;
            out.mean = id;
        }
    }
    assert!(out.gate_steps <= out.all_steps);
    out
}
