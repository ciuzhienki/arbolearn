//! A fixed pair of controllers, two disjoint validation blocks, and a strict sign check. Agreement between blocks has no confidence-level guarantee.

use super::{CAP, GAMMA, Mdp, Policy, Result, STEPS};
use arbolearn::rng::Rng;

#[path = "verify/control.rs"]
mod control;
#[path = "verify/omit.rs"]
mod omit;

const PAIRS: u32 = CAP / 2;
pub(super) const RULES: [&str; 6] = [
    "full",
    "fit-mean",
    "fit-both",
    "real-first",
    "real-mean",
    "real-both",
];

#[derive(Clone, Copy, Default)]
pub(super) struct Block {
    pub gain: f64,
    pub steps: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Decision {
    pub accept: bool,
    pub model_steps: usize,
    pub real_steps: usize,
}

pub(super) struct Screens {
    pub blocks: [[Block; 2]; 2],
    pub choices: [Decision; RULES.len()],
}

fn decide(changed: bool, blocks: [[Block; 2]; 2]) -> Screens {
    let [[a, b], [c, d]] = blocks;
    let pooled = |x: Block, y: Block| (x.gain + y.gain > 0., x.steps + y.steps);
    // Both blocks are logged for the pooled ablation. The split rule alone would skip the second block whenever the first fails to improve.
    let both = |x: Block, y: Block| {
        let pass = x.gain > 0.;
        (
            pass && y.gain > 0.,
            x.steps + if pass { y.steps } else { 0 },
        )
    };
    let model = |(accept, model_steps)| Decision {
        accept,
        model_steps,
        real_steps: 0,
    };
    let real = |(accept, real_steps)| Decision {
        accept,
        model_steps: 0,
        real_steps,
    };
    let choices = [
        model((changed, 0)),
        model(pooled(a, b)),
        model(both(a, b)),
        real((c.gain > 0., c.steps)),
        real(pooled(c, d)),
        real(both(c, d)),
    ];
    Screens { blocks, choices }
}

// The validators need only returns from reset. Skip per-state attribution and score identical frozen policies once.
fn reset_values(model: &Mdp, [old, new]: [&Policy; 2]) -> Result<[f64; 2]> {
    let value = |policy: &Policy| -> Result<f64> {
        let values = model.evaluate_policy(policy, GAMMA, STEPS)?;
        values
            .get(model.start())
            .copied()
            .ok_or_else(|| "missing reset value".into())
    };
    let candidate = value(new)?;
    let baseline = if old == new { candidate } else { value(old)? };
    if !(candidate - baseline).is_finite() {
        return Err("non-finite policy difference".into());
    }
    Ok([baseline, candidate])
}

struct Draw {
    step: usize,
    next: usize,
    weight: f64,
    keep: bool,
}

#[derive(Clone, Copy, Default)]
struct Reading {
    raw: Block,
    adjusted: f64,
}

// Paired seeds align dynamics, continuation, and payment noise separately.
// The independent survival coin discounts in expectation up to STEPS.
fn rollout(
    world: &Mdp,
    policy: &Policy,
    seed: u64,
    payments: bool,
    mut control: impl FnMut(Draw) -> Result<f64>,
) -> Result<(f64, usize, f64)> {
    let mut dynamics = Rng::new(seed);
    let mut survival = dynamics.fork();
    let mut payout = dynamics.fork();
    let mut state = world.start();
    let mut gain = 0.;
    let mut weight = 1.;
    let mut steps = 0;
    let mut correction = 0.;
    for _ in 0..STEPS {
        let Some(a) = policy[state] else { break };
        let step = world.sample(state, a, &mut dynamics)?;
        // Both contract models store the expected payment. Sampling its Bernoulli realization prevents one observation revealing the rate.
        let reward = if payments {
            f64::from(payout.open01() < step.reward)
        } else {
            step.reward
        };
        gain += weight * reward;
        steps += 1;
        if step.end.done() || step.discount == 0. {
            break;
        }
        let keep = survival.open01() < GAMMA;
        weight *= step.discount;
        state = step.observation.state;
        correction += control(Draw {
            step: steps,
            next: state,
            weight,
            keep,
        })?;
        if !keep {
            break;
        }
    }
    Ok((gain, steps, correction))
}

// Disjoint from the small integer seeds used to fit the search.
fn block_seeds(seed: u64) -> [u64; 2] {
    let mut stream = Rng::new(seed ^ (1 << 63));
    [stream.next_u64(), stream.next_u64()]
}

fn paired(
    world: &Mdp,
    policies: [&Policy; 2],
    payments: bool,
    seeds: [u64; 2],
    control: impl FnMut(Draw) -> Result<f64>,
) -> Result<[Reading; 2]> {
    paired_with(world, policies, payments, seeds, control, |_, _| Ok(()))
}

// An observer gets one difference per complete pair, including exact ties.
fn paired_with(
    world: &Mdp,
    [old, new]: [&Policy; 2],
    payments: bool,
    seeds: [u64; 2],
    mut control: impl FnMut(Draw) -> Result<f64>,
    mut observe: impl FnMut(usize, f64) -> Result<()>,
) -> Result<[Reading; 2]> {
    let mut blocks = [Reading::default(); 2];
    if old == new {
        return Ok(blocks);
    }
    for (i, (start, fold)) in seeds.into_iter().zip(&mut blocks).enumerate() {
        let mut scenarios = Rng::new(start);
        for _ in 0..PAIRS {
            let seed = scenarios.next_u64();
            let (left, n, a) = rollout(world, old, seed, payments, &mut control)?;
            let (right, m, b) = rollout(world, new, seed, payments, &mut control)?;
            let difference = right - left;
            observe(i, difference)?;
            fold.raw.gain += difference;
            fold.raw.steps += n + m;
            fold.adjusted += difference + (b - a);
        }
        fold.raw.gain /= f64::from(PAIRS);
        fold.adjusted /= f64::from(PAIRS);
    }
    Ok(blocks)
}

pub(super) fn screen(
    payments: bool,
    seed: u64,
    worlds: [&Mdp; 2],
    [old, new]: [&Policy; 2],
) -> Result<Screens> {
    let mut blocks = [[Block::default(); 2]; 2];
    if old == new {
        return Ok(decide(false, blocks));
    }
    // Replay the same scenarios on the fitted and true dynamics.
    let seeds = block_seeds(seed);
    for (model, folds) in worlds.into_iter().zip(&mut blocks) {
        *folds = paired(model, [old, new], payments, seeds, |_| Ok(0.))?.map(|r| r.raw);
    }
    Ok(decide(true, blocks))
}

#[test]
fn disagreement_rejects_a_positive_pooled_mean_and_saves_the_unused_block() {
    let good = Block {
        gain: 3.,
        steps: 50,
    };
    let bad = Block {
        gain: -1.,
        steps: 70,
    };
    let tie = Block {
        gain: 0.,
        steps: 80,
    };
    let screens = decide(true, [[good, bad], [bad, good]]);
    assert!(screens.choices[1].accept && screens.choices[4].accept);
    assert!(!screens.choices[2].accept && !screens.choices[5].accept);
    assert_eq!(screens.choices[2].model_steps, 120);
    assert_eq!(screens.choices[4].real_steps, 120);
    assert_eq!(screens.choices[5].real_steps, 70);
    let screens = decide(true, [[good, good], [tie, good]]);
    assert!(screens.choices[2].accept);
    assert!(!screens.choices[5].accept);
    assert_eq!(screens.choices[5].real_steps, 80);
}

#[test]
fn reset_values_match_the_two_endpoints_of_full_attribution() -> Result<()> {
    for task in super::TASKS {
        let model = task.scenario(540037)?.task;
        let mut first = Policy::new();
        let mut last = Policy::new();
        for state in 0..model.states() {
            let actions = model.legal(state).ok_or("missing state")?;
            first.push(actions.first().copied());
            last.push(actions.last().copied());
        }
        for pair in [[&first, &last], [&last, &first], [&first, &first]] {
            let [old, new] = pair;
            let report = model.compare_policies(old, new, GAMMA, STEPS)?;
            assert_eq!(
                reset_values(&model, pair)?.map(f64::to_bits),
                [report.baseline, report.candidate].map(f64::to_bits)
            );
        }
    }
    Ok(())
}
