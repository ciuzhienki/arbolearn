//! Measure the fitted policy after the same number of real episodes.
//! Every optimizer starts each generation at the same point in the
//! candidate stream. After an update, the proposals may differ.

use super::*;
use arbolearn::sampled::{HalvingBudget, HalvingRequest, HalvingRoot};

#[derive(Debug, Clone, Copy)]
enum Starts {
    Phase,
    Indexed,
}

impl Starts {
    fn returns(self, w: &[f64], request: HalvingRequest) -> Result<Vec<f64>> {
        match self {
            Self::Phase => {
                let report = score(w, request.seed, request.episodes)?;
                Ok(report.episodes().iter().map(|row| row.reward).collect())
            }
            Self::Indexed => request
                .scenario_seeds()
                .map(|key| Ok(score(w, Rng::new(key).next_u64(), 1)?.mean_reward()))
                .collect(),
        }
    }
}

fn train(seed: u64, budget: HalvingBudget, rounds: usize) -> Result<CrossEntropy> {
    let mut optimizer = CrossEntropy::new([0.; 5], 1., POPULATION, seed)?;
    for _ in 0..rounds {
        let evidence =
            optimizer.step_halving(budget, |w, request| Starts::Phase.returns(w, request))?;
        let counts = evidence.root().policy.iter().map(|m| m.visits);
        if counts.sum::<u32>() != budget.episodes {
            return Err("unmatched rollout budget".into());
        }
    }
    Ok(optimizer)
}

pub(crate) fn compare(first: u64, fits: u64) -> Result<()> {
    let seeds = first..first.checked_add(fits).ok_or("fit seeds overflow")?;
    let width = u32::try_from(POPULATION.population)?;
    let mut reference = Vec::new();
    for (initial_rounds, finalists) in [(REPEATS, width), (1, 12), (2, 12), (1, 6), (2, 6)] {
        let budget = HalvingBudget {
            episodes: width * REPEATS,
            initial_rounds,
            finalists,
        };
        let mut values = Vec::new();
        for seed in seeds.clone() {
            let optimizer = train(seed, budget, GENERATIONS)?;
            // Use a separate stream. The optimizer consumes its first
            // draw as the initial training seed.
            let test = Rng::new(seed ^ 0x8e44_161f_fcaf_8f1c).next_u64();
            let value = score(optimizer.center(), test, HOLDOUT)?.mean_reward();
            println!("fit={seed} rounds={initial_rounds} finalists={finalists} score={value:.8}");
            values.push(value);
        }
        if reference.is_empty() {
            reference.clone_from(&values);
        }
        let (gain, se, improved) = paired(&values, &reference);
        let mean = values.iter().sum::<f64>() / fits as f64;
        println!(
            "fits={fits} rounds={initial_rounds} finalists={finalists} episodes={} mean={mean:.4} delta={gain:+.4} se={se:.4} improved={improved}",
            budget.episodes as usize * GENERATIONS,
        );
    }
    Ok(())
}

#[test]
fn one_generation_pairs_the_initial_slots_and_scores() -> Result<()> {
    let seed = 7189;
    let mut equal = CrossEntropy::new([0.; 5], 1., POPULATION, seed)?;
    let mut reference = Vec::new();
    let step = equal.step_batch(|actions, starts| -> Result<_> {
        reference = actions.to_vec();
        actions
            .iter()
            .map(|w| Ok(score(w, starts, 4)?.mean_reward()))
            .collect()
    })?;
    let mut optimizer = CrossEntropy::new([0.; 5], 1., POPULATION, seed)?;
    let budget = HalvingBudget {
        episodes: 192,
        initial_rounds: 4,
        finalists: 48,
    };
    let root = optimizer.step_halving(budget, |w, r| -> Result<_> {
        assert_eq!(r.seed, step.seed);
        assert_eq!(w, reference[r.slot]);
        assert_eq!(r.episodes, 4);
        Ok(score(w, r.seed, r.episodes)?
            .episodes()
            .iter()
            .map(|e| e.reward)
            .collect())
    })?;
    assert_eq!(root.slots().len(), reference.len());
    assert_eq!(equal.state().stream, optimizer.state().stream);
    for (a, b) in equal.center().iter().zip(optimizer.center()) {
        assert!((a - b).abs() < 1e-12);
    }
    let seed = seed + 1;
    let limited = train(
        seed,
        HalvingBudget {
            finalists: 6,
            initial_rounds: 1,
            ..budget
        },
        1,
    )?;
    assert_eq!(
        limited.state().stream,
        train(seed, budget, 1)?.state().stream
    );
    Ok(())
}

type Slots = HalvingRoot<[f64; 5]>;

fn slots(optimizer: &CrossEntropy, seed: u64, budget: HalvingBudget) -> Result<Slots> {
    HalvingRoot::try_draw(POPULATION.population, seed, budget, |_, rng| {
        Ok(optimizer.sample::<5>(rng)?)
    })
}

fn score_slot(root: &mut Slots, starts: Starts, request: HalvingRequest) -> Result<()> {
    let candidate = root.actions().get(request.slot).ok_or("missing proposal")?;
    root.submit(request, &starts.returns(candidate, request)?)?;
    Ok(())
}

// Use the dense generation seed for the slot proposals. Score both
// populations on the same requests from the separate simulator stream.
// Ranks can differ, but phase sizes and scenario indices must agree.
fn paired_generation(
    dense: &mut CrossEntropy,
    sampled: &mut CrossEntropy,
    starts: Starts,
    budget: HalvingBudget,
) -> Result<()> {
    let mut batch = None;
    dense.step_halving(budget, |w, request| -> Result<_> {
        let root = match &mut batch {
            Some(root) => root,
            None => batch.insert(slots(sampled, request.seed, budget)?),
        };
        let pair = root.next_request().ok_or("missing paired request")?;
        if request.first != pair.first || !request.scenario_seeds().eq(pair.scenario_seeds()) {
            return Err("unmatched scenario schedules".into());
        }
        score_slot(root, starts, pair)?;
        starts.returns(w, pair)
    })?;
    let evidence = batch.and_then(Slots::finish).ok_or("incomplete root")?;
    sampled.fit_paired(&evidence, ELITES)?;
    Ok(())
}

fn crossed(seed: u64, starts: Starts, budget: HalvingBudget) -> Result<[f64; 2]> {
    let mut dense = CrossEntropy::new([0.; 5], 1., POPULATION, seed)?;
    let mut sampled = dense.clone();
    for _ in 0..GENERATIONS {
        paired_generation(&mut dense, &mut sampled, starts, budget)?;
    }
    let test = Rng::new(seed ^ 0x8e44_161f_fcaf_8f1c).next_u64();
    let assess = |model: &CrossEntropy| -> Result<_> {
        Ok(score(model.center(), test, HOLDOUT)?.mean_reward())
    };
    Ok([assess(&dense)?, assess(&sampled)?])
}

pub(crate) fn streams(first: u64, fits: u64) -> Result<()> {
    let seeds = first..first.checked_add(fits).ok_or("fit seeds overflow")?;
    let width = u32::try_from(POPULATION.population)?;
    let equal = HalvingBudget {
        episodes: width * REPEATS,
        initial_rounds: REPEATS,
        finalists: width,
    };
    let halve = HalvingBudget {
        initial_rounds: 1,
        finalists: 12,
        ..equal
    };
    for starts in [Starts::Phase, Starts::Indexed] {
        let mut scores = [Vec::new(), Vec::new()];
        for seed in seeds.clone() {
            let base = crossed(seed, starts, equal)?;
            let reduced = crossed(seed, starts, halve)?;
            for ((a, b), pairs) in base.into_iter().zip(reduced).zip(&mut scores) {
                pairs.push((a, b));
            }
            println!("seed={seed} starts={starts:?} equal={base:?} prune={reduced:?}");
        }
        for (name, pairs) in ["stream", "slot"].into_iter().zip(scores) {
            let (a, b): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
            let (delta, se, up) = paired(&b, &a);
            let base = a.iter().sum::<f64>() / fits as f64;
            println!(
                "fits={fits} proposals={name} starts={starts:?} base={base:.4} prune={:.4} gain={delta:+.4} se={se:.4} improved={up}",
                base + delta
            );
        }
    }
    Ok(())
}

#[test]
fn crossed_populations_pair_each_phase_including_partial_rounds() -> Result<()> {
    for starts in [Starts::Phase, Starts::Indexed] {
        let mut dense = CrossEntropy::new([0.; 5], 1., POPULATION, 41)?;
        let mut sampled = dense.clone();
        let budget = HalvingBudget {
            episodes: 197,
            initial_rounds: 1,
            finalists: 12,
        };
        paired_generation(&mut dense, &mut sampled, starts, budget)?;
    }
    Ok(())
}

#[test]
fn indexed_generation_replays_the_sampled_planner_at_shared_resets() -> Result<()> {
    let model = CrossEntropy::new([0.; 5], 1., POPULATION, 13)?;
    for (allocation, initial_rounds) in [(SharedHalving, 1), (TwoSharedHalving, 2)] {
        for extra in [0, 5] {
            let expected = generation_at(&model, allocation, 183, extra, |w, seed| {
                Ok(score(w, seed, 1)?.mean_reward())
            })?;
            let budget = HalvingBudget {
                episodes: 192 + extra,
                initial_rounds,
                finalists: 12,
            };
            let mut root = slots(&model, 183, budget)?;
            while let Some(request) = root.next_request() {
                score_slot(&mut root, Starts::Indexed, request)?;
            }
            let actual = root.finish().ok_or("incomplete root")?;
            assert_eq!(actual, expected);
        }
    }
    Ok(())
}
