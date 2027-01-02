use super::*;
use crate::sampled::{self, HalvingBudget};

const BUDGET: HalvingBudget = HalvingBudget {
    episodes: 31,
    initial_rounds: 1,
    finalists: 2,
};

fn optimizer() -> CrossEntropy {
    let cfg = CemConfig {
        population: 8,
        elite: 2,
        floor: 0.01,
    };
    CrossEntropy::new([1., 0.], 2., cfg, 314).unwrap()
}

#[test]
fn unaffordable_populations_fail_before_allocation_or_perturbation() {
    let mut ordinary = optimizer();
    let initial = ordinary.state();
    let never = |_: &[Vec<f64>], _: &[sampled::HalvingRequest]| -> Result<Vec<Vec<f64>>, ()> {
        panic!("invalid budget reached the evaluator")
    };
    for budget in [
        HalvingBudget {
            episodes: 7,
            ..BUDGET
        },
        HalvingBudget {
            initial_rounds: 4,
            ..BUDGET
        },
        HalvingBudget {
            finalists: 9,
            ..BUDGET
        },
        HalvingBudget {
            initial_rounds: 0,
            ..BUDGET
        },
    ] {
        assert_eq!(
            ordinary.step_halving_batch(budget, Rule::Argmax, never),
            Err(Error::Halving(sampled::Error::InvalidConfig))
        );
        assert_eq!(ordinary.state(), initial);
    }

    // The parameter vectors themselves are tiny. Reserving a slot
    // for every proposed vector would overflow a Vec before any draw.
    let mut config = ordinary.config();
    config.population = usize::MAX;
    let mut large = CrossEntropy::new([0.], 1., config, 314).unwrap();
    let before = large.state();
    assert_eq!(
        large.step_halving(BUDGET, |_, _| Err::<Vec<f64>, _>(())),
        Err(Error::Halving(sampled::Error::InvalidConfig))
    );
    assert_eq!(large.state(), before);
}

#[test]
fn one_pass_replays_the_same_draws_as_equal_allocation() {
    let mut flat = optimizer();
    let mut root = flat.clone();
    let mut seen = Vec::new();
    let score = |x: &[f64]| x[0] - x[1];
    let step = flat
        .step_batch_with_rule(Rule::Argmax, |all, _| {
            seen = all.to_vec();
            Ok::<_, ()>(all.iter().map(|x| score(x)).collect())
        })
        .unwrap();
    let budget = HalvingBudget {
        episodes: 8,
        finalists: 8,
        ..BUDGET
    };
    let result = root
        .step_halving_batch(budget, Rule::Argmax, |all, work| {
            assert_eq!(all, seen);
            assert_eq!(work.len(), 8);
            assert!(work.iter().all(|r| r.seed == step.seed && r.episodes == 1));
            Ok::<_, ()>(work.iter().map(|r| vec![score(&all[r.slot])]).collect())
        })
        .unwrap();
    assert_eq!(result.slots().len(), 8);
    assert_eq!(root.state(), flat.state());
}

#[test]
fn scenario_offsets_and_a_partial_last_pass_do_not_break_a_population_tie() {
    let mut search = optimizer();
    let start = search.state();
    let mut phases = 0;
    let result = search
        .step_halving_batch(BUDGET, Rule::Elite(2), |_, work| {
            phases += 1;
            let seed = work[0].seed;
            assert!(work.iter().all(|r| r.seed == seed));
            Ok::<_, ()>(
                work.iter()
                    .map(|r| {
                        (0..r.episodes)
                            .map(|i| f64::from(phases * 100) + 2. * i as f64)
                            .collect()
                    })
                    .collect(),
            )
        })
        .unwrap();
    assert!(phases >= 2);
    assert_eq!(result.ranked_before_final(), Some(false));
    assert!(
        result
            .root()
            .policy
            .iter()
            .any(|a| a.mean != result.root().policy[0].mean)
    );
    assert_eq!(result.slots().len(), 2);
    let paired = result.paired_estimates().unwrap();
    assert_eq!(paired.policy[0].mean, paired.policy[1].mean);
    assert_ne!(paired.policy[0].visits, paired.policy[1].visits);
    assert_eq!(search.center(), start.center);
    assert_eq!(search.deviation(), start.deviation);
    assert_ne!(search.state().stream, start.stream);
    assert!(!search.fit_paired(&result, Rule::Argmax).unwrap());
}

#[test]
fn a_meaningful_elimination_survives_tied_finalists() {
    let mut search = optimizer();
    let start = search.clone();
    let result = search
        .step_halving(BUDGET, |_, r| {
            Ok::<_, ()>(vec![if r.slot < 2 { 1. } else { 0. }; r.episodes])
        })
        .unwrap();
    assert_eq!(result.slots(), &[0, 1]);
    assert_eq!(result.ranked_before_final(), Some(true));
    let mut expected = start;
    assert!(expected.fit_paired(&result, Rule::Elite(2)).unwrap());
    assert_eq!(search.center(), expected.center());
    assert_eq!(search.deviation(), expected.deviation());
    let mut resumed = CrossEntropy::from_state(search.state()).unwrap();
    let score = |x: &[f64], r: sampled::HalvingRequest| Ok::<_, ()>(vec![x[0]; r.episodes]);
    let a = search.step_halving(BUDGET, score).unwrap();
    let b = resumed.step_halving(BUDGET, score).unwrap();
    assert_eq!(a, b);
    assert_ne!(result.root().policy[0].action, a.root().policy[0].action);
    assert_eq!(search, resumed);
}

#[test]
fn malformed_phases_and_invalid_rules_never_commit_draws() {
    let mut search = optimizer();
    let start = search.clone();
    let mut earlier = None;
    let bad = search.step_halving_batch(BUDGET, Rule::Elite(2), |all, work| {
        if earlier.is_some() {
            return Err(42);
        }
        earlier = Some((all.to_vec(), work.to_vec()));
        Ok(work.iter().map(|r| vec![1.; r.episodes]).collect())
    });
    assert_eq!(bad, Err(Error::Evaluation(42)));
    assert_eq!(search, start);
    let bad = search.step_halving_batch(BUDGET, Rule::Argmax, |all, work| {
        let (actions, previous) = earlier.take().unwrap();
        assert_eq!(all, actions);
        assert_eq!(work.len(), previous.len());
        for (new, old) in work.iter().zip(previous) {
            // Retry the same draws in a fresh root. Late replies to the
            // failed evaluation must not be valid for its replacement.
            assert_ne!(*new, old);
            assert_eq!(
                (new.slot, new.seed, new.first, new.episodes),
                (old.slot, old.seed, old.first, old.episodes)
            );
            assert!(new.scenario_seeds().eq(old.scenario_seeds()));
        }
        Ok::<_, ()>(vec![])
    });
    assert_eq!(bad, Err(Error::ScoreCount));
    let invalid = search.step_halving(
        HalvingBudget {
            finalists: 1,
            ..BUDGET
        },
        |_, _| -> Result<_, ()> { panic!() },
    );
    assert_eq!(invalid, Err(Error::InvalidPolicy));
    for (score, err) in [
        (None, sampled::Error::InvalidConfig),
        (Some(f64::NAN), sampled::Error::InvalidUtility),
    ] {
        let invalid = search.step_halving(BUDGET, |_, r| {
            Ok::<_, ()>(score.map_or_else(Vec::new, |v| vec![v; r.episodes]))
        });
        assert_eq!(invalid, Err(Error::Halving(err)));
    }
    assert_eq!(search, start);
}
