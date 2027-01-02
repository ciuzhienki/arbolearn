use super::super::{End, Episode, report, select_by_return};
use super::*;

fn trials(seed: u64, values: impl IntoIterator<Item = f64>) -> Report {
    report(
        values
            .into_iter()
            .map(|reward| Episode {
                reward,
                steps: 1,
                end: End::Terminated,
            })
            .collect(),
        seed,
        10,
    )
}

fn budget(episodes: u32, finalists: u32) -> HalvingBudget {
    HalvingBudget {
        episodes,
        initial_rounds: 1,
        finalists,
    }
}

#[test]
fn one_phase_preserves_exact_means_order_and_first_ties() {
    let cases = [
        vec![0., 0., 0.],
        vec![1e20, 1., -1e20],
        vec![1., -1e20, 1e20],
    ];
    let expected = select_by_return(cases.clone(), |x| Ok::<_, ()>(trials(23, x.clone()))).unwrap();
    let chosen = select_by_halving(cases, 23, budget(9, 3), |x, seed, n| {
        assert_eq!((seed, n), (23, 3));
        Ok::<_, ()>(trials(seed, x.clone()))
    })
    .unwrap();
    assert_eq!(chosen.index, 1);
    assert_eq!(expected.choice, chosen.choice);
    let actual = chosen
        .evidence
        .root()
        .policy
        .iter()
        .map(|a| a.mean)
        .collect::<Vec<_>>();
    assert_eq!(actual, expected.means);
}

// The first controller has the lower return. A favorable draw seen by
// that controller alone would reverse the choice without pairing.
#[test]
fn an_incomplete_last_pass_uses_the_shared_scenario_correction() {
    let result = select_by_halving([1, 2], 17, budget(5, 2), |&x, seed, n| {
        Ok::<_, ()>(trials(
            seed,
            (0..n).map(|i| f64::from(x) + if i == 2 { 30. } else { 0. }),
        ))
    })
    .unwrap();
    assert_eq!(result.evidence.root().best_mean_slot(), Some(0));
    assert_eq!(result.index, 1);
    assert_eq!(result.choice, 2);
    assert_eq!(result.evidence.slots(), [0, 1]);
}

#[test]
fn deterministic_scores_keep_the_best_across_phase_boundaries() {
    for n in 1..=11 {
        for minimum in [1, n.min(2), n] {
            for episodes in 2 * n..=6 * n + 1 {
                let start = u64::MAX;
                let mut count = 0;
                let mut calls = std::collections::BTreeSet::new();
                let config = HalvingBudget {
                    initial_rounds: 2,
                    ..budget(episodes, minimum)
                };
                let result = select_by_halving(0..n, start, config, |&x, seed, k| {
                    assert!(k > 0);
                    assert!(calls.insert((x, seed)), "one call per candidate per phase");
                    count += k;
                    Ok::<_, ()>(trials(seed, std::iter::repeat_n(f64::from(x), k)))
                })
                .unwrap();
                assert_eq!(count, episodes as usize);
                assert_eq!(result.choice, n - 1);
                assert!(result.evidence.slots().len() >= minimum as usize);
                let root = result.evidence.root();
                assert_eq!(root.policy.iter().map(|x| x.visits).sum::<u32>(), episodes);
                for (a, m) in root.policy.iter().enumerate() {
                    assert_eq!(m.action, a);
                    assert!(m.visits >= 2);
                    assert_eq!(m.mean, a as f64);
                    assert_eq!(m.probability, f64::from(m.visits) / f64::from(episodes));
                }
            }
        }
    }
}

#[test]
fn reject_infeasible_plans_before_the_first_rollout() {
    let never =
        |_: &u32, _: u64, _: usize| -> Result<Report, ()> { panic!("unexpected evaluation") };
    for b in [
        budget(2, 1),
        budget(6, 0),
        budget(8, 4),
        HalvingBudget {
            initial_rounds: 0,
            ..budget(6, 2)
        },
        HalvingBudget {
            initial_rounds: 3,
            ..budget(8, 2)
        },
    ] {
        assert_eq!(
            select_by_halving(0..3, 11, b, never),
            Err(SelectionError::Schedule(sampled::Error::InvalidConfig))
        );
    }
    assert_eq!(
        select_by_halving([], 11, budget(3, 1), never),
        Err(SelectionError::Empty)
    );
}

#[test]
fn bound_candidate_generation_by_the_cost_of_initial_coverage() {
    let plan = HalvingBudget {
        episodes: 11,
        initial_rounds: 4,
        finalists: 2,
    };
    let never =
        |_: &u32, _: u64, _: usize| -> Result<Report, ()> { panic!("unexpected evaluation") };
    let invalid = Err(SelectionError::Schedule(sampled::Error::InvalidConfig));
    let mut generated = 0;
    let known = (0..20).inspect(|_| generated += 1);
    assert_eq!(select_by_halving(known, 11, plan, never), invalid);
    let too_few = (0..1).inspect(|_| generated += 1);
    assert_eq!(select_by_halving(too_few, 11, plan, never), invalid);
    assert_eq!(generated, 0);

    // A stream with unknown length must be read once past the two
    // affordable candidates to distinguish a valid plan from overflow.
    let unknown = std::iter::from_fn(|| {
        generated += 1;
        Some(0)
    });
    assert_eq!(select_by_halving(unknown, 11, plan, never), invalid);
    assert_eq!(generated, 3);
    assert_eq!(
        select_by_halving([], 11, budget(0, 0), never),
        Err(SelectionError::Empty)
    );

    // Exactly two candidates fit, including the final partial round.
    let score = |&x: &u32, seed, n| Ok::<_, ()>(trials(seed, std::iter::repeat_n(f64::from(x), n)));
    let mut pair = 0..2;
    let unknown = std::iter::from_fn(|| pair.next());
    let selected = select_by_halving(unknown, 11, plan, score).unwrap();
    assert_eq!(selected, select_by_halving(0..2, 11, plan, score).unwrap());
    assert_eq!(selected.choice, 1);
}

#[test]
fn check_every_validation_report_including_later_phases() {
    for reason in [
        PairError::EpisodeCount,
        PairError::Seed,
        PairError::TimeLimit,
    ] {
        let mut index = None;
        let result = select_by_halving(0..5, 9, budget(40, 2), |&candidate, seed, n| {
            let mut r = trials(seed, std::iter::repeat_n(f64::from(candidate), n));
            if seed != 9 {
                index = Some(candidate as usize);
                match reason {
                    PairError::EpisodeCount => {
                        r.episodes.pop();
                    }
                    PairError::Seed => r.seed = 9,
                    PairError::TimeLimit => r.max_steps = 11,
                    PairError::NonFinite => return Err(()),
                }
            }
            Ok::<_, ()>(r)
        });
        assert_eq!(
            result,
            Err(SelectionError::Incompatible {
                index: index.unwrap(),
                error: reason
            })
        );
    }
    let result = select_by_halving(0..5, 9, budget(40, 2), |&candidate, seed, n| {
        if seed != 9 && candidate == 4 {
            return Err("bad fit");
        }
        Ok(trials(seed, std::iter::repeat_n(f64::from(candidate), n)))
    });
    assert_eq!(
        result,
        Err(SelectionError::Evaluation {
            index: 4,
            error: "bad fit"
        })
    );
}

#[test]
fn a_partial_round_reports_overflow_instead_of_saturating_the_winner() {
    let result = select_by_halving(0..4, 21, budget(6, 4), |&i, seed, count| {
        let values = [1., if i == 0 { 1. } else { -1. }];
        Ok::<_, ()>(trials(
            seed,
            values.into_iter().take(count).map(|x| x * f64::MAX),
        ))
    });
    assert!(matches!(
        result,
        Err(SelectionError::Schedule(sampled::Error::InvalidUtility))
    ));
}
