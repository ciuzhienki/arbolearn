use super::*;
use crate::root::{Branch, Error as RootError, Rule};

fn outcome(n: usize) -> Outcome<Vec<usize>> {
    Outcome {
        policy: (0..n)
            .map(|i| Move {
                action: vec![i % 5, i % 2],
                mean: (i % 7) as f64 - 4.,
                visits: 1 + (i % 9) as u32,
                // Reweighting reads the actual counts and scores.
                probability: 0.,
            })
            .collect(),
        information_sets: 1,
        edges: n,
    }
}

#[test]
fn borrowed_scores_match_owned_branches_across_the_scratch_threshold() {
    for n in [1, 3, 31, 63, 64, 65, 128] {
        let sample = outcome(n);
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::Argmax,
            Rule::Elite(n.min(4)),
            Rule::EpsilonGreedy(0.15),
            Rule::Boltzmann(0.7),
        ] {
            let reference = rule
                .targets(
                    0,
                    sample.policy.iter().map(|m| Branch {
                        action: m.action.clone(),
                        value: m.mean,
                        visits: u64::from(m.visits),
                    }),
                )
                .unwrap();
            let mut policy = vec![f64::NAN; n];
            let value = sample.write_targets(rule, &mut policy).unwrap();
            assert_eq!(Some(value), reference.value);
            assert_eq!(
                policy,
                reference.policy.iter().map(|(_, p)| *p).collect::<Vec<_>>()
            );
            assert_eq!(sample.targets_with(rule).unwrap(), reference);
        }
        assert_eq!(sample, outcome(n));
    }
}

#[test]
fn writing_targets_does_not_clone_or_validate_action_labels() {
    struct Label;
    let mut sample = Outcome {
        information_sets: 1,
        edges: 2,
        policy: [(-f64::MAX, 1), (f64::MAX, 3)]
            .map(|(mean, visits)| Move {
                action: Label,
                mean,
                visits,
                probability: 0.,
            })
            .into(),
    };
    assert_eq!(sample.best_slot(), Some(1));
    assert!(sample.sample_slot(&mut Rng::new(8)).is_some());
    let mut row = [0.; 2];
    let value = sample.write_targets(Rule::Visits, &mut row).unwrap();
    assert_eq!(row, [0.25, 0.75]);
    assert!(value.is_finite() && value > 0.);
    let backup = row;
    assert_eq!(
        sample.write_targets(Rule::Elite(3), &mut row),
        Err(RootError::InvalidRule)
    );
    assert_eq!(
        sample.write_targets(Rule::Argmax, &mut row[..1]),
        Err(RootError::Dimensions)
    );
    sample.policy.iter_mut().for_each(|m| m.visits = 0);
    assert_eq!(
        sample.write_targets(Rule::Visits, &mut row),
        Err(RootError::NoVisits)
    );
    sample.policy[1].mean = f64::NAN;
    assert_eq!(
        sample.write_targets(Rule::GREEDY, &mut row),
        Err(RootError::NonFinite)
    );
    assert_eq!(row, backup);
    assert_eq!(
        outcome(0).write_targets(Rule::Visits, &mut []),
        Err(RootError::NoDecision)
    );
}

#[test]
fn slot_reads_handle_owned_actions_visit_ties_and_empty_roots() {
    let mut out = outcome(4);
    for m in &mut out.policy {
        m.visits = 1;
        m.probability = 0.25;
    }
    assert_eq!(out.best_slot(), Some(3));
    assert_eq!(out.best().as_ref(), Some(&out.policy[3].action));
    let best = out.recommended_targets().unwrap();
    assert_eq!(best.policy[3], (out.policy[3].action.clone(), 1.));
    assert_eq!(best.value, Some(out.policy[3].mean));
    assert_eq!(out.empirical_value(), Some(-2.5));
    assert_eq!(
        out.training_targets(),
        out.targets_with(Rule::Visits).unwrap()
    );
    let mut slots = Rng::new(4);
    let mut moves = slots.clone();
    for _ in 0..64 {
        let i = out.sample_slot(&mut slots).unwrap();
        assert_eq!(out.sample(&mut moves).as_ref(), Some(&out.policy[i].action));
    }
    assert_eq!(slots, moves);
    out.policy.clear();
    assert_eq!(out.best_slot(), None);
    assert_eq!(out.best_mean_slot(), None);
    assert_eq!(out.empirical_value(), None);
    assert_eq!(out.sample_slot(&mut slots), None);
    assert_eq!(slots, moves);
}

#[test]
fn empirical_reference_survives_repeated_slots_zero_weights_and_rejected_reads() {
    use crate::root::{PriorUpdate, PriorValue, prior_targets};
    // Deliberately different from normalized counts. External empirical
    // policies may have been produced by a mixed strategy.
    let mut sample = outcome(6);
    sample.policy[4].action = sample.policy[0].action.clone();
    let weights = [0.5, 0., 0.25, 0., 0.125, 0.125];
    for (m, &p) in sample.policy.iter_mut().zip(&weights) {
        m.probability = p;
    }
    let original = sample.clone();
    for update in [
        PriorUpdate::new(0.),
        PriorUpdate::new(20.).with_max_kl(0.1),
        PriorUpdate::reverse_kl(2.).with_value(PriorValue::Soft),
        PriorUpdate::reverse_kl(2.).with_max_kl(0.1),
    ] {
        let reference = prior_targets(
            0,
            sample
                .policy
                .iter()
                .map(|m| Branch::new(m.action.clone(), m.mean)),
            &weights,
            update,
        )
        .unwrap();
        assert_eq!(sample.targets_with(update).unwrap(), reference);
        assert_eq!(sample, original);
    }
    let mut out = [42.; 6];
    for p in [f64::NAN, -1., f64::INFINITY] {
        sample.policy[2].probability = p;
        assert!(
            sample
                .write_targets(PriorUpdate::new(1.), &mut out)
                .is_err()
        );
        assert_eq!(out, [42.; 6]);
        assert!(sample.targets_with(Rule::Argmax).is_ok());
    }
    sample = original;
    let bad = PriorUpdate::reverse_kl(1.).with_value(PriorValue::Transfer);
    assert!(sample.write_targets(bad, &mut out).is_err());
    assert_eq!(out, [42.; 6]);
}

#[test]
fn visit_ties_use_the_best_observed_score_then_the_earliest_slot() {
    let mut out = outcome(4);
    for (m, v) in out.policy.iter_mut().zip([-1., -0., 0., -2.]) {
        m.visits = 1;
        m.mean = v;
        m.probability = 0.25;
    }
    assert_eq!(out.best_slot(), Some(1));
    assert_eq!(out.best_mean_slot(), Some(1));
    assert_eq!(out.recommended_targets().unwrap().policy[1].1, 1.);
    out.policy[3].visits = 2;
    assert_eq!(out.best_slot(), Some(3));
    assert_eq!(out.best_mean_slot(), Some(1));
}

#[test]
fn a_nonfinite_mean_invalidates_even_a_losing_proposal() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for slot in 0..3 {
            let mut out = outcome(3);
            out.policy[slot].mean = bad;
            assert_eq!(out.best_slot(), None);
            assert_eq!(out.best_mean_slot(), None);
            assert_eq!(out.best(), None);
            for target in [crate::root::Target::Recommended, Rule::Argmax.into()] {
                assert_eq!(out.evaluate_target(target), Err(RootError::NonFinite));
            }
        }
    }
}

#[test]
fn known_wins_require_a_valid_player_and_a_complete_row() {
    let mut root = Guess {
        bit: 1,
        reveal: true,
        turn: Turn::Decision(ZeroSum::PLAYERS),
    };
    let mut out = Outcome {
        policy: [0, 1]
            .map(|action| Move {
                action,
                visits: 1,
                mean: 1.,
                probability: 0.5,
            })
            .into(),
        information_sets: 1,
        edges: 2,
    };
    assert_eq!(out.best_known(&root, 1.), None);
    root.turn = Turn::Decision(1);
    assert_eq!(out.best_known(&root, 1.), Some(1));
    // The immediate win cannot bypass validation of another slot.
    out.policy[0].mean = f64::NAN;
    assert_eq!(out.best_known(&root, 1.), None);
}
