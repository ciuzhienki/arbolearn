//! Compare equality and ordering checks on the same evaluator outputs.

use super::*;
use crate::game::ZeroSum;
use crate::search::Noise;

fn decision<A>(actions: Vec<A>) -> Prediction<u32, A, ZeroSum> {
    Prediction::Decision {
        handle: 0,
        player: 0,
        value: ZeroSum(0.0),
        priors: vec![1.0; actions.len()],
        actions,
    }
}

fn chance(actions: &[u32]) -> Prediction<u32, u32, ZeroSum> {
    Prediction::Chance {
        handle: 1,
        value: ZeroSum(0.25),
        outcomes: actions.iter().map(|&a| (a, f64::from(a % 5))).collect(),
    }
}

fn permuted(n: u32) -> Vec<u32> {
    (0..n).map(|i| i * 499 % n).collect()
}

#[test]
fn equality_only_actions_still_work() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Key(u8);

    let root = decision(vec![Key(5), Key(1)]);
    let s = ModelSearch::new(&root, Config::default()).unwrap();
    assert_eq!(s.outcome().played_action(), Some(Key(5)));
    let duplicate = decision(vec![Key(4), Key(2), Key(4)]);
    assert_eq!(
        ModelSearch::new(&duplicate, Config::default()).unwrap_err(),
        Error::DuplicateAction
    );
}

#[test]
fn duplicate_checks_leave_prior_ties_and_chance_weights_in_order() {
    for mut actions in [
        (1..=128).collect(),
        (1..=128).rev().collect(),
        permuted(128),
    ] {
        for root in [decision(actions.clone()), chance(&actions)] {
            let mut reference = ModelSearch::new(&root, Config::default()).unwrap();
            let mut ordered = ModelSearch::new_ordered(&root, Config::default()).unwrap();
            for search in [&mut reference, &mut ordered] {
                search
                    .begin(Spec {
                        noise: Noise::Zero,
                        exclude: (0..512)
                            .step_by(3)
                            .rev()
                            .chain([14, 5, 14, 1, 9999, 0, 7])
                            .collect(),
                        ..Spec::halving(32)
                    })
                    .unwrap();
            }
            assert_eq!(ordered.outcome().actions(), reference.outcome().actions());
            assert_eq!(
                ordered.outcome().played_action(),
                reference.outcome().played_action()
            );
            let mut left = Vec::new();
            let mut right = Vec::new();
            reference.step(16, &mut left);
            ordered.step(16, &mut right);
            assert_eq!(
                left.iter().map(|r| r.state).collect::<Vec<_>>(),
                right.iter().map(|r| r.state).collect::<Vec<_>>(),
            );
        }
        actions.push(actions[1]);
        for root in [decision(actions.clone()), chance(&actions)] {
            assert_eq!(
                ModelSearch::new_ordered(&root, Config::default()).unwrap_err(),
                Error::DuplicateAction
            );
        }
    }
}

#[test]
fn invalid_recurrent_outputs_can_be_retried_after_advancing() {
    let root = decision(permuted(64));
    let mut search = ModelSearch::new_ordered(&root, Config::default()).unwrap();
    search.advance(0).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let token = requests[0].token;
    let transition = |child| Transition {
        reward: ZeroSum(0.0),
        discount: 1.0,
        child,
    };
    let mut actions = permuted(128);
    actions.push(0);
    for bad in [decision(actions.clone()), chance(&actions)] {
        assert_eq!(
            search.resolve(token, &transition(bad)),
            Err(Error::DuplicateAction)
        );
        assert_eq!(search.pending_requests(), 1);
        assert!(search.take_released().is_empty());
        assert!(search.root_handle().is_none());
    }
    actions.pop();
    search
        .resolve(token, &transition(chance(&actions)))
        .unwrap();
    assert_eq!(search.take_released(), [0]);
    assert_eq!(search.root_handle(), Some(&1));
    assert!(search.drained());
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn prediction_validation_cost() {
    use std::hint::black_box;
    use std::time::Instant;

    for n in [8u32, 64, 1024, 8192] {
        for (case, actions) in [("ascending", (0..n).collect()), ("shuffled", permuted(n))] {
            let root = decision(actions);
            let trials = (32_768 / n).max(4);
            let mut samples = [Vec::new(), Vec::new()];
            for i in [0, 1, 1, 0, 0, 1, 1, 0, 0, 1] {
                let constructor = if i == 0 {
                    ModelSearch::new
                } else {
                    ModelSearch::new_ordered
                };
                let start = Instant::now();
                for _ in 0..trials {
                    black_box(constructor(black_box(&root), Config::default()).unwrap());
                }
                samples[i].push(start.elapsed().as_nanos() / u128::from(trials));
            }
            for values in &mut samples {
                values.sort_unstable();
            }
            eprintln!(
                "{n} {case}: {} ns by equality, {} ns by order per root",
                samples[0][2], samples[1][2]
            );
        }
    }
}
