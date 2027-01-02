//! Edge reassignment keeps the same tree, predictions and policy evidence.
use super::*;
use crate::{_testing::Bounded, root::Error, utility::Backup};
use std::num::NonZeroU32;

#[test]
fn a_uniform_reward_shift_can_reverse_the_fixed_tree_q_order() {
    use crate::model::{ModelSearch, Prediction, Transition};
    use crate::search::Statistics;

    let decision = |first| Prediction::Decision {
        handle: first,
        player: 0,
        value: 0.,
        actions: vec!['A', 'B'],
        priors: vec![1., 1.],
    };
    let step = |first: bool, action| Transition {
        reward: if first && action == 'B' { -0.125 } else { 0. },
        discount: if first { 0.5 } else { 0. },
        child: if first {
            decision(false)
        } else {
            Prediction::Terminal(0.)
        },
    };
    let config = Config {
        search_single_action: true,
        ..Config::default()
    };
    let mut search = ModelSearch::new(&decision(true), config).unwrap();
    // Expand B first, then give each action one new visit.
    let mut requests = Vec::new();
    for (budget, exclude) in [(1, vec!['A']), (2, vec![])] {
        search
            .begin(Spec {
                noise: Noise::Zero,
                statistics: Statistics::Keep,
                exclude,
                ..Spec::halving(budget)
            })
            .unwrap();
        for _ in 0..budget {
            assert_eq!(search.step(1, &mut requests).placed, 1);
            let request = requests.pop().unwrap();
            let input = request.state;
            search
                .resolve(request.token, &step(input.parent, input.action))
                .unwrap();
        }
    }
    let shift = |edge: Backup<f64>| Backup {
        reward: edge.reward + 1.,
        ..edge
    };
    let out = search.outcome();
    let rows = out
        .try_replay_backups(&(), |_, edge| {
            let paid = edge.backup().unwrap();
            let unit = Backup { reward: 1., ..paid };
            Ok::<_, Error>(((), [paid, unit, shift(paid)]))
        })
        .unwrap();

    // The unit column measures discounted length because all predictions are zero.
    assert_eq!(rows.len(), 2);
    for (row, (action, visits, expected)) in rows
        .iter()
        .zip([('A', 1, [0., 1., 1.]), ('B', 2, [-0.125, 1.25, 1.125])])
    {
        assert_eq!(
            (row.action, row.visits, row.value),
            (action, visits, expected)
        );
        let [q, length, shifted] = row.value;
        assert_eq!(out.root_node().edge(action).unwrap().value(), Some(q));
        assert_eq!(shifted - q, length);
    }
    // Compare Q only. Completing both paths keeps A ahead after the shift.
    let tail = shift(step(false, 'A').backup());
    let full = ['A', 'B'].map(|a| shift(step(true, a).backup()).then(tail).reward);
    assert_eq!(full, [1.5, 1.375]);
}

#[test]
fn shared_paths_match_the_empirical_full_horizon() {
    for rounds in [1, 2, 5] {
        for budget in [24, 243] {
            let search = tree(Tree(Dice::new(rounds)), budget, vec![]);
            let outcome = search.outcome();
            let base = outcome.replay_horizon(NonZeroU32::MAX).unwrap();
            let mut calls = 0;
            let many = outcome
                .try_replay_backups(&0, |&depth, edge| {
                    calls += 1;
                    let paid = edge.backup().unwrap();
                    // Turn the first edge into a direct read of its payment.
                    let once = Backup {
                        discount: 0.,
                        ..paid
                    };
                    Ok::<_, Error>((depth + 1, [paid, once, paid]))
                })
                .unwrap();
            assert!(calls > many.len());
            assert_eq!(many.len(), base.len());
            for (row, expected) in many.iter().zip(&base) {
                let actual = outcome.root_node().edge(row.action).unwrap();
                assert_eq!(row.action, expected.action);
                assert_eq!(row.visits, expected.visits);
                assert_eq!(row.value[0], expected.value);
                assert_eq!(row.value[1], actual.backup().unwrap().reward);
                assert_eq!(row.value[2], expected.value);
            }
            assert_eq!(outcome.replay_horizon(NonZeroU32::MAX).unwrap(), base);
        }
    }
}

#[test]
fn external_state_and_edge_remapping_stay_on_their_path() {
    let search = tree(Line::<false>(0), 96, vec![]);
    let out = search.outcome();
    let mut calls = 0;
    let mut seen = 0;
    let scores = out
        .try_replay_backups(&Line::<false>(0), |state, edge| {
            calls += 1;
            let mut child = *state;
            child.play(edge.action);
            let (reward, discount) = state.reward(edge.action);
            let original = Backup { reward, discount };
            assert_eq!(edge.backup(), Some(original));
            let other = if state.0 == 1 {
                seen += 1;
                Backup {
                    reward: ZeroSum(3.),
                    discount: 0.,
                }
            } else {
                original
            };
            Ok::<_, Error>((child, [original, other]))
        })
        .unwrap();
    assert_eq!((calls, seen), (4, 2));
    let paid = scores.iter().find(|b| b.action == 1).unwrap();
    assert_eq!(paid.value, [ZeroSum(1.5); 2]);
    let changed = scores.iter().find(|b| b.action == 0).unwrap();
    assert!(changed.value[1].0 > changed.value[0].0);
    let n = changed.visits as f64;
    assert!((changed.value[1].0 - (1. + 0.5 * 3. * (n - 1.) / n)).abs() < 1e-12);
}

#[test]
fn fails_closed_on_invalid_models_without_affecting_the_tree() {
    let search = tree(Tree(Dice::new(2)), 96, vec![1]);
    let out = search.outcome();
    let before = out.replay_horizon(NonZeroU32::MAX).unwrap();
    assert_eq!(before.len(), 3);
    assert_eq!(
        out.try_replay_backups(&(), |_, _| Ok::<_, Error>(((), []))),
        Err(Error::Dimensions)
    );
    for (reward, discount, expected) in [
        (0., 1.1, Error::InvalidRule),
        (f64::NAN, 0., Error::NonFinite),
    ] {
        let step = Backup {
            reward: ZeroSum(reward),
            discount,
        };
        assert_eq!(
            out.try_replay_backups(&(), |_, e| Ok::<_, Error>((
                (),
                [e.backup().unwrap(), step]
            ))),
            Err(expected)
        );
    }
    let result = out.try_replay_backups(&0, |&d, e| {
        if d > 0 {
            return Err(Error::NoVisits);
        }
        Ok((d + 1, [e.backup().unwrap()]))
    });
    assert_eq!(result, Err(Error::NoVisits));
    assert_eq!(out.replay_horizon(NonZeroU32::MAX).unwrap(), before);
    let masked = out
        .try_replay_backups(&(), |_, e| Ok::<_, Error>(((), [e.backup().unwrap()])))
        .unwrap();
    assert_eq!(masked.len(), 3);
    assert!(masked.iter().all(|edge| edge.action != 1));

    let shared = tree(Line::<true>(0), 96, vec![]);
    let bounded = tree(Bounded(Tree(Dice::new(2))), 96, vec![]);
    assert_eq!(
        shared
            .outcome()
            .try_replay_backups(&(), |_, e| Ok::<_, Error>(((), [e.backup().unwrap()]))),
        Err(Error::NoDecision)
    );
    assert_eq!(
        bounded
            .outcome()
            .try_replay_backups(&(), |_, e| Ok::<_, Error>(((), [e.backup().unwrap()]))),
        Err(Error::NoDecision)
    );
}
