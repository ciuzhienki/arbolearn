use super::*;
use crate::search::EdgeView;

type Pair = GeneralSum<2>;

fn decision(parent: u32) -> Prediction<u32, u8, Pair> {
    Prediction::Decision {
        handle: parent,
        player: if parent == 0 { 0 } else { 1 },
        value: GeneralSum([1., 3.]),
        actions: vec![0, 1],
        priors: vec![1., 1.],
    }
}

struct TwoMoves;

impl Evaluator<u32, u8, Pair> for TwoMoves {
    fn evaluate(&mut self, batch: &[&Input<u32, u8>], out: &mut Vec<Transition<u32, u8, Pair>>) {
        for input in batch {
            let (child, reward, discount) = if input.parent == 0 {
                (
                    decision(1),
                    GeneralSum([2., -3.]),
                    if input.action == 0 { 0.5 } else { 0. },
                )
            } else {
                let payoff = if input.action == 0 {
                    [4., 0.]
                } else {
                    [0., 6.]
                };
                (Prediction::Terminal(GeneralSum(payoff)), Pair::zero(), 1.)
            };
            out.push(Transition {
                child,
                reward,
                discount,
            });
        }
    }
}

#[test]
fn fixed_coordinates_include_prediction_decision_and_terminal_contributions() {
    let mut tree = ModelSearch::new(&decision(0), Config::default()).unwrap();
    let reference = |&n: &u32, _: EdgeView<'_, u8, Pair>| {
        Ok::<_, ()>((
            n + 1,
            if n == 0 {
                GeneralSum([2., 2.])
            } else {
                Pair::zero()
            },
        ))
    };
    assert!(tree.outcome().explain(&0, reference).unwrap().is_empty());
    tree.begin(deterministic(128)).unwrap();
    single(&mut tree, &mut TwoMoves, 1, || false).unwrap();
    let out = tree.outcome();
    let mut calls = 0;
    let rows = out
        .explain(&0, |n, edge| {
            calls += 1;
            reference(n, edge)
        })
        .unwrap();
    assert_eq!(calls + 1, out.node_count());
    assert_eq!(rows.len(), 2);
    for row in rows {
        assert!(row.max_residual < 1e-12);
        assert_eq!(row.chance, Pair::zero());
        if row.action == 0 {
            assert_eq!(row.reference, GeneralSum([3., -2.]));
            let child = out.root_node().edge(0).unwrap().child.unwrap();
            let n = child.visits() as f64;
            assert!(child.edges().all(|e| e.visits > 0));
            // Player 1 prefers the payoff [0, 6]. Its baseline is zero at a terminal.
            assert_eq!(row.greedy, GeneralSum([2., 0.]));
            assert!(
                (row.predictions.0[0]
                    - (2. * child.edge(0).unwrap().visits as f64 - 0.5) / (1. + n))
                    .abs()
                    < 1e-13
            );
            assert!((row.choices.0[1] + n / (1. + n)).abs() < 1e-13);
            assert!(
                (row.predictions.0[1]
                    - (0.5 + 3. * child.edge(1).unwrap().visits as f64) / (1. + n))
                    .abs()
                    < 1e-13
            );
        } else {
            assert_eq!(row.q, GeneralSum([2., -3.]));
            assert_eq!((row.choices, row.predictions), (Pair::zero(), Pair::zero()));
            assert_eq!(row.greedy, row.q);
        }
    }
}

#[test]
fn a_failed_reference_can_retry_and_a_horizon_keeps_the_live_value() {
    let mut tree =
        ModelSearch::new_with_horizon(&decision(0), Config::default(), NonZeroU32::MIN).unwrap();
    tree.begin(deterministic(16)).unwrap();
    single(&mut tree, &mut TwoMoves, 1, || false).unwrap();
    let out = tree.outcome();
    assert_eq!(
        out.explain(&(), |_, _| Err("missing")),
        Err(ExplainError::Reference("missing"))
    );
    assert_eq!(
        out.explain(&(), |_, _| Ok::<_, ()>(((), GeneralSum([0., f64::NAN])))),
        Err(ExplainError::NonFinite)
    );
    let rows = out
        .explain(&(), |_, edge| {
            assert!(edge.child.unwrap().bootstrapped());
            assert_eq!(tree.node_handle(edge.child.unwrap()), None);
            Ok::<_, ()>(((), Pair::zero()))
        })
        .unwrap();
    let row = rows.iter().find(|r| r.action == 0).unwrap();
    assert_eq!(row.predictions, GeneralSum([0.5, 1.5]));
    assert_eq!(row.choices, Pair::zero());
    assert_eq!(row.reconstructed(), row.q);
    assert_eq!(row.greedy, row.q);
}

#[test]
fn revalue_interior_decisions_according_to_their_own_player() {
    use crate::root::{Error, Rule};
    let mut tree = ModelSearch::new(&decision(0), Config::default()).unwrap();
    assert_eq!(tree.outcome().revalue(Rule::GREEDY), Err(Error::NoVisits));
    tree.begin(deterministic(128)).unwrap();
    single(&mut tree, &mut TwoMoves, 1, || false).unwrap();
    let out = tree.outcome();
    let before = out.training_targets();
    let greedy = out.revalue(Rule::GREEDY).unwrap();
    assert_eq!(greedy[0].value, GeneralSum([2., 0.]));
    assert_eq!(greedy[1].value, GeneralSum([2., -3.]));
    let uniform = out.revalue(Rule::EpsilonGreedy(1.)).unwrap();
    assert_eq!(uniform[0].value, GeneralSum([3., -1.5]));
    let visited = out.revalue(Rule::Visits).unwrap();
    let child = out.root_node().edge(0).unwrap().child.unwrap();
    let p = child.edge(0).unwrap().visits as f64 / child.visits() as f64;
    assert!((visited[0].value.0[0] - (2. + 2. * p)).abs() < 1e-12);
    assert!((visited[0].value.0[1] + 3. * p).abs() < 1e-12);
    assert_eq!(visited[0].visits, out.root_node().edge(0).unwrap().visits);
    assert_eq!(out.revalue(Rule::Elite(3)), Err(Error::InvalidRule));
    let policy = crate::root::TreePolicy::new(Rule::EpsilonGreedy(1.), Rule::Argmax);
    let labels = out.tree_targets(policy).unwrap();
    assert_eq!(labels, Rule::Argmax.targets(0, uniform.clone()).unwrap());
    for (branch, &(a, p)) in uniform.iter().zip(&labels.policy) {
        let read = out.tree_estimate(policy, Some(a)).unwrap();
        assert_eq!(
            (Some(read.value), read.q, read.probability),
            (labels.value, branch.value, p)
        );
    }
    let end = out.tree_estimate(policy, None).unwrap();
    assert_eq!(Some(end.value), labels.value);
    assert_eq!(end.probability, 0.);
    assert_eq!(out.training_targets(), before);

    let mut spec = deterministic(0);
    spec.exclude.push(0);
    spec.statistics = Statistics::Extend;
    tree.begin(spec).unwrap();
    let active = tree.outcome().revalue(Rule::GREEDY).unwrap();
    assert_eq!(active, [greedy[1]]);
    assert_eq!(
        tree.outcome().tree_estimate(policy, Some(0)),
        Err(Error::NoVisits)
    );
}

#[test]
fn replacing_live_predictions_keeps_visits_terminals_and_handles() {
    let mut tree = ModelSearch::new(&decision(0), Config::default()).unwrap();
    let other = ModelSearch::new(&decision(99), Config::default()).unwrap();
    tree.begin(deterministic(128)).unwrap();
    single(&mut tree, &mut TwoMoves, 1, || false).unwrap();
    let out = tree.outcome();
    let root = out.root_node();
    assert_eq!(tree.node_handle(root), tree.root_handle());
    assert_eq!(other.node_handle(root), None);
    assert_eq!(tree.node_handle(other.outcome().root_node()), None);
    let before = out.training_targets();
    let mut changed = 0;
    let rows = out
        .explain(&(), |_, edge| {
            let node = edge.child.unwrap();
            let reference = if let Some(handle) = tree.node_handle(node) {
                assert_eq!(*handle, 1);
                changed += 1;
                GeneralSum([7., -5.])
            } else {
                assert!(node.evaluation().is_none());
                node.value().unwrap()
            };
            Ok::<_, ()>(((), reference))
        })
        .unwrap();
    assert_eq!(changed, 2);
    for row in rows {
        let predicted = row.with_reference_values();
        let n = row.visits as f64;
        let d = if row.action == 0 { 0.5 } else { 0. };
        // Only the first evaluation of a branch changes. The terminal
        // payoffs and the zero-discount action are independent controls.
        let expected = row.q.plus_scaled(GeneralSum([6., -8.]), d / n);
        for p in 0..2 {
            assert!((predicted.of(p) - expected.of(p)).abs() < 1e-12);
        }
    }
    assert_eq!(before, out.training_targets());
    assert!(tree.take_released().is_empty());
    tree.advance(0).unwrap();
    assert_eq!(tree.node_handle(tree.outcome().root_node()), Some(&1));
}

#[test]
fn replay_stops_at_the_requested_prediction_and_keeps_the_first_payment() {
    use crate::root::Error;
    use std::num::NonZeroU32;
    let mut tree = ModelSearch::new(&decision(0), Config::default()).unwrap();
    let one = NonZeroU32::MIN;
    assert_eq!(tree.outcome().replay_horizon(one), Err(Error::NoVisits));
    tree.begin(deterministic(128)).unwrap();
    single(&mut tree, &mut TwoMoves, 1, || false).unwrap();
    let out = tree.outcome();
    let before = out.training_targets();
    let early = out.replay_horizon(one).unwrap();
    assert_eq!(early[0].value, GeneralSum([2.5, -1.5]));
    assert_eq!(early[1].value, GeneralSum([2., -3.]));
    let deep = out.replay_horizon(NonZeroU32::new(2).unwrap()).unwrap();
    assert_eq!(deep, out.replay_horizon(NonZeroU32::MAX).unwrap());
    assert_ne!(deep[0].value, early[0].value);
    assert_eq!(out.replay_horizons([]), Err(Error::Dimensions));
    let many = out
        .replay_horizons([NonZeroU32::MAX, one, one, NonZeroU32::MAX])
        .unwrap();
    for ((row, shallow), full) in many.iter().zip(&early).zip(&deep) {
        assert_eq!(row.action, shallow.action);
        assert_eq!(row.visits, full.visits);
        assert_eq!(
            row.value,
            [full.value, shallow.value, shallow.value, full.value]
        );
    }
    for (first, last) in early.iter().zip(&deep) {
        let edge = out.root_node().edge(first.action).unwrap();
        assert_eq!((first.action, first.visits), (last.action, edge.visits));
        assert_eq!(first.visits, last.visits);
        for (q, original) in last.value.0.into_iter().zip(edge.value().unwrap().0) {
            assert!((q - original).abs() < 1e-12);
        }
    }
    assert_eq!(before, out.training_targets());
    let mut spec = deterministic(0);
    spec.exclude.push(0);
    spec.statistics = Statistics::Extend;
    tree.begin(spec).unwrap();
    assert_eq!(tree.outcome().replay_horizon(one).unwrap(), [early[1]]);
}

#[test]
fn rescore_decisions_once_for_distinct_return_rules_without_changing_the_tree() {
    use crate::root::{Error, Rule, TreeRule};
    use std::num::NonZeroU32;

    let mut tree = ModelSearch::new(&decision(0), Config::default()).unwrap();
    tree.begin(deterministic(128)).unwrap();
    single(&mut tree, &mut TwoMoves, 1, || false).unwrap();
    let out = tree.outcome();
    let before = out.training_targets();
    let greedy = TreeRule::from(Rule::GREEDY);
    let rules = [
        greedy,
        greedy.with_trace_decay(0.),
        greedy.with_horizon(NonZeroU32::MIN),
        TreeRule::empirical(NonZeroU32::MAX),
        greedy.with_trace_decay(0.25),
        greedy,
    ];
    let original = out.revalue_many(rules).unwrap();
    let mut called = Vec::new();
    let revised = out
        .revalue_with_predictions(rules, |node, old| {
            assert_eq!(old, GeneralSum([1., 3.]));
            assert_eq!(tree.node_handle(node), Some(&1));
            assert!(!called.contains(&node.id()));
            called.push(node.id());
            Ok(GeneralSum([7., -5.]))
        })
        .unwrap();
    assert_eq!(called.len(), 2);
    for (row, raw) in revised.iter().zip(original.iter()) {
        assert_eq!(
            (row.estimate, row.prior, row.visits),
            (raw.estimate, raw.prior, raw.visits)
        );
        assert_eq!(row.values[0], raw.values[0]);
        assert_eq!(row.values[5], raw.values[0]);
        let d = if row.action == 0 { 0.5 } else { 0. };
        let delta = GeneralSum([6., -8.]);
        for (k, share) in [(1, 1.), (2, 1.), (3, 1. / row.visits as f64), (4, 0.75)] {
            let expected = raw.values[k].plus_scaled(delta, d * share);
            for player in 0..2 {
                assert!((row.values[k].of(player) - expected.of(player)).abs() < 1e-12);
            }
        }
    }
    assert_eq!(
        out.revalue_with_predictions([greedy], |_, _| Err(Error::NoDecision)),
        Err(Error::NoDecision)
    );
    // A zero incoming discount or a fully covered greedy read cannot
    // mask a malformed prediction, even for the other player.
    assert_eq!(
        out.revalue_with_predictions([greedy], |_, _| Ok(GeneralSum([0., f64::NAN]))),
        Err(Error::NonFinite)
    );
    assert_eq!(out.revalue_many(rules).unwrap(), original);
    assert_eq!(out.training_targets(), before);
}

#[test]
fn rescore_bootstraps_after_handles_have_been_released() {
    use crate::root::{Rule, TreeRule};
    use std::num::NonZeroU32;

    let mut tree =
        ModelSearch::new_with_horizon(&decision(0), Config::default(), NonZeroU32::MIN).unwrap();
    tree.begin(deterministic(16)).unwrap();
    single(&mut tree, &mut TwoMoves, 1, || false).unwrap();
    let out = tree.outcome();
    let rules = [
        TreeRule::from(Rule::GREEDY),
        TreeRule::empirical(NonZeroU32::MAX),
    ];
    let rows = out
        .revalue_with_predictions(rules, |node, old| {
            assert_eq!(old, GeneralSum([1., 3.]));
            assert!(node.bootstrapped());
            assert!(tree.node_handle(node).is_none());
            Ok(GeneralSum([8., 4.]))
        })
        .unwrap();
    assert_eq!(rows.len(), 2);
    for row in rows {
        let expected = if row.action == 0 {
            [6., -1.]
        } else {
            [2., -3.]
        };
        assert_eq!(row.values, [GeneralSum(expected); 2]);
    }
}
