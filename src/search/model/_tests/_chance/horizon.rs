use super::*;
use std::num::NonZeroU32;

#[test]
fn replay_keeps_the_afterstate_once_and_conditions_on_the_covered_mass() {
    for budget in [1, 2, 3, 32, 128] {
        let model = Partial::default();
        let mean = model.afterstate;
        let t = tree(budget, model);
        let out = t.outcome();
        let early = out.replay_horizon(NonZeroU32::MIN).unwrap();
        assert_eq!(early[0].visits, u64::from(budget));
        assert_eq!(
            early[0].value,
            GeneralSum([2. + 0.5 * mean.0[0], -1. + 0.5 * mean.0[1]])
        );
        let full = out.replay_horizon(NonZeroU32::MAX).unwrap();
        let source = out.root_node().edge(0).unwrap().value().unwrap();
        for (a, b) in full[0].value.0.into_iter().zip(source.0) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}

#[test]
fn afterstate_uses_the_original_prediction_for_the_unseen_mass() {
    use crate::root::TreeRule;
    let t = tree(2, Partial::default());
    let out = t.outcome();
    let rules = [
        TreeRule::empirical(NonZeroU32::MIN),
        Rule::Visits.into(),
        Rule::Visits.with_chance(ChanceBackup::Predicted),
    ];
    let mut calls = 0;
    let changed = out
        .revalue_with_predictions(rules, |node, old| {
            calls += 1;
            assert_eq!(t.node_handle(node), Some(&2));
            assert_eq!(old, GeneralSum([4., -2.]));
            Ok(GeneralSum([8., 2.]))
        })
        .unwrap();
    assert_eq!(calls, 1);
    // The early read takes the unchanged chance prediction. The
    // observed read conditions on the visited outcome. Completion
    // adds 7/8 of its change to the original afterstate prediction.
    assert_eq!(
        changed[0].values,
        [
            GeneralSum([3.25, -0.375]),
            GeneralSum([4.5, 0.5]),
            GeneralSum([4.125, 0.5]),
        ]
    );
    let shallow = out
        .revalue_with_predictions([rules[0]], |_, _| panic!("past cutoff"))
        .unwrap();
    assert_eq!(shallow[0].values[0], changed[0].values[0]);
}

#[test]
fn changing_the_value_head_never_replaces_a_chance_cutoff() {
    fn replay(search: &ModelSearch<u32, u8, Pair>) -> (Vec<Pair>, Pair) {
        let mut values = Vec::new();
        let actions = search
            .outcome()
            .revalue_with_predictions([crate::root::TreeRule::from(Rule::Visits)], |_, old| {
                values.push(old);
                Ok(Pair::zero())
            })
            .unwrap();
        (values, actions[0].values[0])
    }
    for budget in [1, 2] {
        let horizon = NonZeroU32::new(budget).unwrap();
        let mut pilot = tree(budget, Partial::default());
        let expected = replay(&pilot);
        if budget == 1 {
            assert_eq!(expected, (vec![], GeneralSum([3.25, -0.375])));
        } else {
            // An actual decision below the afterstate remains replaceable.
            assert_eq!(expected.0, vec![GeneralSum([4., -2.])]);
        }
        let mut fixed = ModelSearch::new_with_horizon(
            &decision(0, Pair::zero()),
            Config {
                search_single_action: true,
                ..Config::default()
            },
            horizon,
        )
        .unwrap();
        fixed.begin(deterministic(budget)).unwrap();
        single(&mut fixed, &mut Partial::default(), 1, || false).unwrap();
        assert_eq!(pilot.freeze_horizon().unwrap(), Some(horizon));
        assert_eq!(replay(&pilot), expected);
        assert_eq!(replay(&fixed), expected);
    }
}

#[test]
fn spending_the_last_decision_leaves_the_chance_distribution_live() {
    use crate::search::NodeKind;
    for cached in [false, true] {
        let mut tree = ModelSearch::new(
            &decision(0, Pair::zero()),
            Config {
                search_single_action: true,
                ..Config::default()
            },
        )
        .unwrap();
        tree.horizon.decisions = Some(1);
        let mut model = Partial::default();
        if cached {
            tree.begin(deterministic(1)).unwrap();
            single(&mut tree, &mut model, 1, || false).unwrap();
        }
        assert!(tree.advance(99).is_err());
        assert_eq!(tree.horizon.decisions, Some(1));
        tree.advance(0).unwrap();
        assert_eq!(tree.horizon.decisions, Some(0));
        tree.begin(deterministic(32)).unwrap();
        single(&mut tree, &mut model, 1, || false).unwrap();
        let root = tree.outcome().root_node();
        assert_eq!(root.kind(), NodeKind::Chance);
        let cut = root.edge(0).unwrap().child.unwrap();
        assert!(cut.bootstrapped());
        assert_eq!(cut.value(), Some(model.initial));
        assert!(!root.edge(1).unwrap().child.unwrap().bootstrapped());
        assert_eq!(tree.root_handle(), Some(&1));
        tree.advance(0).unwrap();
        assert!(tree.outcome().root_node().bootstrapped());
        assert_eq!(tree.root_handle(), None);
        let mut handles = tree.into_handles();
        handles.sort_unstable();
        assert_eq!(handles, [0, 1, 2]);
    }
}
