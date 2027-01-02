//! Empirical returns at a fixed depth on game trees.

use super::*;
use crate::_testing::Bounded;
use crate::root::Error;
use std::num::NonZeroU32;

#[test]
fn replay_descends_past_a_chance_node_with_no_prediction() {
    let search = tree(Tree(Dice::new(1)), 176, vec![]);
    let out = search.outcome();
    let roll = out.root_node().edge(RISKY).unwrap().child.unwrap();
    assert_eq!(roll.evaluation(), None);
    let short = out.replay_horizon(NonZeroU32::MIN).unwrap();
    let full = out.replay_horizon(NonZeroU32::MAX).unwrap();
    assert_eq!(short.len(), 4);
    assert_eq!(full.len(), 4);
    for (a, b) in short.iter().zip(&full) {
        let edge = out.root_node().edge(a.action).unwrap();
        assert_eq!(a.action, b.action);
        assert_eq!(a.visits, edge.visits);
        assert_eq!(a.value, ZeroSum(0.));
        assert!((b.value.0 - edge.value().unwrap().0).abs() < 1e-12);
    }
    assert!(full.iter().any(|b| b.value.0 != 0.));
}

#[test]
fn replay_needs_unique_descendants_only_in_the_visited_prefix() {
    let search = tree(Line::<true>(0), 96, vec![]);
    let out = search.outcome();
    let short = out.replay_horizon(NonZeroU32::MIN).unwrap();
    assert_eq!(short.len(), 2);
    for branch in short {
        // Root action one has zero discount and a paid terminal.
        assert_eq!(
            branch.value,
            ZeroSum(if branch.action == 1 { 1.5 } else { 1. })
        );
    }
    let short_pair = out.replay_horizons([NonZeroU32::MIN; 2]).unwrap();
    assert_eq!(short_pair.len(), 2);
    assert_eq!(out.replay_horizon(NonZeroU32::MAX), Err(Error::NoDecision));
    assert_eq!(
        out.replay_horizons([NonZeroU32::MIN, NonZeroU32::MAX]),
        Err(Error::NoDecision)
    );
}

#[derive(Clone)]
struct Forced(u8);

impl Game for Forced {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, actions: &mut Vec<u8>) {
        match self.0 {
            0 => actions.push(0),
            1 => actions.extend([0, 1]),
            _ => {}
        }
    }
    fn play(&mut self, _: u8) {
        self.0 += 1;
    }
    fn outcome(&self) -> Option<ZeroSum> {
        (self.0 == 2).then_some(ZeroSum(0.5))
    }
}

#[test]
fn replay_keeps_raw_predictions_until_the_child_is_proven() {
    for n in [2, 96] {
        let mut search = Search::new(
            Bounded(Forced(0)),
            Config {
                search_single_action: true,
                ..Config::default()
            },
        );
        search.begin(Spec::halving(n)).unwrap();
        run(&mut search, 1, &mut Uniform);
        let out = search.outcome();
        let edge = out.root_node().edge(0).unwrap();
        assert_eq!(edge.value(), Some(ZeroSum(0.5)));
        assert_eq!(edge.proof().is_some(), n > 2);
        let short = out.replay_horizon(NonZeroU32::MIN).unwrap();
        let full = out.replay_horizon(NonZeroU32::MAX).unwrap();
        let bounded =
            crate::root::TreeRule::from(crate::root::Rule::GREEDY).with_horizon(NonZeroU32::MIN);
        assert_eq!(out.revalue(bounded).unwrap(), short);
        // One terminal worth 0.5 narrows the child's interval.
        // Until proven, the original zero prediction still gets one vote.
        assert_eq!(short[0].value, ZeroSum(if n > 2 { 0.5 } else { 0. }));
        assert_eq!(full[0].value, ZeroSum(if n > 2 { 0.5 } else { 0.25 }));
    }
}

#[test]
fn replay_horizons_preserve_each_column_with_rewards_and_chance() {
    use crate::_testing::paid::PaidZeroSum;
    let panel = [5, 2, u32::MAX, 1, 2, 4, 6, 3].map(|d| NonZeroU32::new(d).unwrap());
    for seed in 1..=8 {
        for chance in [true, false] {
            let search = tree(PaidZeroSum::new(seed, 7, 4, chance), 300, vec![]);
            let out = search.outcome();
            let many = out.replay_horizons(panel).unwrap();
            for (col, depth) in panel.into_iter().enumerate() {
                let single = out.replay_horizon(depth).unwrap();
                assert_eq!(single.len(), many.len());
                for (a, b) in single.into_iter().zip(&many) {
                    assert_eq!(a.action, b.action);
                    assert_eq!(a.visits, b.visits);
                    assert_eq!(a.value.0.to_bits(), b.value[col].0.to_bits());
                }
            }
        }
    }
}

#[test]
fn replay_and_policy_columns_share_predictions_and_label_the_same_reached_actions() {
    use crate::root::{Rule, TreePolicy, TreeProfile, TreeRule};
    let first = TreeRule::empirical(NonZeroU32::MIN);
    let long = TreeRule::empirical(NonZeroU32::MAX);
    let greedy = TreeRule::from(Rule::GREEDY);
    for invalid in [
        first.with_trace_decay(0.9),
        first.with_prior_coverage(),
        TreeRule {
            decision: Rule::GREEDY.into(),
            ..first
        },
    ] {
        assert_eq!(invalid.check_parameters(), Err(Error::InvalidRule));
    }
    assert_eq!(
        TreeProfile::new(first, long).check_parameters(),
        Err(Error::InvalidRule)
    );
    let search = tree(Line::<false>(0), 96, vec![]);
    let out = search.outcome();
    let mixed = out.revalue_many([first, greedy, long, first]).unwrap();
    let plain = out.revalue(greedy).unwrap();
    let replay = out
        .replay_horizons([NonZeroU32::MIN, NonZeroU32::MAX])
        .unwrap();
    let labels = out
        .tree_targets(TreePolicy::new(first, Rule::GREEDY))
        .unwrap();
    for ((row, simple), pair) in mixed.iter().zip(plain).zip(&replay) {
        assert_eq!(row.action, simple.action);
        assert_eq!(row.action, pair.action);
        let [a, b] = pair.value;
        assert_eq!(row.values, [a, simple.value, b, a]);
        let estimate = out
            .tree_estimate(TreePolicy::new(first, Rule::GREEDY), Some(row.action))
            .unwrap();
        assert_eq!(estimate.q, a);
        assert_eq!(Some(estimate.value), labels.value);
    }
    assert_eq!(labels.value, Some(ZeroSum(1.5)));
}

#[test]
fn different_policies_share_the_same_prefix_without_evaluating_hidden_replies() {
    use crate::root::{Rule, TreeProfile, TreeRule};
    let search = tree(Line::<false>(0), 96, vec![]);
    let out = search.outcome();
    let deep = TreeRule::from(Rule::GREEDY)
        .with_prior_coverage()
        .with_trace_decay(0.75);
    let short = TreeRule::from(Rule::Elite(99)).with_horizon(NonZeroU32::MIN);
    assert!(out.revalue(TreeRule::from(Rule::Elite(99))).is_err());
    assert_eq!(
        TreeProfile::new(deep, short).check_parameters(),
        Err(Error::InvalidRule)
    );
    let two = deep.with_horizon(NonZeroU32::new(2).unwrap());
    let cases = [
        two,
        short,
        deep,
        short,
        TreeRule::empirical(NonZeroU32::MIN),
    ];
    let columns = out.revalue_many(cases).unwrap();
    for (i, rule) in cases.into_iter().enumerate() {
        for (row, plain) in columns.iter().zip(out.revalue(rule).unwrap()) {
            assert_eq!(row.action, plain.action);
            assert_eq!(row.visits, plain.visits);
            assert_eq!(row.values[i], plain.value);
        }
    }
    assert_eq!(out.revalue(short), out.replay_horizon(NonZeroU32::MIN));
    assert_eq!(
        out.revalue(deep),
        out.revalue(deep.with_horizon(NonZeroU32::MAX))
    );
}

#[test]
fn a_policy_boundary_waits_for_a_prediction_across_chance_nodes() {
    use crate::root::{Rule, TreeRule};
    let search = tree(Tree(Dice::new(1)), 176, vec![]);
    let out = search.outcome();
    let deep = TreeRule::from(Rule::Argmax);
    let short = deep.with_horizon(NonZeroU32::MIN);
    let local = out.revalue(short).unwrap();
    assert_eq!(local, out.replay_horizon(NonZeroU32::MIN).unwrap());
    let many = out.revalue_many([short, deep]).unwrap();
    for ((row, a), b) in many.iter().zip(local).zip(out.revalue(deep).unwrap()) {
        assert_eq!(row.values, [a.value, b.value]);
    }
}
