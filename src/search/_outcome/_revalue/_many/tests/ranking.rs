//! Compare learned and relative scores on exported slots and retained trees.

use super::{Error, Othello, PriorUpdate, PriorValue, Rule, Tree, TreeRule, tree};

#[test]
fn rank_fixed_slots_on_the_actor_coordinate_and_keep_the_critic() {
    use crate::search::{RevaluedAction, TreeSelector};
    use crate::utility::GeneralSum;
    let slot = |action, estimate| RevaluedAction {
        action,
        visits: 2,
        prior: 0.1,
        estimate: GeneralSum(estimate),
        values: [GeneralSum([3., -2.]), GeneralSum([0., 9.])],
    };
    let a = slot(3, [1., 1.]);
    let b = slot(5, [2., 0.]);
    let read = TreeSelector::new(
        [Rule::Visits.into(), Rule::GREEDY.into()],
        Rule::Argmax,
        |x| x.estimate + x.values[1] + 3. * f64::from(x.played),
    );
    assert_eq!(a.evidence(1, Some(5)).unwrap().values, [-2., 9.]);
    let view = read.evaluate_slots(1, Some(5), [a, b]).unwrap();
    assert_eq!(view.targets().policy, vec![(3, 0.), (5, 1.)]);
    assert_eq!(view.estimate(Some(3)).unwrap().q.0, [3., -2.]);
    assert_eq!(view.estimate(None).unwrap().value.0, [3., -2.]);
    assert_eq!(view.estimate(Some(4)), Err(Error::NoVisits));
    assert_eq!(read.evaluate_slots(2, None, [a]), Err(Error::NoDecision));
    assert_eq!(read.evaluate_slots(0, None, [a, a]), Err(Error::Dimensions));
    assert_eq!(read.evaluate_slots(0, None, [b, a]), Err(Error::Dimensions));
    assert_eq!(
        read.evaluate_slots::<GeneralSum<2>>(0, None, []),
        Err(Error::NoVisits)
    );
    let mut invalid = a;
    invalid.values[1].0[0] = f64::INFINITY;
    assert_eq!(
        read.evaluate_slots(1, None, [invalid]),
        Err(Error::NonFinite)
    );
    invalid = a;
    invalid.prior = -1.;
    assert_eq!(
        read.evaluate_slots(0, None, [invalid]),
        Err(Error::InvalidRule)
    );
    invalid = a;
    invalid.visits = 0;
    assert_eq!(
        read.evaluate_slots(0, None, [invalid]),
        Err(Error::NoVisits)
    );
}

#[cfg(feature = "rl")]
#[test]
fn linear_profile_scores_replay_the_collected_columns_and_keep_the_first_payoff() {
    use crate::{
        rl::linear::{Linear, tree as inputs},
        search::TreeSelector,
    };
    let game = tree(Tree(Othello::new()), 256);
    let out = game.outcome();
    let rules = inputs::profiles();
    let [a, b, c, d, e] = rules;
    let repeated = [a, a, b, c, b, d, a, e, e];
    let columns = out.tree_evidence_profiles(rules).unwrap();
    let extended = out
        .tree_evidence_profiles(inputs::coverage_profiles())
        .unwrap();
    assert_eq!(extended.len(), columns.len());
    for ((slot, row), (action, richer)) in columns.iter().zip(extended) {
        assert_eq!(*slot, action);
        assert_eq!(
            inputs::profile_features(*row),
            inputs::coverage_features(richer)[..9]
        );
    }
    let short = out.tree_evidence(inputs::rules()).unwrap();
    let long = out.tree_evidence_profiles(repeated).unwrap();
    assert_eq!(columns.len(), short.len());
    assert_eq!(columns.len(), long.len());
    for (((action, row), (short_action, s)), (long_action, extra)) in
        columns.iter().zip(short).zip(long)
    {
        assert_eq!(*action, short_action);
        assert_eq!(*action, long_action);
        let [a, b, c, d, e] = row.values;
        assert_eq!(extra.values, [a, a, b, c, b, d, a, e, e]);
        assert_eq!(inputs::profile_features(*row)[..7], inputs::features(s));
    }
    let model =
        Linear::from_weights([[0.], [0.], [0.], [0.], [0.], [0.], [0.], [2.], [-1.]]).unwrap();
    let root = Rule::Boltzmann(0.8);
    let actual = out
        .evaluate_tree(inputs::profile_selector(&model, root))
        .unwrap();
    let reference = TreeSelector::from_profiles([a, d, e], root, |x| {
        let [_, own, others] = x.values;
        2. * own - others
    });
    assert_eq!(actual, out.evaluate_tree(reference).unwrap());
    let mut slopes = [[0.]; 12];
    slopes[9..].copy_from_slice(&[[1.], [2.], [-1.]]);
    let larger = Linear::from_weights(slopes).unwrap();
    let [_, _, _, _, _, all, own, others] = inputs::coverage_profiles();
    let expected = TreeSelector::from_profiles([a, all, own, others], root, |x| {
        let [_, covered, active, replies] = x.values;
        covered + 2. * active - replies
    });
    assert_eq!(
        out.evaluate_tree(inputs::coverage_selector(&larger, root))
            .unwrap(),
        out.evaluate_tree(expected).unwrap()
    );
}

#[test]
fn relative_scores_compare_regrets_without_changing_the_critic() {
    use crate::search::{RevaluedAction, TreeSelector};
    let rule = TreeRule::from(Rule::Argmax);
    let absolute = TreeSelector::new([rule; 2], Rule::Argmax, |e| e.values[0].min(e.values[1]));
    let relative = absolute.relative_to_best();
    let rows = |a: f64, b: f64| {
        [[100., 0.], [98., 7.], [91., 9.]]
            .into_iter()
            .enumerate()
            .map(move |(action, [x, y])| RevaluedAction {
                action,
                visits: 1,
                prior: 1.,
                estimate: -0.75,
                values: [x + a, y + b],
            })
    };
    let raw = absolute.evaluate_slots(0, None, rows(0., 0.)).unwrap();
    assert_eq!(raw.value(), 91.);
    for (a, b) in [(0., 0.), (-128., 32.), (1024., -2048.)] {
        // Worst regrets 9, 2, 9. The middle action is never first in either scenario. The first scenario supplies the actual payoff.
        let result = relative.evaluate_slots(0, Some(0), rows(a, b)).unwrap();
        assert_eq!(result.value(), 98. + a);
        assert_eq!(result.estimate(Some(1)).unwrap().probability, 1.);
        assert_eq!(result.estimate(Some(0)).unwrap().q, 100. + a);
    }
    let mut extremes = rows(0., 0.).collect::<Vec<_>>();
    extremes[0].values[1] = f64::MAX;
    extremes[1].values[1] = -f64::MAX;
    let ignore_second =
        TreeSelector::new([rule; 2], Rule::Argmax, |e| e.values[0]).relative_to_best();
    assert_eq!(
        ignore_second.evaluate_slots(0, None, extremes).err(),
        Some(Error::NonFinite)
    );
}

#[test]
fn relative_selection_uses_the_same_visited_actions_at_all_horizons() {
    use crate::search::TreeSelector;
    let game = tree(Tree(Othello::new()), 256);
    let out = game.outcome();
    let deep = TreeRule::from(Rule::GREEDY);
    let rules = [deep, deep.with_horizon(std::num::NonZeroU32::MIN)];
    let rows = out.tree_evidence(rules).unwrap();
    let best: [f64; 2] = std::array::from_fn(|i| {
        rows.iter()
            .map(|(_, row)| row.values[i])
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let root = PriorUpdate::new(0.8).with_value(PriorValue::Transfer);
    let expected = TreeSelector::new(rules, root, |e| {
        let [x, y] = e.values;
        (x - best[0]).min(y - best[1]) + e.estimate + f64::from(e.played)
    });
    let relative = TreeSelector::new(rules, root, |e| {
        e.values[0].min(e.values[1]) + e.estimate + f64::from(e.played)
    })
    .relative_to_best();
    let a = out.evaluate_tree(expected).unwrap();
    let b = out.evaluate_tree(relative).unwrap();
    assert_eq!(a.targets(), b.targets());
    assert_eq!(a.cost(), b.cost());
    for (action, _) in rows {
        assert_eq!(a.estimate(Some(action)), b.estimate(Some(action)));
    }
}
