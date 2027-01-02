mod backups;
mod horizon;

use crate::_testing::{
    Tree, Uniform,
    dice::{Dice, HOLD, RISKY},
};
use crate::game::{Game, ZeroSum};
use crate::search::{_tests::run, Config, Noise, Search, Spec};

#[derive(Clone, Copy)]
struct Line<const SHARE: bool>(u8);

impl<const SHARE: bool> Game for Line<SHARE> {
    type Action = u8;
    type Utility = ZeroSum;
    const REWARDS: bool = true;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, actions: &mut Vec<u8>) {
        if self.0 < 2 {
            actions.extend([0, 1]);
        }
    }

    fn play(&mut self, a: u8) {
        self.0 = if self.0 == 0 && a == 1 { 3 } else { self.0 + 1 };
    }

    fn reward(&self, a: u8) -> (ZeroSum, f64) {
        match (self.0, a) {
            (0, 0) => (ZeroSum(1.), 0.5),
            (0, 1) => (ZeroSum(1.5), 0.),
            _ => (ZeroSum(-f64::from(a)), 1.),
        }
    }

    fn outcome(&self) -> Option<ZeroSum> {
        (self.0 >= 2).then_some(ZeroSum(2.))
    }

    fn key(&self) -> Option<u128> {
        SHARE.then_some(u128::from(self.0))
    }
}

fn tree<G: Game<Utility = ZeroSum, Action = u8>>(game: G, n: u32, exclude: Vec<u8>) -> Search<G> {
    let mut search = Search::new(game, Config::default());
    search
        .begin(Spec {
            noise: Noise::Zero,
            exclude,
            ..Spec::halving(n)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    search
}

#[test]
fn prediction_decisions_and_terminals_use_the_discounted_visit_weights() {
    let s = tree(Line::<false>(0), 96, vec![]);
    let root = s.outcome();
    let next = root.root_node().edge(0).unwrap().child.unwrap();
    let misses = next.edge(1).unwrap().visits as f64;
    assert!(misses > 0.);
    let divisor = 1. + next.visits() as f64;
    let q = root.value_breakdown(0, 0, |_| Some(2.)).unwrap();
    assert_eq!(q.reference, 2.);
    assert_eq!(q.nodes, 3);
    assert_eq!(q.prediction, -1. / divisor);
    assert_eq!(q.decisions, [-0.5 * misses / divisor, 0.]);
    assert_eq!(q.boundary, 0.);
    assert_eq!(q.chance, 0.);
    assert!(q.residual().abs() < 1e-12);

    // Alter only the reference at terminals. The gap moves between two terms.
    let alt = root
        .value_breakdown(0, 0, |game| Some(if game.0 == 2 { 1. } else { 2. }))
        .unwrap();
    assert_eq!(alt.estimate, q.estimate);
    assert!((alt.boundary - 0.5 * (divisor - 1.) / divisor).abs() < 1e-12);
    assert!(alt.residual().abs() < 1e-12);
    let short = root
        .value_breakdown(1, 0, |_| panic!("zero continuation"))
        .unwrap();
    assert_eq!(short.reference, 1.5);
    assert_eq!(short.nodes, 0);
    assert_eq!(short.residual(), 0.);
}

#[test]
fn chance_and_move_effects_change_sign_with_the_viewpoint() {
    let s = tree(Tree(Dice::new(1)), 160, vec![]);
    let mut next = Dice::new(1);
    next.play(RISKY);
    let root = s.outcome();
    let q = root
        .value_breakdown(RISKY, 0, |d| Some(d.0.expectimax()))
        .unwrap();
    let other = root
        .value_breakdown(RISKY, 1, |d| Some(-d.0.expectimax()))
        .unwrap();
    assert_eq!(q.reference, next.expectimax());
    assert!(q.decisions[1] > 0.);
    assert_eq!(q.decisions[0], 0.);
    assert_eq!(other.estimate, -q.estimate);
    assert_eq!(other.prediction, -q.prediction);
    assert_eq!(other.decisions[1], -q.decisions[1]);
    assert!(q.residual().abs() < 1e-12);
    assert!(other.residual().abs() < 1e-12);
    // Changing the chance reference alone must leave the reported Q intact.
    let altered = root
        .value_breakdown(RISKY, 0, |d| {
            Some(d.0.expectimax() + f64::from(d.0 == next))
        })
        .unwrap();
    assert_eq!(altered.estimate, q.estimate);
    assert!(altered.chance < q.chance);
    assert!(altered.residual().abs() < 1e-12);
}

#[test]
fn rejects_hidden_or_unvisited_actions_invalid_references_and_merged_states() {
    let s = tree(Tree(Dice::new(1)), 40, vec![HOLD]);
    let root = s.outcome();
    for a in [HOLD, 77] {
        assert!(root.value_breakdown(a, 0, |_| panic!()).is_none());
    }
    let s = tree(Line::<false>(0), 20, vec![]);
    let root = s.outcome();
    assert!(root.value_breakdown(0, 2, |_| panic!()).is_none());
    for bad in [None, Some(f64::NAN), Some(f64::INFINITY)] {
        assert!(root.value_breakdown(0, 0, |_| bad).is_none());
        assert!(
            root.value_breakdown(0, 0, |g| if g.0 == 2 { bad } else { Some(2.) })
                .is_none()
        );
    }
    let s = tree(Line::<true>(0), 96, vec![]);
    assert!(s.outcome().value_breakdown(0, 0, |_| Some(2.)).is_none());
    let s = tree(Line::<false>(0), 0, vec![]);
    assert!(s.outcome().value_breakdown(0, 0, |_| panic!()).is_none());
}

#[test]
fn game_and_model_readouts_share_chance_weights_and_player_coordinates() {
    use crate::root::{Error, Rule};
    let s = tree(Tree(Dice::new(1)), 176, vec![]);
    let out = s.outcome();
    let before = out.training_targets();
    let reference = out
        .explain(&Dice::new(1), |state, edge| {
            let mut next = *state;
            next.play(edge.action);
            Ok::<_, ()>((next, ZeroSum(next.expectimax())))
        })
        .unwrap();
    let revised = out.revalue(Rule::GREEDY).unwrap();
    assert_eq!(reference.len(), 4);
    for row in reference {
        let breakdown = out
            .value_breakdown(row.action, 0, |s| Some(s.0.expectimax()))
            .unwrap();
        assert_eq!(row.reference.0, breakdown.reference);
        assert_eq!(row.q.0, breakdown.estimate);
        assert!((row.predictions.0 - breakdown.prediction - breakdown.boundary).abs() < 1e-12);
        assert!((row.choices.0 - breakdown.decisions.iter().sum::<f64>()).abs() < 1e-12);
        assert!((row.chance.0 - breakdown.chance).abs() < 1e-12);
        assert!(row.max_residual < 1e-12);
        let b = revised.iter().find(|b| b.action == row.action).unwrap();
        assert_eq!(b.visits, row.visits);
        assert!((b.value.0 - row.greedy.0).abs() < 1e-12);
    }
    assert_eq!(out.training_targets(), before);
    let s = tree(Line::<true>(0), 96, vec![]);
    assert_eq!(s.outcome().revalue(Rule::GREEDY), Err(Error::NoDecision));
    assert_eq!(
        s.outcome()
            .explain(&(), |_, _| Ok::<_, ()>(((), ZeroSum(0.)))),
        Err(crate::search::ExplainError::Incomplete)
    );
}

#[cfg(feature = "rl")]
#[test]
fn fresh_game_scorers_use_observation_order_and_require_a_visit_per_slot() {
    use crate::rl::{
        Discrete, Policy,
        control::{Scorer, ValuePolicy},
        planning::{PlanError, Planner},
    };
    use crate::rng::Rng;
    use crate::root::Rule;
    let first = Discrete::new(Line::<false>(0), [1, 0]);
    let second = Discrete::new(Line::<false>(0), [0]);
    let mut teacher = Planner::new(Uniform, 80);
    teacher.spec.noise = Noise::Zero;
    let mut default = Planner::new(Uniform, 80).revalued(Rule::GREEDY, 17);
    assert_eq!(default.scores(&[&second]), Err(PlanError::NoAction));
    teacher.config.search_single_action = true;
    let summary = teacher
        .inspect([(17, &first), (17, &second)], |_, tree| {
            tree.revalue(Rule::GREEDY)
        })
        .unwrap();
    assert_eq!(summary[0].as_ref().unwrap().len(), 2);
    assert_eq!(summary[1].as_ref().unwrap().len(), 1);
    let mut scorer = teacher.revalued(Rule::GREEDY, 17);
    let batch = scorer.scores(&[&first, &second]).unwrap();
    assert_eq!(batch[0].values, [(1, ZeroSum(1.5)), (0, ZeroSum(2.))]);
    assert_eq!(batch[1].values, [(0, ZeroSum(2.))]);
    let mut actor = ValuePolicy::new(scorer, Rule::GREEDY);
    assert_eq!(actor.act(&first, &mut Rng::new(1)).unwrap().action, 0);
    let mut partial = Planner::new(Uniform, 1).revalued(Rule::GREEDY, 17);
    assert_eq!(partial.scores(&[&first]), Err(PlanError::NoAction));
}

#[test]
fn custom_backup_keeps_root_order_uses_child_summaries_once_and_skips_exclusions() {
    use crate::root::{Branch, Error};
    let s = tree(Tree(Dice::new(1)), 96, vec![HOLD]);
    let out = s.outcome();
    let before = out.actions();
    let mut seen = Vec::new();
    let result = out
        .try_fold_branches(|edge, node, summaries: &[Branch<u8, Vec<u32>>]| {
            assert!(edge.visits > 0);
            assert_eq!(edge.child.unwrap().id(), node.id());
            let visited = node.touched_edges().filter(|e| e.visits > 0);
            assert_eq!(
                visited.map(|e| (e.action, e.visits)).collect::<Vec<_>>(),
                summaries
                    .iter()
                    .map(|b| (b.action, b.visits))
                    .collect::<Vec<_>>()
            );
            assert!(!seen.contains(&node.id()));
            seen.push(node.id());
            let mut ids = summaries
                .iter()
                .flat_map(|b| b.value.iter().copied())
                .collect::<Vec<_>>();
            ids.push(node.id());
            Ok::<_, Error>(ids)
        })
        .unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(
        result
            .iter()
            .map(|b| (b.action, b.visits))
            .collect::<Vec<_>>(),
        before
            .iter()
            .filter(|s| s.action != HOLD)
            .map(|s| (s.action, u64::from(s.visits)))
            .collect::<Vec<_>>()
    );
    assert!(seen.len() > result.len());
    assert_eq!(
        result.into_iter().flat_map(|b| b.value).collect::<Vec<_>>(),
        seen
    );
    assert_eq!(out.actions(), before);
}

#[test]
fn custom_backup_can_fail_and_rejects_unknown_or_shared_continuations() {
    use crate::root::Error;
    let s = tree(Line::<false>(0), 96, vec![]);
    let mut called = 0;
    let res = s.outcome().try_fold_branches(|_, _, _| {
        called += 1;
        Err::<(), _>(Error::NonFinite)
    });
    assert_eq!(called, 1);
    assert_eq!(res, Err(Error::NonFinite));
    let s = tree(Line::<true>(0), 96, vec![]);
    let res = s.outcome().try_fold_branches(|_, _, _| Ok::<_, Error>(()));
    assert_eq!(res, Err(Error::NoDecision));
    let s = tree(Line::<false>(0), 0, vec![]);
    let res = s.outcome().try_fold_branches(|_, _, _| Ok::<_, Error>(()));
    assert_eq!(res, Err(Error::NoVisits));
}

#[cfg(feature = "rl")]
#[test]
fn tree_policies_reuse_interior_backups_in_every_query_and_both_planners() {
    use crate::rl::{
        ActionEvaluator, ActionQuery, Discrete, Policy,
        control::ActionProbability,
        planning::{GameModel, Planner, Play},
        reanalyze,
    };
    use crate::rng::Rng;
    use crate::root::{Rule, TreePolicy};

    let obs = Discrete::new(Line::<false>(0), [1, 0]);
    let single = Discrete::new(Line::<false>(0), [0]);
    let mut teacher = Planner::new(Uniform, 96).with_rule(Rule::Elite(99));
    teacher.spec.noise = Noise::Zero;
    teacher.config.search_single_action = true;
    teacher.play = Play::Mode;
    let raw = teacher.search_batch([(97, &obs)]).unwrap();
    let root = raw[0].outcome();
    let rules = TreePolicy::new(Rule::GREEDY, Rule::Argmax);
    let labels = root.tree_targets(rules).unwrap();
    assert_eq!(labels.value, Some(ZeroSum(2.)));
    assert_ne!(root.root_node().edge(0).unwrap().value(), labels.value);
    let mut game = teacher.with_tree_policy(rules);
    let input = [(97, &obs), (31, &single)];
    let rows = reanalyze(&mut game, input).unwrap();
    assert_eq!(rows[0].info, labels);
    assert_eq!(rows[0].action, 0);
    assert_eq!(rows[1].info.policy, [(0, 1.)]);
    assert_eq!(game.act(&obs, &mut Rng::new(97)).unwrap(), rows[0]);
    assert_eq!(game.action_probability(&obs, &rows[0], &1), Some(0.));
    let queries = [Some(&0), Some(&1), None].map(|action| ActionQuery {
        seed: 97,
        observation: &obs,
        action,
    });
    let expected = game.evaluate_actions(&queries).unwrap();
    assert_eq!(expected[0].q, ZeroSum(2.));
    assert_eq!(expected[1].q, ZeroSum(1.5));
    assert_eq!(expected[1].probability, 0.);
    assert!(expected.iter().all(|item| item.value == ZeroSum(2.)));

    let mut replay = game.inner.map_evaluator(GameModel::new);
    let mut model = replay.recurrent().with_tree_policy(rules);
    assert_eq!(reanalyze(&mut model, input).unwrap(), rows);
    assert_eq!(model.act(&obs, &mut Rng::new(97)).unwrap(), rows[0]);
    assert_eq!(model.evaluate_actions(&queries).unwrap(), expected);
}

#[cfg(feature = "rl")]
#[test]
fn tree_policies_accept_partial_coverage_and_preserve_failed_streams() {
    use crate::rl::{
        ActionEvaluator, ActionQuery, Discrete, Policy,
        control::ActionProbability,
        planning::{PlanError, Planner, Play},
    };
    use crate::rng::Rng;
    use crate::root::{Rule, TreePolicy};
    let obs = Discrete::new(Line::<false>(0), [0, 1]);
    let mut planner = Planner::new(Uniform, 1).with_tree_policy(TreePolicy::PREDICTED);
    planner.inner.play = Play::Improved;
    let mut rng = Rng::new(29);
    let row = planner.act(&obs, &mut rng).unwrap();
    assert_eq!(row.info.policy, [(row.action, 1.)]);
    let omitted = 1 - row.action;
    assert_eq!(planner.action_probability(&obs, &row, &omitted), Some(0.));
    let query = |action| ActionQuery {
        seed: 29,
        observation: &obs,
        action,
    };
    assert_eq!(
        planner.evaluate_actions(&[query(Some(&omitted))]),
        Err(PlanError::NoAction)
    );
    let live = planner
        .evaluate_actions(&[query(Some(&row.action))])
        .unwrap();
    assert_eq!(live[0].probability, 1.);
    assert_eq!(Some(live[0].value), row.info.value);
    let mut before = rng.clone();
    planner.policy.root = Rule::Elite(2);
    assert_eq!(planner.act(&obs, &mut rng), Err(PlanError::InvalidPolicy));
    assert_eq!(rng.next_u64(), before.next_u64());
}

#[test]
fn revalued_priors_follow_the_surviving_visited_actions() {
    use crate::root::{Error, Rule, TreeReadout, TreeRule, prior_targets};
    for (budget, exclude) in [(0, vec![]), (1, vec![]), (17, vec![HOLD]), (151, vec![])] {
        let search = tree(Tree(Dice::new(1)), budget, exclude);
        let out = search.outcome();
        let before = out.training_targets();
        let rule = TreeRule::from(Rule::GREEDY).with_trace_decay(0.5);
        let edges: Vec<_> = out.available_edges().filter(|e| e.visits > 0).collect();
        if edges.is_empty() {
            assert_eq!(
                out.tree_targets(TreeReadout::prior(rule, 2.)),
                Err(Error::NoVisits)
            );
            continue;
        }
        let priors = edges.iter().map(|e| e.prior).collect::<Vec<_>>();
        let arms = out.revalue(rule).unwrap();
        let player = search.root_state().to_move();
        use crate::root::PriorUpdate;
        for beta in [
            0.0.into(),
            1.0.into(),
            10.0.into(),
            PriorUpdate::new(10.).with_max_kl(0.05),
        ] {
            let actual = out.tree_targets(TreeReadout::prior(rule, beta)).unwrap();
            assert_eq!(
                actual,
                prior_targets(player, arms.clone(), &priors, beta).unwrap()
            );
            assert!(
                actual
                    .policy
                    .iter()
                    .map(|(a, _)| *a)
                    .eq(edges.iter().map(|e| e.action))
            );
        }
        assert_eq!(out.training_targets(), before);
    }
}

#[cfg(feature = "rl")]
#[test]
fn prior_and_revalued_q_match_across_game_model_collection_and_queries() {
    use crate::rl::{
        ActionEvaluator, ActionQuery, Discrete, Policy,
        control::ActionProbability,
        planning::{GameModel, Planner, Play},
        reanalyze,
    };
    use crate::rng::Rng;
    use crate::root::{Rule, TreeReadout};
    let obs = Discrete::new(Line::<false>(0), [1, 0]);
    let mut teacher = Planner::new(Uniform, 96);
    teacher.spec.noise = Noise::Zero;
    teacher.play = Play::Improved;
    let readout = TreeReadout::prior(Rule::GREEDY, 2. * 2.0_f64.ln());
    let raw = teacher.search_batch([(97, &obs)]).unwrap();
    let labels = raw[0].outcome().tree_targets(readout).unwrap();
    let mut game = teacher.with_tree_policy(readout);
    let rows = reanalyze(&mut game, [(97, &obs)]).unwrap();
    assert_eq!(rows[0].info, labels);
    let queries = [Some(&0), Some(&1), None].map(|action| ActionQuery {
        seed: 97,
        observation: &obs,
        action,
    });
    let expected = game.evaluate_actions(&queries).unwrap();
    assert_eq!(expected[0].q, ZeroSum(2.));
    assert_eq!(expected[1].q, ZeroSum(1.5));
    for (i, probability) in [2. / 3., 1. / 3.].into_iter().enumerate() {
        let reported = game.action_probability(&obs, &rows[0], &(i as u8)).unwrap();
        assert!((reported - probability).abs() < 1e-14);
        assert_eq!(expected[i].probability, reported);
    }
    assert!(expected.iter().all(|e| Some(e.value) == labels.value));
    let update = crate::root::PriorUpdate::new(2. * 2_f64.ln())
        .with_value(crate::root::PriorValue::Transfer);
    let soft = TreeReadout::prior(Rule::GREEDY, update);
    game.policy = soft;
    let priced = game
        .evaluate_action_costs(&queries)
        .unwrap()
        .into_rows()
        .collect::<Vec<_>>();
    let kl = (2. * (4_f64 / 3.).ln() + (2_f64 / 3.).ln()) / 3.;
    for (i, &(row, cost)) in priced.iter().enumerate() {
        assert_eq!(row.q, expected[i].q);
        assert_eq!(row.probability, expected[i].probability);
        assert_eq!(cost, priced[0].1);
        assert!((cost.apply(ZeroSum(0.)).unwrap().0 + kl / (2. * 2_f64.ln())).abs() < 1e-14);
        assert_eq!(cost.apply(expected[i].value).unwrap(), row.value);
    }
    let mut replay = game.inner.map_evaluator(GameModel::new);
    let mut model = replay.recurrent().with_tree_policy(readout);
    assert_eq!(model.act(&obs, &mut Rng::new(97)).unwrap(), rows[0]);
    assert_eq!(model.evaluate_actions(&queries).unwrap(), expected);
    model.policy = soft;
    assert!(
        model
            .evaluate_action_costs(&queries)
            .unwrap()
            .into_rows()
            .eq(priced)
    );
    model.policy = TreeReadout::prior(Rule::Visits, f64::NAN);
    let mut rng = Rng::new(97);
    let before = rng.clone();
    assert!(model.act(&obs, &mut rng).is_err());
    assert_eq!(rng, before);
    assert!(model.evaluate_actions(&queries).is_err());
}

#[cfg(feature = "rl")]
mod charged;
