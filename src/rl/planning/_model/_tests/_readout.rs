//! Reading completed trees before the model releases its handles.

use super::*;
use crate::root::Rule;

#[test]
fn revalued_scorers_keep_all_and_only_the_allowed_actions_in_observation_order() {
    use crate::_testing::tictactoe::TicTacToe;
    use crate::driver::Uniform;
    use crate::rl::control::{ValueError, ValuePolicy};
    use crate::rl::{ActionEvaluator, ActionQuery, planning::GameModel};
    use crate::search::{Interior, RootPolicy};

    let obs = Discrete::new(TicTacToe::default(), [7, 1, 3]);
    let mut game = Planner::new(Uniform, 3);
    game.spec.exclude = vec![1];
    game.spec.root = RootPolicy::Interior;
    game.spec.noise = Noise::Zero;
    game.config.interior = Interior::Uct { c: 1. };
    let mut model = game.clone().map_evaluator(GameModel::new);
    let roots = [&obs, &obs];
    let expected = model.one_step().values(&roots).unwrap();
    assert_eq!(
        expected[0].values.iter().map(|x| x.0).collect::<Vec<_>>(),
        [7, 3]
    );
    assert_eq!(
        game.revalued::<TicTacToe>(Rule::GREEDY, 7)
            .scores(&roots)
            .unwrap(),
        expected
    );

    {
        let mut scores = model
            .recurrent()
            .with_horizon(NonZeroU32::MIN)
            .revalued(Rule::GREEDY, 7);
        assert_eq!(scores.scores(&roots).unwrap(), expected);
        let mut policy = ValuePolicy::new(scores, Rule::Argmax);
        let query = |action| ActionQuery {
            seed: 7,
            observation: &obs,
            action,
        };
        assert_eq!(policy.act(&obs, &mut Rng::new(9)).unwrap().action, 7);
        assert_eq!(
            policy.evaluate_actions(&[query(Some(&1))]),
            Err(ValueError::MissingAction)
        );
        assert_eq!(
            policy.evaluate_actions(&[query(Some(&3))]).unwrap()[0].probability,
            0.
        );
    }

    // Excluding one move does not excuse a missing visit on either of the others.
    model.spec.budget = Some(1);
    assert_eq!(
        model.recurrent().revalued(Rule::GREEDY, 7).scores(&roots),
        Err(PlanError::NoAction)
    );
}

#[test]
fn empty_valued_support_has_the_same_error_for_play_and_recorded_actions() {
    use crate::rl::{ActionEvaluator, ActionQuery};
    use crate::root::{BranchRule, PriorUpdate};
    let obs = Discrete::new((), [1, 3]);
    for rule in [
        BranchRule::from(Rule::Argmax),
        Rule::Visits.into(),
        PriorUpdate::new(1.).into(),
    ] {
        let mut planner = Planner::new(Pool::default(), 0).with_rule(rule);
        planner.spec.noise = Noise::Zero;
        let mut rng = Rng::new(7);
        let mut reader = planner.recurrent();
        assert_eq!(reader.act(&obs, &mut rng), Err(PlanError::NoAction));
        assert_eq!(rng, Rng::new(7));
        for action in [Some(&1), None] {
            let query = ActionQuery {
                seed: 7,
                observation: &obs,
                action,
            };
            assert_eq!(reader.evaluate_actions(&[query]), Err(PlanError::NoAction));
        }
        assert!(planner.evaluator.live.is_empty());
    }
}

#[test]
fn evaluate_the_recorded_branch_with_shared_inference_and_no_new_draw() {
    use crate::rl::{ActionEvaluator, ActionQuery};
    let obs = Discrete::new((), [1, 3]);
    let query = |action| ActionQuery {
        seed: 7,
        observation: &obs,
        action,
    };
    let mut planner = Planner::new(Pool::default(), 32);
    planner.spec.noise = Noise::Zero;
    let targets = planner
        .recurrent()
        .with_horizon(NonZeroU32::MIN)
        .evaluate_actions(&[query(Some(&1)), query(None), query(Some(&3))])
        .unwrap();
    assert_eq!(planner.evaluator.initial_batches, [3]);
    assert!(planner.evaluator.live.is_empty());
    assert_eq!(targets[0].q, 1.5);
    assert_eq!(targets[2].q, 3.5);
    assert_eq!(targets[0].value, targets[1].value);
    let policy = planner
        .recurrent()
        .with_horizon(NonZeroU32::MIN)
        .act(&obs, &mut Rng::new(7))
        .unwrap();
    assert_eq!(policy.action, 3);
    assert_eq!(policy.info.value, Some(targets[0].value));
    assert_eq!(policy.info.policy.len(), 2);
    assert!(policy.info.policy.contains(&(1, targets[0].probability)));
    assert!(policy.info.policy.contains(&(3, targets[2].probability)));
    planner.play = Play::Improved;
    let mut teacher = planner.recurrent().with_horizon(NonZeroU32::MIN);
    assert_eq!(
        teacher.evaluate_actions(&[query(Some(&1))]).unwrap(),
        targets[..1]
    );
    assert_eq!(
        teacher.evaluate_actions(&[query(Some(&2))]),
        Err(PlanError::Search(Error::InvalidActions))
    );
    assert!(teacher.evaluate_actions(&[]).unwrap().is_empty());
    assert!(planner.evaluator.live.is_empty());
    planner.evaluator.fault = Fault::MissingChild;
    assert!(
        planner
            .recurrent()
            .evaluate_actions(&[query(Some(&3))])
            .is_err()
    );
    assert!(planner.evaluator.live.is_empty());
}

#[test]
fn inspection_sees_the_same_trees_and_retires_handles_even_if_a_reader_panics() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let a = Discrete::new((), [3, 2]);
    let b = Discrete::new((), [1, 2, 3]);
    let batch = [(9181, &a), (228, &b)];
    let mut planner = Planner::new(Pool::default(), 11);
    assert!(
        planner
            .recurrent()
            .inspect([], |_, _| ())
            .unwrap()
            .is_empty()
    );
    assert!(planner.evaluator.initial_batches.is_empty());
    let (a_target, b_target) = {
        let rows = planner
            .recurrent()
            .inspect(batch, |obs, outcome| {
                for edge in outcome.root_node().edges() {
                    if edge.visits > 0 {
                        let backup = edge.backup().unwrap();
                        assert!(obs.actions.contains(&edge.action));
                        assert_eq!(backup.reward, f64::from(edge.action));
                        assert_eq!(backup.discount, 0.5);
                        assert_eq!(
                            Some(backup.apply(edge.child.unwrap().value().unwrap())),
                            edge.value()
                        );
                    } else {
                        assert_eq!(edge.backup(), None);
                    }
                }
                let mut labels = outcome.training_targets();
                // Raw targets keep the zeroes on excluded actions. The policy returns the observed support.
                labels.policy.retain(|(a, probability)| {
                    if !obs.actions.contains(a) {
                        assert_eq!(*probability, 0.);
                        return false;
                    }
                    true
                });
                (obs, labels)
            })
            .unwrap();
        assert_eq!(planner.evaluator.initial_batches, [2]);
        assert!(planner.evaluator.live.is_empty());
        (rows[0].clone(), rows[1].clone())
    };
    let decisions = reanalyze(&mut planner.recurrent(), batch).unwrap();
    assert!(std::ptr::eq(a_target.0, &a));
    assert!(std::ptr::eq(b_target.0, &b));
    assert_eq!(a_target.1, decisions[0].info);
    assert_eq!(b_target.1, decisions[1].info);
    let result = catch_unwind(AssertUnwindSafe(|| {
        planner.recurrent().inspect(batch, |_, _| panic!("reader"))
    }));
    assert!(result.is_err());
    assert!(planner.evaluator.live.is_empty());
}

#[test]
fn revalued_scores_use_observed_order_and_release_handles_on_readout_failure() {
    use crate::rl::control::ValuePolicy;
    let obs = Discrete::new((), [3, 1]);
    let mut planner = Planner::new(Pool::default(), 2);
    planner.spec.noise = Noise::Zero;
    {
        let mut scores = planner
            .recurrent()
            .with_horizon(NonZeroU32::MIN)
            .revalued(Rule::GREEDY, 11);
        let rows = scores.scores(&[&obs, &obs]).unwrap();
        assert_eq!(rows[0].values, [(3, 3.5), (1, 1.5)]);
        assert_eq!(rows[0], rows[1]);
        let mut policy = ValuePolicy::new(scores, Rule::Visits);
        let target = policy.targets(&[&obs]).unwrap();
        assert_eq!(target[0].value, Some(2.5));
        assert_eq!(target[0].policy, [(3, 0.5), (1, 0.5)]);
    }
    assert!(planner.evaluator.live.is_empty());
    for budget in [0, 1] {
        planner.spec.budget = Some(budget);
        let result = planner
            .recurrent()
            .revalued(Rule::GREEDY, 42)
            .scores(&[&obs]);
        assert_eq!(result, Err(PlanError::NoAction));
        assert!(planner.evaluator.live.is_empty());
    }
    let calls = planner.evaluator.initial_batches.len();
    assert_eq!(
        planner
            .recurrent()
            .revalued(Rule::Elite(0), 0)
            .scores(&[&obs]),
        Err(PlanError::InvalidPolicy)
    );
    for weight in [-0.1, 1.5, f64::NAN] {
        let policy = crate::root::TreePolicy::PREDICTED.with_trace_decay(weight);
        assert_eq!(
            planner
                .recurrent()
                .revalued(policy.interior, 1)
                .scores(&[&obs]),
            Err(PlanError::InvalidPolicy)
        );
        let mut read = planner.recurrent().with_tree_policy(policy);
        assert_eq!(
            read.act(&obs, &mut Rng::new(1)),
            Err(PlanError::InvalidPolicy)
        );
    }
    assert_eq!(planner.evaluator.initial_batches.len(), calls);
}

#[test]
fn review_changes_only_the_real_action_and_runs_before_retirement() {
    let mut planner = Planner::new(Pool::default(), 16);
    let root = Discrete::new((), [1, 3]);
    let mut rng = Rng::new(77);
    let mut expected = rng.clone();
    let rule = crate::root::TreePolicy::new(Rule::GREEDY, Rule::Argmax);
    let baseline = planner
        .recurrent()
        .with_tree_policy(rule)
        .act_with_cost(&root, &mut expected)
        .unwrap();
    let (decision, cost) = planner
        .recurrent()
        .with_tree_policy(rule)
        .with_review(|obs, tree, proposal| {
            assert_eq!(proposal, &baseline.0);
            assert_eq!(obs.actions, [1, 3]);
            let node = tree.outcome().root_node();
            assert!(tree.node_handle(node).is_some());
            assert!(!tree.outcome().allows(2));
            Ok(4 - proposal.action)
        })
        .act_with_cost(&root, &mut rng)
        .unwrap();
    assert_ne!(decision.action, baseline.0.action);
    assert_eq!(decision.info, baseline.0.info);
    assert_eq!(baseline.1, cost);
    assert_eq!(rng, expected);
    assert_eq!(planner.evaluator.initial_batches, [1, 1]);
    assert!(planner.evaluator.live.is_empty());
}

#[test]
fn a_late_review_error_rolls_back_the_whole_batch_and_releases_every_handle() {
    let a = Discrete::new((), [1, 3]);
    let b = Discrete::new((), [1, 2]);
    for (action, error) in [
        (Ok(3), PlanError::InvalidPolicy),
        (Ok(2), PlanError::InvalidPolicy),
        (Err(PlanError::Model), PlanError::Model),
    ] {
        let mut planner = Planner::new(Pool::default(), 5);
        planner.spec.exclude = vec![2];
        let mut batch = BatchInput::for_reanalysis([(4, &a), (5, &b)]);
        let mut calls = 0;
        let result = planner
            .recurrent()
            .with_review(|obs, _tree, decision| {
                calls += 1;
                if obs.actions == a.actions {
                    Ok(decision.action)
                } else {
                    action
                }
            })
            .act_batch(&mut batch);
        assert_eq!(result, Err(error));
        assert_eq!(calls, 2);
        assert_eq!(*batch[0].parts().1, Rng::new(4));
        assert_eq!(*batch[1].parts().1, Rng::new(5));
        assert!(planner.evaluator.live.is_empty());
        assert_eq!(planner.evaluator.initial_batches, [2]);
    }
}

#[test]
fn custom_readers_respect_root_masks_for_play_replay_and_batch_rollback() {
    use crate::rl::{ActionEvaluator, ActionQuery};
    use crate::root::{Branch, BranchRule, Error as RootError, Target, TreeEvaluation};
    use crate::search::{Environment, NodeKind, Outcome, TreeReader};

    #[derive(Clone, Copy)]
    enum Reader {
        Raw,
        Subset,
        Reversed,
        Completed,
    }
    impl TreeReader for Reader {
        fn check_reader(self) -> Result<(), RootError> {
            Ok(())
        }

        fn read_tree<G: Environment>(
            self,
            out: &Outcome<'_, G>,
        ) -> Result<TreeEvaluation<G::Action, G::Utility>, RootError> {
            let root = out.root_node();
            let NodeKind::Decision(player) = root.kind() else {
                return Err(RootError::NoDecision);
            };
            let branch = |action| Branch::new(action, G::Utility::zero());
            let mut slots: Vec<_> = match self {
                Self::Completed => return Target::Improved.read_tree(out),
                Self::Raw => root.edges().map(|e| branch(e.action)).collect(),
                _ => out.allowed_edges().map(|e| branch(e.action)).collect(),
            };
            if matches!(self, Self::Reversed) {
                slots.reverse();
            }
            BranchRule::from(Rule::Argmax).evaluate_root(player, slots, None)
        }
    }

    // Stored order is 3, 2, 1. The raw reader assigns all mass to 3.
    let mut planner = Planner::new(Pool::default(), 4);
    planner.spec.noise = Noise::Zero;
    planner.spec.exclude = vec![3];
    let obs = Discrete::new((), [1, 2, 3]);
    let query = ActionQuery {
        observation: &obs,
        action: Some(&3),
        seed: 9,
    };
    for play in [Play::Mode, Play::Improved, Play::Recommended] {
        planner.play = play;
        let mut rng = Rng::new(9);
        let mut actor = planner.recurrent().with_tree_policy(Reader::Raw);
        assert_eq!(actor.act(&obs, &mut rng), Err(PlanError::InvalidPolicy));
        assert_eq!(rng, Rng::new(9));
        assert_eq!(
            actor.evaluate_actions(std::slice::from_ref(&query)),
            Err(PlanError::InvalidPolicy)
        );
    }
    planner.play = Play::Mode;
    let mut rng = Rng::new(7);
    let mut read = |reader| {
        planner
            .recurrent()
            .with_tree_policy(reader)
            .act(&obs, &mut rng)
    };
    assert_eq!(read(Reader::Reversed), Err(PlanError::InvalidPolicy));
    assert_eq!(read(Reader::Subset).unwrap().action, 2);
    // A dense row can retain the excluded edge with zero probability.
    assert_ne!(read(Reader::Completed).unwrap().action, 3);

    planner.spec.exclude.clear();
    let narrower = Discrete::new((), [1, 2]);
    let mut batch = BatchInput::for_reanalysis([(7, &obs), (13, &narrower)]);
    let mut actor = planner.recurrent().with_tree_policy(Reader::Raw);
    assert_eq!(actor.act_batch(&mut batch), Err(PlanError::InvalidPolicy));
    assert_eq!(*batch[0].parts().1, Rng::new(7));
    assert_eq!(*batch[1].parts().1, Rng::new(13));
    assert!(planner.evaluator.live.is_empty());
}
