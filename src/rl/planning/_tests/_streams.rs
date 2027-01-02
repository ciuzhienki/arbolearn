//! A rejected row must leave earlier decisions retryable with the same stream.

use super::*;
use crate::rl::Step;
use crate::sampled::Pooling;
use std::fmt::Debug;
use std::num::NonZeroU16;

fn retry<O: Clone, A: Debug + PartialEq, I: Debug + PartialEq, E: Debug>(
    planner: &mut (
             impl Policy<O, Action = A, Info = I, Error = E>
             + BatchPolicy<O, Action = A, Info = I, Error = E>
         ),
    valid: &O,
    invalid: &O,
) {
    let mut scalar = Rng::new(19);
    assert!(planner.act(invalid, &mut scalar).is_err());
    assert_eq!(scalar, Rng::new(19));

    let mut batch = BatchInput::for_reanalysis([(19, valid), (23, invalid)]);
    assert!(planner.act_batch(&mut batch).is_err());
    assert_eq!(*batch[0].parts().1, Rng::new(19));
    assert_eq!(*batch[1].parts().1, Rng::new(23));

    let expected = planner.act(valid, &mut scalar).unwrap();
    assert_ne!(scalar, Rng::new(19));
    assert_eq!(planner.act_batch(&mut batch[..1]).unwrap(), [expected]);
    assert_eq!(*batch[0].parts().1, scalar);
    assert_eq!(*batch[1].parts().1, Rng::new(23));

    let seeds = [19, 23, 27];
    let mut full = BatchInput::for_reanalysis(seeds.map(|seed| (seed, valid)));
    let decisions = planner.act_batch(&mut full).unwrap();
    for ((lane, decision), seed) in full.iter_mut().zip(decisions).zip(seeds) {
        let mut stream = Rng::new(seed);
        assert_eq!(planner.act(valid, &mut stream).unwrap(), decision);
        assert_eq!(*lane.parts().1, stream);
    }
}

#[test]
fn the_same_seed_drives_a_rules_search_and_a_runner_policy() {
    use crate::_testing::{paid::PaidZeroSum, three::Three, tictactoe::TicTacToe};
    use crate::utility::Utility;

    fn check<G: Game + PartialEq + Debug>(position: G) {
        let visits = 17;
        let mut runner = Runner::new(GameEnv::new(|_| position.clone()), 37);
        let mut replay = runner.clone();
        let actual = runner.step(&mut Planner::new(Uniform, visits)).unwrap();
        let prediction = driver::Uniform::predict(&actual.observation.state);
        assert_eq!(prediction.actions, actual.observation.actions);
        assert_eq!(prediction.priors, vec![1.; prediction.actions.len()]);
        assert_eq!(prediction.value, G::Utility::zero());

        let direct = replay
            .step(&mut |obs: &Position<G>, rng: &mut Rng| {
                let mut config = Config::default();
                config.seed ^= rng.next_u64();
                let mut tree = Search::new(obs.state.clone(), config);
                tree.begin(Spec::halving(visits)).unwrap();
                driver::single(&mut tree, &mut driver::Uniform, 1, || false).unwrap();
                let out = tree.outcome();
                Ok::<_, ()>(Decision {
                    action: out.played_action().unwrap(),
                    info: out.training_targets(),
                })
            })
            .unwrap();
        assert_eq!(actual, direct);
    }

    check(TicTacToe::default());
    check(Three::tree(3, 4, 3));
    check(PaidZeroSum::new(13, 5, 4, true));
}

#[test]
fn game_and_model_retry_after_a_late_label_failure() {
    // The first row has drawn from the teacher when the last row cannot select two elites.
    let mut game = Planner::new(Uniform, 16).with_rule(Rule::Elite(2));
    game.play = Play::Improved;
    game.spec.noise = Noise::Zero;
    retry(
        &mut game,
        &Discrete::new(Chain(0), [1, 2]),
        &Discrete::new(Chain(0), [1]),
    );

    let values = ActionValues::new(|_: &(), a: u8| f64::from(a));
    let mut model = Planner::new(values, 8).with_rule(Rule::Elite(2));
    model.play = Play::Improved;
    retry(
        &mut model.recurrent(),
        &Discrete::new((), [1, 2]),
        &Discrete::new((), [1]),
    );
}

#[test]
fn only_a_draw_requires_representable_exploration_on_every_valued_slot() {
    use crate::root::TreePolicy;
    let tiny = Rule::EpsilonGreedy(f64::from_bits(1));
    let values = ActionValues::new(|_: &(), a: u8| f64::from(a));
    let mut planner = Planner::new(values, 2).with_rule(tiny);
    planner.spec.noise = Noise::Zero;
    planner.config.search_single_action = true;
    let pair = Discrete::new((), [1, 2]);
    let mut rng = Rng::new(11);
    for play in [Play::Mode, Play::Recommended] {
        planner.play = play;
        let row = planner.recurrent().act(&pair, &mut rng).unwrap();
        assert_eq!(row.info.policy, [(1, 0.), (2, 1.)]);
    }
    planner.play = Play::Improved;
    assert_eq!(
        planner.recurrent().act(&pair, &mut rng),
        Err(PlanError::InvalidPolicy)
    );
    let single = Discrete::new((), [1]);
    retry(&mut planner.recurrent(), &single, &pair);
    let reader = TreePolicy::new(Rule::Visits, tiny);
    let mut tree = planner.recurrent().with_tree_policy(reader);
    retry(&mut tree, &single, &pair);

    // An independent tree readout supersedes the planner's teaching rule.
    let reader = TreePolicy::new(Rule::Argmax, Rule::Visits);
    let row = planner
        .recurrent()
        .with_tree_policy(reader)
        .act(&pair, &mut rng)
        .unwrap();
    assert_eq!(row.info.policy.len(), 2);

    planner.spec.budget = Some(1);
    let row = planner.recurrent().act(&pair, &mut rng).unwrap();
    assert_eq!(row.info.policy, [(row.action, 1.)]);
}

#[test]
fn sampling_counts_repeated_proposals_until_they_are_merged() {
    let tiny = Rule::EpsilonGreedy(f64::from_bits(1));
    let propose = Generator::new(|_: &(), _| false, |_| 0.);
    let step = |_: &(), _: &bool| Ok::<_, ()>(Step::terminal((), 1.));
    let menu = Candidates::new(NonZeroU16::new(2).unwrap(), step, propose);
    let mut fixed = Planner::new(menu, 2).with_rule(tiny);
    fixed.play = Play::Improved;
    let mut sampled =
        SampledPlanner::sweep(|s, a, _: &mut Rng| step(s, a), propose, 2).with_rule(tiny);
    let mut rng = Rng::new(8);
    assert_eq!(
        fixed.proposed().act(&(), &mut rng),
        Err(PlanError::InvalidPolicy)
    );
    assert_eq!(rng, Rng::new(8));
    assert_eq!(
        sampled.act(&(), &mut rng),
        Err(proposals::Error::Target(crate::root::Error::InvalidRule))
    );
    assert_eq!(rng, Rng::new(8));
    let row = sampled
        .pooled_by(Pooling::Merge, |a| a)
        .act(&(), &mut rng)
        .unwrap();
    assert_eq!(row.info.policy, [(false, 1.)]);
}

#[test]
fn fixed_and_sampled_menus_retry_after_simulation_errors() {
    let model = Generator::new(|_: &u8, rng| rng.open01(), |_| 0.);
    let step = |&s: &u8, &a: &f64| {
        if s == 0 {
            Ok(Step::terminal(0, a))
        } else {
            Err("no response")
        }
    };
    let candidates = Candidates::new(NonZeroU16::new(4).unwrap(), step, model);
    let mut fixed = Planner::new(candidates, 8);
    fixed.play = Play::Improved;
    retry(&mut fixed.proposed(), &0, &1);

    let mut sampled = SampledPlanner::new(|s, a, _: &mut Rng| step(s, a), model, 8);
    sampled.play = Play::Improved;
    retry(&mut sampled, &0, &1);
}

#[test]
fn pooled_menus_retry_if_only_one_action_survives_merging() {
    let propose = Generator::new(|&s: &u8, rng| s == 0 && rng.open01() < 0.5, |_| 0.);
    let step = |_: &u8, &a: &bool, _: &mut Rng| Ok::<_, ()>(Step::terminal(0, f64::from(a)));
    let mut planner = SampledPlanner::sweep(step, propose, 32).with_rule(Rule::Elite(2));
    planner.play = Play::Improved;
    retry(&mut planner.pooled_by(Pooling::Merge, |x| x), &0, &1);
}

#[test]
fn wrong_output_counts_do_not_advance_any_stream() {
    let mut rng = Rng::new(8);
    for count in [0, 2] {
        let result = Lane::one(&(), &mut rng, (), |lanes| {
            lanes[0].rng.next_u64();
            Ok(vec![(); count].into())
        });
        assert_eq!(result, Err(()));
        assert_eq!(rng, Rng::new(8));
    }
    let mut batch = BatchInput::for_reanalysis([(4, &()), (5, &())]);
    let result = Lane::batch(&mut batch, (), |lanes| {
        for lane in lanes {
            lane.rng.next_u64();
        }
        Ok(vec![()].into())
    });
    assert_eq!(result, Err(()));
    assert_eq!(*batch[0].parts().1, Rng::new(4));
    assert_eq!(*batch[1].parts().1, Rng::new(5));
}

#[test]
fn invalid_readouts_fail_before_game_evaluation_or_random_draws() {
    use crate::driver::{Evaluated, Evaluator};
    use crate::rl::{ActionEvaluator, ActionQuery, control::Scorer};
    use crate::root::{PriorUpdate, PriorValue, TreePolicy, TreeReadout, TreeRule};

    struct Unused;
    impl Evaluator<Chain> for Unused {
        fn evaluate(&mut self, _: &[&Chain], _: &mut Vec<Evaluated<u8, f64>>) {
            panic!("invalid policy started a game search")
        }
    }
    let position = Discrete::new(Chain(0), [1, 2]);
    let query = ActionQuery {
        observation: &position,
        seed: 41,
        action: Some(&1),
    };
    let new = || Planner::new(Unused, 8);
    let mut rng = Rng::new(51);
    let transfer = PriorUpdate::new(0.).with_value(PriorValue::Transfer);
    let invalid = TreeRule::default().with_trace_decay(f64::NAN);
    assert_eq!(
        new().revalued::<Chain>(invalid, 17).scores(&[&position]),
        Err(PlanError::InvalidPolicy)
    );
    for readout in [
        TreePolicy::new(invalid, Rule::GREEDY).into(),
        TreePolicy::new(Rule::GREEDY, Rule::Elite(0)).into(),
        TreeReadout::prior(Rule::GREEDY, -1.),
        TreeReadout::prior(Rule::Argmax, transfer),
        TreePolicy::new(transfer, Rule::GREEDY).into(),
    ] {
        let mut planner = new().with_tree_policy(readout);
        assert_eq!(
            planner.act(&position, &mut rng),
            Err(PlanError::InvalidPolicy)
        );
        assert_eq!(
            planner.evaluate_actions(std::slice::from_ref(&query)),
            Err(PlanError::InvalidPolicy)
        );
    }
    let selector = crate::search::TreeSelector::new([transfer.into()], Rule::Argmax, |_| 1.);
    for reply in [
        new().with_tree_policy(selector).act(&position, &mut rng),
        new()
            .with_tree_policy(crate::root::Target::Prior(transfer))
            .act(&position, &mut rng),
        new().with_target(transfer.into()).act(&position, &mut rng),
    ] {
        assert_eq!(reply, Err(PlanError::InvalidPolicy));
    }
    let mut empty =
        new().with_tree_policy(crate::search::TreeSelector::new([], Rule::Argmax, |_| 0.));
    assert!(empty.act(&position, &mut rng).is_err());
    assert!(
        empty
            .evaluate_actions(std::slice::from_ref(&query))
            .is_err()
    );
    let mut plain = new().with_rule(Rule::Boltzmann(0.));
    assert_eq!(
        plain.act(&position, &mut rng),
        Err(PlanError::InvalidPolicy)
    );
    assert_eq!(
        plain.evaluate_actions(&[query]),
        Err(PlanError::InvalidPolicy)
    );
    assert_eq!(rng, Rng::new(51));
}

#[test]
fn guard_uses_play_even_when_the_teacher_is_uniform() {
    use crate::rl::control::{Collector, Guarded};
    use crate::rl::reanalyze;
    let obs = Discrete::new(Chain(0), [1, 2]);
    for play in [Play::Recommended, Play::Mode, Play::Improved] {
        let mut plan = Planner::new(Uniform, 32).with_rule(Rule::EpsilonGreedy(1.));
        plan.play = play;
        plan.spec.noise = Noise::Zero;
        let guard = Guarded::new(plan, |_: &Discrete<Chain, u8>, a: &u8| {
            (f64::from(*a == 1), (0., 0.))
        });
        let mut actor = Collector::new(guard);
        let rows = reanalyze(&mut actor, (0..8).map(|i| (i, &obs))).unwrap();
        for (seed, row) in rows.into_iter().enumerate() {
            assert_eq!(row, actor.act(&obs, &mut Rng::new(seed as u64)).unwrap());
            assert_eq!(row.info.targets.proposal.info.policy, [(1, 0.5), (2, 0.5)]);
            assert_eq!(row.info.targets.proposal.action, row.action);
            let expected = if play == Play::Improved { 0.5 } else { 1. };
            assert_eq!(row.info.probability, expected);
        }
    }
}

#[test]
fn guard_rejects_a_late_invalid_interval_and_preserves_every_stream() {
    use crate::rl::control::Guarded;
    let mut plan = Planner::new(Uniform, 32).with_rule(Rule::EpsilonGreedy(1.));
    plan.play = Play::Improved;
    plan.spec.noise = Noise::Zero;
    let mut guard = Guarded::new(plan, |obs: &Discrete<Chain, u8>, a: &u8| {
        if *a == 1 {
            (
                1.,
                (
                    1.,
                    if obs.actions.first() == Some(&2) {
                        0.
                    } else {
                        1.
                    },
                ),
            )
        } else {
            (0., (-1., 3.))
        }
    });
    retry(
        &mut guard,
        &Discrete::new(Chain(0), [1, 2]),
        &Discrete::new(Chain(0), [2, 1]),
    );
}

#[test]
fn rescoring_uses_the_same_evidence_for_play_and_reanalysis() {
    use crate::rl::{ActionEvaluator, ActionQuery, reanalyze};
    use crate::search::TreeSelector;
    let rules = [Rule::GREEDY.into(), Rule::Visits.into()];
    let policy = TreeSelector::new(rules, Rule::Argmax, |x| -x.values[0]);
    let mut game = Planner::new(Uniform, 32);
    game.spec.noise = Noise::Zero;
    game.play = Play::Mode;
    let mut game = game.with_tree_policy(policy);
    let obs = Discrete::new(Chain(0), [1, 2]);
    for (seed, decision) in [7, 8]
        .into_iter()
        .zip(reanalyze(&mut game, [(7, &obs), (8, &obs)]).unwrap())
    {
        assert_eq!(game.act(&obs, &mut Rng::new(seed)).unwrap(), decision);
        let q = game
            .evaluate_actions(&[ActionQuery {
                observation: &obs,
                seed,
                action: Some(&decision.action),
            }])
            .unwrap()[0];
        assert_eq!(q.probability, 1.);
        assert_eq!(q.q, q.value);
        assert_eq!(decision.info.value, Some(q.q));
    }

    let scores = ActionValues::new(|_: &u8, a: i32| f64::from(a));
    let mut planner = Planner::new(scores, 2);
    planner.spec.noise = Noise::Zero;
    planner.play = Play::Mode;
    let mut model = planner.recurrent().with_tree_policy(policy);
    let input = Discrete::new(0, [9, 4]);
    let decision = model.act(&input, &mut Rng::new(6)).unwrap();
    assert_eq!(decision.action, 4);
    assert_eq!(decision.info.policy, [(9, 0.), (4, 1.)]);
    assert_eq!(decision.info.value, Some(4.));
    let qs = model
        .evaluate_actions(&[Some(&9), Some(&4), None].map(|action| ActionQuery {
            observation: &input,
            seed: 6,
            action,
        }))
        .unwrap();
    assert_eq!((qs[0].q, qs[0].probability), (9., 0.));
    assert_eq!((qs[1].q, qs[1].probability), (4., 1.));
    assert!(qs.iter().all(|q| q.value == 4.));
}

#[test]
fn terminal_branches_keep_the_incoming_payment_exactly_once() {
    use crate::root::{Error, TreePolicy};
    let position = Discrete::new(Chain(0), [1, 2]);
    let mut planner = Planner::new(Uniform, 64);
    planner.spec.noise = Noise::Zero;
    let trees = planner.search_batch([(31, &position)]).unwrap();
    let out = trees[0].outcome();
    let rule = TreePolicy::new(Rule::GREEDY, Rule::Argmax);
    // Action 2 pays 2 now and ends the path with 10 at discount 0.5.
    let edge = out.root_node().edge(2).unwrap();
    assert!(edge.child.is_none());
    assert!(edge.visits > 0);
    assert_eq!(edge.value(), Some(7.));
    let v = out.tree_estimate(rule, Some(2)).unwrap();
    assert_eq!((v.q, v.value, v.probability), (7., 7., 1.));
    let q = out
        .revalue_many([rule.interior, rule.interior.with_trace_decay(0.)])
        .unwrap();
    assert_eq!(q.iter().find(|r| r.action == 2).unwrap().values, [7.; 2]);
    let edges = out
        .try_fold_edges(|edge, summaries: &[crate::root::Branch<u8>]| {
            if edge.child.is_none() {
                assert!(summaries.is_empty());
                assert_eq!(edge.action, 2);
            }
            edge.value().ok_or(Error::NoDecision)
        })
        .unwrap();
    assert_eq!(edges.iter().find(|b| b.action == 2).unwrap().value, 7.);
    assert_eq!(
        out.try_fold_branches(|_, _, _| Ok::<_, Error>(())),
        Err(Error::NoDecision)
    );
}

#[test]
fn checkpoint_targets_agree_in_play_batch_reanalysis_and_action_queries() {
    use crate::rl::{ActionEvaluator, ActionQuery, reanalyze};
    use crate::search::CheckpointVote;
    use std::num::NonZeroU32;

    let votes = CheckpointVote(NonZeroU32::MIN);
    for (budget, packet) in [(16, 1), (64, 2)] {
        let mut game = Planner::new(Uniform, budget).with_batch_limit(1);
        game.packet = packet;
        game.spec.noise = Noise::Zero;
        game.play = Play::Improved;
        let mut game = game.with_tree_policy(votes);
        let obs = Discrete::new(Chain(0), [1, 2]);
        for (seed, decision) in [7, 8]
            .into_iter()
            .zip(reanalyze(&mut game, [(7, &obs), (8, &obs)]).unwrap())
        {
            assert_eq!(game.act(&obs, &mut Rng::new(seed)).unwrap(), decision);
            let qs = game
                .evaluate_actions(&[&1, &2].map(|ref_action| ActionQuery {
                    observation: &obs,
                    seed,
                    action: Some(ref_action),
                }))
                .unwrap();
            for (slot, q) in qs.iter().enumerate() {
                assert_eq!(q.probability, decision.info.policy[slot].1);
                assert_eq!(Some(q.value), decision.info.value);
            }
        }
    }

    // Action one is sampled first and action two has higher payoff.
    // This distinguishes the vote from both a last-only recommendation and the improved softmax. At budget two the packet limit is one even when requesting a pair. At 64 a two-visit packet skips the first checkpoint.
    for (budget, packet, policy, value) in [
        (2, 1, [(1, 0.5), (2, 0.5)], 1.5),
        (2, 2, [(1, 0.5), (2, 0.5)], 1.5),
        (64, 2, [(1, 0.), (2, 1.)], 2.),
    ] {
        let scores = ActionValues::new(|_: &u8, a: i32| f64::from(a));
        let mut planner = Planner::new(scores, budget).with_batch_limit(1);
        planner.spec.noise = Noise::Zero;
        planner.packet = packet;
        planner.play = Play::Recommended;
        let mut model = planner.recurrent().with_tree_policy(votes);
        let input = Discrete::new(0, [1, 2]);
        let decision = model.act(&input, &mut Rng::new(6)).unwrap();
        let batch = reanalyze(&mut model, [(6, &input), (6, &input)]).unwrap();
        assert_eq!(batch, [decision.clone(), decision.clone()]);
        assert_eq!(decision.action, 2);
        assert_eq!(decision.info.policy, policy);
        assert_eq!(decision.info.value, Some(value));
        let qs = model
            .evaluate_actions(&[Some(&1), Some(&2), None].map(|action| ActionQuery {
                observation: &input,
                seed: 6,
                action,
            }))
            .unwrap();
        assert_eq!((qs[0].q, qs[0].probability), (1., policy[0].1));
        assert_eq!((qs[1].q, qs[1].probability), (2., policy[1].1));
        assert!(qs.iter().all(|q| q.value == value));
    }
}
