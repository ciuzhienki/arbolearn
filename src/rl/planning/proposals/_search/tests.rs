use super::*;
use crate::rl::planning::{
    Generator, Play,
    proposals::_tests::{Guided, dynamics},
};
use crate::sampled::{Scenarios, Widening};
use std::{cell::Cell, num::NonZeroU32};

#[test]
fn recommendations_match_full_search_across_batch_shapes_and_cutoffs() {
    let roots = [(1, &5), (13, &1), (27, &2), (42, &0), (101, &4), (73, &1)];
    let three = Widening::Fixed(NonZeroU32::new(3).unwrap());
    for (actions, rounds, budget) in [
        (Widening::Always, 1, 29),
        (Widening::Sqrt, 1, 29),
        (three, 1, 29),
        // The partial third round makes slot zero win by visits, even if another slot has a better payoff.
        (three, 3, 7),
    ] {
        for outcomes in [Widening::ONE, Widening::Sqrt, Widening::Always] {
            for (depth, lambda, scenarios) in [
                (1, 0., Scenarios::Shared),
                (2, 0.5, Scenarios::BySlot),
                (5, 1., Scenarios::Sequential),
            ] {
                let mut actor = SampledPlanner::new(dynamics, Guided::default(), budget);
                actor.config.actions = actions;
                actor.config.outcomes = outcomes;
                actor.config.max_depth = depth;
                actor.config.schedule.initial_rounds = rounds;
                actor.config.schedule.scenarios = scenarios;
                actor.gamma = 0.75;
                actor.lambda = lambda;
                let full = actor.search(&roots).unwrap();
                if rounds > 1 {
                    assert!(full.iter().all(|out| out.best_slot() == Some(0)));
                }
                let expected = full
                    .into_iter()
                    .map(|out| actor.model.action(out.best().unwrap()))
                    .collect::<Vec<_>>();
                // The action-only API never samples the teaching target.
                actor.play = Play::Improved;
                for limit in [1, 4, 7] {
                    actor = actor.with_batch_limit(limit);
                    actor.model.batches.clear();
                    assert_eq!(actor.recommend(&roots).unwrap(), expected);
                    assert!(actor.model.batches.iter().all(|b| b.len() <= limit));
                }
            }
        }
    }
}

#[test]
fn one_backup_can_settle_play_but_teaching_keeps_all_the_samples() {
    use crate::rl::Policy;
    let roots = [(Rng::new(7).next_u64(), &1), (11, &1)];
    for (width, rounds, budget, visits) in [
        (1, 1, 64, &[64][..]),
        (1, 64, 64, &[64]),
        (3, 3, 7, &[3, 2, 2]),
    ] {
        let mut planner = SampledPlanner::new(dynamics, Guided::default(), budget);
        planner.config.actions = Widening::Fixed(NonZeroU32::new(width).unwrap());
        planner.config.outcomes = Widening::Always;
        planner.config.schedule.initial_rounds = rounds;
        // A known visit winner still needs a successful backup.
        assert_eq!(
            planner.recommend(&[(1, &8)]),
            Err(Error::Dynamics("simulation"))
        );
        planner.model.batches.clear();
        let chosen = planner.recommend(&roots).unwrap();
        assert_eq!(planner.model.batches, [vec![1, 1], vec![-13, -13]]);
        planner.model.batches.clear();
        let data = planner.search(&roots).unwrap();
        assert_eq!(
            planner.model.batches.iter().map(Vec::len).sum::<usize>(),
            roots.len() * (1 + budget as usize)
        );
        for (choice, full) in chosen.into_iter().zip(&data) {
            assert_eq!(
                full.policy.iter().map(|m| m.visits).collect::<Vec<_>>(),
                visits
            );
            assert_eq!(choice, planner.model.action(full.best().unwrap()));
        }

        planner.play = Play::Recommended;
        planner.target = crate::root::Target::Improved;
        planner.model.batches.clear();
        let decision = planner.act(&1, &mut Rng::new(7)).unwrap();
        assert_eq!(decision.info, data[0].training_targets());
        assert_eq!(
            planner.model.batches.iter().map(Vec::len).sum::<usize>(),
            1 + budget as usize
        );
    }
}

#[test]
fn a_fresh_slot_cannot_overtake_two_votes_even_with_duplicate_actions() {
    let draws = Cell::new(0);
    let model = Generator::new(
        |_: &(), _| {
            draws.set(draws.get() + 1);
            7
        },
        |_| 0.,
    );
    let step = |_: &(), _: &i32, _: &mut Rng| Ok::<_, ()>(Step::terminal((), 0.));
    let mut actor = SampledPlanner::new(step, model, 5);
    let roots = [(0, &())];
    assert_eq!(actor.recommend(&roots).unwrap(), [7]);
    assert_eq!(draws.replace(0), 2);
    let full = actor.search(&roots).unwrap();
    assert_eq!(draws.get(), 3);
    assert_eq!(full[0].best(), Some(7));
}

#[test]
fn a_settled_lane_leaves_the_batch_without_losing_other_cutoff_predictions() {
    // The first root has a strict preference. Every slot at the second ties.
    // Each step folds three primitive rewards and gamma^2 into the task step.
    let step = |&s: &i32, &a: &f64, _: &mut Rng| {
        Ok::<_, ()>(Step {
            observation: s + 10,
            reward: if s == 1 { 1. + 0.5 * a + 0.25 } else { 0. },
            discount: 0.25,
            end: End::Truncated,
        })
    };
    let mut planner = SampledPlanner::new(step, Guided::default(), 65);
    planner.gamma = 0.5;
    planner.config.exploration = 0.;
    planner.config.actions = Widening::Fixed(NonZeroU32::new(2).unwrap());
    planner.config.outcomes = Widening::Always;
    let roots = [(1, &1), (5, &2)];
    let actual = planner.recommend(&roots).unwrap();
    let mut calls = planner.model.batches.iter().map(Vec::as_slice);
    assert_eq!(calls.next(), Some([1, 2].as_slice()));
    assert_eq!(calls.next(), Some([11, 12].as_slice()));
    let mut tail = calls.skip_while(|batch| *batch == [11, 12]);
    assert_eq!(tail.next(), Some([12].as_slice()));
    assert!(tail.all(|batch| batch == [12]));
    for (got, row) in actual.into_iter().zip(planner.search(&roots).unwrap()) {
        assert_eq!(got, planner.model.action(row.best().unwrap()));
    }
}

#[test]
fn recommendation_checks_requested_rows_and_skips_empty_batches() {
    let mut planner = SampledPlanner::new(dynamics, Guided::default(), 9);
    assert!(planner.recommend(&[]).unwrap().is_empty());
    assert!(planner.model.batches.is_empty());
    assert_eq!(
        planner.recommend(&[(1, &3), (2, &8)]),
        Err(Error::Dynamics("simulation"))
    );
    planner.lambda = -1.;
    assert_eq!(planner.recommend(&[(1, &1)]), Err(Error::InvalidLambda));
}

#[test]
fn sweeps_and_cached_trees_share_non_clone_roots_and_replay() {
    use crate::rl::{ActionEvaluator, ActionQuery, Policy};

    struct Position<'a> {
        deepest: &'a Cell<u32>,
        depth: u32,
    }
    fn step<'a>(s: &Position<'a>, _: &u64, _: &mut Rng) -> Result<Step<Position<'a>>, ()> {
        let depth = s.depth + 1;
        s.deepest.set(s.deepest.get().max(depth));
        Ok(Step::new(
            Position {
                deepest: s.deepest,
                depth,
            },
            1.,
        ))
    }
    let deepest = Cell::new(0);
    let root = Position {
        deepest: &deepest,
        depth: 0,
    };
    let model = Generator::new(
        |_: &Position<'_>, rng| rng.next_u64(),
        |s| f64::from(s.depth),
    );
    let mut actor = SampledPlanner::new(step, model, 16);
    actor.config.actions = Widening::Fixed(NonZeroU32::new(2).unwrap());
    actor.config.outcomes = Widening::ONE;
    actor.play = Play::Recommended;
    for (depth, budget) in [(1, 2), (3, 16)] {
        actor.config.max_depth = depth;
        actor.config.simulations = budget;
        let roots = [(Rng::new(7).next_u64(), &root), (13, &root)];
        let full = actor.search(&roots).unwrap();
        assert_eq!(deepest.replace(0), depth);
        for (row, action) in full.iter().zip(actor.recommend(&roots).unwrap()) {
            assert_eq!(row.best(), Some(action));
        }
        let choice = actor.act(&root, &mut Rng::new(7)).unwrap();
        assert_eq!(full[0].best(), Some(choice.action));
        let estimates = actor
            .evaluate_actions(&[ActionQuery {
                seed: 7,
                observation: &root,
                action: Some(&choice.action),
            }])
            .unwrap();
        assert_eq!(choice.info.value, Some(estimates[0].value));
        assert_eq!(actor.search_halving(&roots, 1).unwrap().len(), roots.len());
    }
}

#[test]
fn an_extra_visit_is_not_evidence_for_a_better_action() {
    // At state zero each action earns its own value, with no observation noise.
    let roots = (0..32).map(|seed| (seed, &0)).collect::<Vec<_>>();
    let mut planner = SampledPlanner::repeated_sweep(
        dynamics,
        Guided::default(),
        8,
        sampled::RootSchedule {
            initial_rounds: 5,
            scenarios: Scenarios::Shared,
        },
    )
    .unwrap();
    planner.config.simulations = 32;
    let full = planner.search(&roots).unwrap();
    assert!(full.iter().any(|o| o.best_slot() != Some(0)));
    for extra in 1..=8 {
        planner.config.simulations = 32 + extra;
        let extended = planner.search(&roots).unwrap();
        let visits = planner.recommend(&roots).unwrap();
        let means = planner.recommend_bounded(&roots, |_, &a| (a, a)).unwrap();
        for (((before, after), choice), certified) in
            full.iter().zip(extended).zip(visits).zip(means)
        {
            let mean = after.best_mean_slot().unwrap();
            let winner = after.best_slot().unwrap();
            assert_eq!(Some(mean), before.best_slot());
            assert_eq!(planner.model.action(after.policy[mean].action), certified);
            assert_eq!(after.policy[mean].action, before.policy[mean].action);
            assert!(winner < extra as usize);
            assert_eq!(planner.model.action(after.policy[winner].action), choice);
            if mean < extra as usize {
                assert_eq!(winner, mean);
            } else {
                assert!(after.policy[winner].mean < after.policy[mean].mean);
            }
        }
    }
}
