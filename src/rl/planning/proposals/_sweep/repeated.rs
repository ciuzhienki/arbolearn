use super::*;
use crate::rl::planning::{
    Generator,
    proposals::_tests::{Guided, dynamics},
};
use crate::rl::{End, Policy};
use crate::sampled::{RootSchedule, Scenarios, Tree, Widening};
use std::num::NonZeroU32;

fn schedule(rounds: u32, scenarios: Scenarios) -> RootSchedule {
    RootSchedule {
        initial_rounds: rounds,
        scenarios,
    }
}

fn fixed(n: u32) -> Widening {
    Widening::Fixed(NonZeroU32::new(n).unwrap())
}

// Mix terminal and bootstrapped outcomes within a single proposal stream.
fn mixed(&s: &i32, &a: &f64, rng: &mut Rng) -> Result<Step<i32>, &'static str> {
    let mut step = Step::new(s - 1, a + rng.open01());
    step.discount = 0.8;
    step.end = match rng.index(3) {
        Some(0) => End::Terminated,
        Some(1) => End::Truncated,
        _ => End::Continuing,
    };
    Ok(step)
}

// Always drive a tree directly. A second planner could select the same fast path.
pub(super) fn reference<T>(
    actor: &SampledPlanner<T, Guided>,
    (seed, state): (u64, &i32),
    minimum: Option<u32>,
) -> Tree<i32, (i32, f64)>
where
    T: Fn(&i32, &f64, &mut Rng) -> Result<Step<i32>, &'static str>,
{
    let trace = Lambda::new(actor.lambda).unwrap();
    let mut tree = match minimum {
        Some(k) => Tree::new_halving(*state, actor.config, seed, k),
        None => Tree::new(*state, actor.config, seed),
    }
    .unwrap();
    while let Some(req) = tree
        .try_request(|s, slot, rng| {
            Ok::<_, sampled::Error>(actor.model.draw(s, s, slot, rng).unwrap())
        })
        .unwrap()
    {
        let step = (actor.step)(
            req.state,
            &actor.model.action(req.action),
            &mut Rng::new(req.seed),
        )
        .unwrap();
        let edge = step.backup(actor.gamma);
        if edge.discount == 0. {
            tree.resolve(edge, 0., None).unwrap();
        } else {
            let v = f64::from(step.observation);
            let child = (step.end == End::Continuing).then_some(step.observation);
            tree.resolve(predicted_edge(&step, actor.gamma, trace, v), v, child)
                .unwrap();
        }
    }
    tree
}

#[test]
fn same_root_as_the_tree_for_partial_and_full_rounds_and_adaptive_tail() {
    let roots = [(7, &1), (21, &4), (32, &3), (917, &2)];
    for scenarios in [Scenarios::Sequential, Scenarios::Shared, Scenarios::BySlot] {
        for budget in [2, 5, 8, 15, 23, 25, 26, 67] {
            for (gamma, lambda) in [(0., 1.), (0.93, 1.), (1., 0.3), (0.7, 0.)] {
                let mut actor = SampledPlanner::repeated_sweep(
                    mixed,
                    Guided::default(),
                    5,
                    schedule(5, scenarios),
                )
                .unwrap();
                actor.config.simulations = budget;
                actor.gamma = gamma;
                actor.lambda = lambda;
                let expected = roots
                    .iter()
                    .map(|&root| reference(&actor, root, None).outcome().unwrap())
                    .collect::<Vec<_>>();
                for n in [1, 3, 11, 100] {
                    actor = actor.with_batch_limit(n);
                    actor.model.batches.clear();
                    assert_eq!(actor.search(&roots).unwrap(), expected);
                    assert!(actor.model.batches.iter().all(|calls| calls.len() <= n));
                }
            }
        }
    }
}

#[test]
fn repeat_visits_batch_each_round_and_greedy_play_uses_the_means() {
    let schedule = schedule(4, Scenarios::Shared);
    let mut actor =
        SampledPlanner::repeated_sweep(dynamics, Guided::default(), 7, schedule).unwrap();
    let inputs = [(3, &3), (99, &4), (113, &5)];
    let roots = actor.search(&inputs).unwrap();
    assert_eq!(
        actor.model.batches.iter().map(Vec::len).collect::<Vec<_>>(),
        [3, 21, 21, 21, 21]
    );
    for out in roots {
        assert!(out.policy.iter().all(|slot| slot.visits == 4));
    }
    for seed in 0..32 {
        let d = actor.act(&3, &mut Rng::new(seed)).unwrap();
        assert!(d.info.policy.iter().all(|&((s, sample), p)| {
            let control = f64::from(s) + sample;
            control <= d.action && p == f64::from(control == d.action)
        }));
    }
}

#[test]
fn tiny_residual_and_opposite_extremes_survive_batched_visits() {
    // The rounded product is 1, so a separate multiply and add loses the entire return.
    let gap = 2f64.powi(-27);
    let step = |_: &(), _: &(), _: &mut Rng| {
        Ok::<_, ()>(Step {
            discount: 1. - gap,
            ..Step::new((), -1.)
        })
    };
    let generator = Generator::new(|_: &(), _| (), |_| 1. + gap);
    let mut tree = SampledPlanner::new(step, generator, 1);
    let mut sweep = SampledPlanner::sweep(step, generator, 1);
    let mut repeated =
        SampledPlanner::repeated_sweep(step, generator, 1, schedule(3, Scenarios::BySlot)).unwrap();
    for actor in [&mut tree, &mut sweep, &mut repeated] {
        assert_eq!(
            actor.search(&[(7, &())]).unwrap()[0].policy[0].mean,
            -gap * gap
        );
    }
    let mut sign = 1.;
    let extreme = |_: &(), _: &(), _: &mut Rng| {
        sign = -sign;
        Ok::<_, ()>(Step::terminal((), sign * f64::MAX))
    };
    let mut actor =
        SampledPlanner::repeated_sweep(extreme, generator, 1, schedule(2, Scenarios::Sequential))
            .unwrap();
    assert_eq!(actor.search(&[(7, &())]).unwrap()[0].policy[0].mean, 0.);
}

#[test]
fn invalid_rounds_width_and_budget_overflow_fail_at_construction() {
    for (width, rounds) in [(0, 1), (2, 0), (u32::MAX, 2), (2, u32::MAX)] {
        assert!(matches!(
            SampledPlanner::repeated_sweep(
                dynamics,
                Guided::default(),
                width,
                schedule(rounds, Scenarios::Shared)
            ),
            Err(sampled::Error::InvalidConfig)
        ));
    }
}

#[test]
fn a_single_slot_accepts_the_largest_complete_round_count() {
    let model = Generator::new(|_: &(), _| (), |_| 0.);
    let mut planner = SampledPlanner::repeated_sweep(
        |_: &(), _: &(), _: &mut Rng| Err(()),
        model,
        1,
        schedule(u32::MAX, Scenarios::Sequential),
    )
    .unwrap();
    // Stop at the first simulation, after initial probabilities have been prepared.
    assert!(matches!(
        planner.search(&[(3, &())]),
        Err(Error::Dynamics(()))
    ));
}

#[test]
fn halving_agrees_with_individual_trees_and_preserves_scopes() {
    let roots = [(7, &1), (21, &4), (32, &3), (917, &2)];
    for scenarios in [Scenarios::Sequential, Scenarios::Shared, Scenarios::BySlot] {
        for budget in [10, 11, 16, 23, 63] {
            let mut actor =
                SampledPlanner::repeated_sweep(mixed, Guided::default(), 5, schedule(2, scenarios))
                    .unwrap();
            actor.gamma = 0.93;
            actor.lambda = 0.65;
            actor.config.simulations = budget;
            actor.batch_limit = std::num::NonZeroUsize::new(3);
            let results = actor.search_halving(&roots, 2).unwrap();
            assert_eq!(results.len(), roots.len());
            for (&root, result) in roots.iter().zip(results) {
                assert_eq!(
                    result,
                    reference(&actor, root, Some(2)).finalists().unwrap()
                );
            }
        }
    }
}

#[test]
fn inference_follows_the_survivors_and_stops_at_each_barrier() {
    let mut actor = SampledPlanner::repeated_sweep(
        dynamics,
        Guided::default(),
        8,
        schedule(1, Scenarios::Shared),
    )
    .unwrap();
    actor.config.simulations = 25;
    let inputs = [(3, &3), (99, &4), (113, &5)];
    let results = actor.search_halving(&inputs, 2).unwrap();
    assert_eq!(
        actor.model.batches.iter().map(Vec::len).collect::<Vec<_>>(),
        [3, 24, 12, 12, 6, 6, 6, 6, 3]
    );
    assert!(results.iter().all(|out| out.slots().len() == 2));
    actor.batch_limit = std::num::NonZeroUsize::new(1);
    assert_eq!(results, actor.search_halving(&inputs, 2).unwrap());
}

#[test]
fn halving_keeps_the_tree_for_cached_outcomes() {
    let mut actor = SampledPlanner::repeated_sweep(
        dynamics,
        Guided::default(),
        8,
        schedule(1, Scenarios::Shared),
    )
    .unwrap();
    actor.config.simulations = 24;
    actor.config.outcomes = sampled::Widening::ONE;
    actor.config.max_depth = 2;
    let results = actor.search_halving(&[(3, &5)], 2).unwrap();
    assert!(results[0].root().information_sets > 1);
    assert!(results[0].root().edges > 8);
    assert_eq!(results[0].slots().len(), 2);
}

#[test]
fn scheduled_revisits_batch_until_the_first_possible_replay_or_adaptive_choice() {
    let roots = [(19, &5)];
    for (outcomes, initial, budget, sizes) in [
        (Widening::Sqrt, 3, 9, vec![1, 5, 4]),
        (Widening::Sqrt, 3, 10, vec![1, 5, 5]),
        (Widening::Sqrt, 3, 11, vec![1; 12]),
        (fixed(3), 4, 15, vec![1, 5, 5, 5]),
        (fixed(3), 4, 16, vec![1; 17]),
        (fixed(3), 1, 6, vec![1; 7]),
    ] {
        let mut actor = SampledPlanner::new(dynamics, Guided::default(), budget);
        actor.config.max_depth = 2;
        actor.config.actions = fixed(5);
        actor.config.outcomes = outcomes;
        actor.config.schedule = schedule(initial, Scenarios::BySlot);
        let tree = reference(&actor, roots[0], None);
        assert_eq!(actor.search(&roots).unwrap(), [tree.outcome().unwrap()]);
        assert_eq!(tree.samples(), budget);
        assert_eq!(
            actor.model.batches.iter().map(Vec::len).collect::<Vec<_>>(),
            sizes
        );
    }
}

#[test]
fn a_partial_halving_round_can_replay_a_survivor_before_the_average_reaches_two() {
    let roots = [(29, &5)];
    for (outcomes, minimum, budget, sizes) in [
        (Widening::Sqrt, 2, 12, vec![1, 8, 4]),
        (Widening::Sqrt, 2, 13, vec![1; 14]),
        (Widening::Sqrt, 5, 13, vec![1, 8, 5]),
        (fixed(3), 2, 13, vec![1, 8, 4, 1]),
        (fixed(3), 2, 14, vec![1, 8, 4, 2]),
        (fixed(3), 2, 15, vec![1; 16]),
    ] {
        let mut actor = SampledPlanner::new(dynamics, Guided::default(), budget);
        actor.config.max_depth = 2;
        actor.config.actions = fixed(8);
        actor.config.outcomes = outcomes;
        actor.config.schedule = schedule(1, Scenarios::Shared);
        let tree = reference(&actor, roots[0], Some(minimum));
        let actual = actor.search_halving(&roots, minimum).unwrap();
        assert_eq!(actual, [tree.finalists().unwrap()]);
        assert_eq!(actual[0].ranked_before_final(), None);
        assert_eq!(
            actor.model.batches.iter().map(Vec::len).collect::<Vec<_>>(),
            sizes
        );
    }
}

#[test]
fn fresh_revisits_preserve_mixed_returns_counts_and_streams_across_batch_boundaries() {
    let roots = [(7, &1), (21, &4), (32, &3), (917, &2)];
    for scenarios in [Scenarios::Sequential, Scenarios::BySlot, Scenarios::Shared] {
        for (outcomes, initial, budget, minimum) in [
            (Widening::Sqrt, 2, 13, None),
            (fixed(3), 3, 20, None),
            (Widening::Sqrt, 1, 10, Some(2)),
            (fixed(3), 1, 11, Some(2)),
            (fixed(4), 2, 18, Some(2)),
        ] {
            let mut actor = SampledPlanner::new(mixed, Guided::default(), budget);
            actor.config.actions = fixed(7);
            actor.config.outcomes = outcomes;
            actor.config.schedule = schedule(initial, scenarios);
            for (gamma, lambda) in [(1., 1.), (0.93, 0.4), (1., 0.), (0., 1.)] {
                actor.gamma = gamma;
                actor.lambda = lambda;
                let trees = roots
                    .iter()
                    .map(|&r| reference(&actor, r, minimum))
                    .collect::<Vec<_>>();
                for limit in [1, 3, 23] {
                    actor = actor.with_batch_limit(limit);
                    actor.model.batches.clear();
                    if let Some(k) = minimum {
                        let expected = trees
                            .iter()
                            .map(|t| t.finalists().unwrap())
                            .collect::<Vec<_>>();
                        assert_eq!(actor.search_halving(&roots, k).unwrap(), expected);
                    } else {
                        let expected = trees
                            .iter()
                            .map(|t| t.outcome().unwrap())
                            .collect::<Vec<_>>();
                        assert_eq!(actor.search(&roots).unwrap(), expected);
                    }
                    assert!(actor.model.batches.iter().all(|b| b.len() <= limit));
                }
            }
        }
    }
}
