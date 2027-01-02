//! The first round of a fixed-width tree can finish before any replay.

use super::{repeated::reference, *};
use crate::rl::{
    End,
    planning::proposals::_tests::{Guided, dynamics},
};
use crate::sampled::{RootSchedule, Scenarios, Widening};
use std::num::NonZeroU32;

fn fixed(width: u32) -> Widening {
    Widening::Fixed(NonZeroU32::new(width).unwrap())
}

const MODES: [Scenarios; 3] = [Scenarios::Sequential, Scenarios::BySlot, Scenarios::Shared];

#[test]
fn cached_first_round_matches_the_tree_even_with_unopened_slots() {
    let roots = [(4, &0), (5, &3), (39, &2), (919, &1), (9, &5)];
    for scenarios in MODES {
        for (width, budget, initial_rounds) in [(8, 8, 1), (8, 5, 3), (u32::MAX, 3, 2), (1, 1, 1)] {
            let mut actor = SampledPlanner::new(dynamics, Guided::default(), budget);
            actor.config.max_depth = 1;
            actor.config.actions = fixed(width);
            actor.config.schedule = RootSchedule {
                initial_rounds,
                scenarios,
            };
            for (outcomes, gamma, lambda) in [
                (Widening::Sqrt, 0.93, 0.4),
                (Widening::ONE, 1., 1.),
                (fixed(3), 0.8, 0.),
                (Widening::Sqrt, 0., 1.),
            ] {
                actor.config.outcomes = outcomes;
                actor.gamma = gamma;
                actor.lambda = lambda;
                let expected = roots
                    .iter()
                    .map(|&root| reference(&actor, root, None).outcome().unwrap())
                    .collect::<Vec<_>>();
                for limit in [None, Some(1), Some(3), Some(20)] {
                    actor.batch_limit = limit.and_then(std::num::NonZeroUsize::new);
                    let actual = actor.search(&roots).unwrap();
                    assert_eq!(actual, expected);
                    assert!(actual.iter().all(|row| row.information_sets == 1
                        && row.edges == budget as usize
                        && row.policy.len() == budget as usize
                        && row.policy.iter().all(|m| m.visits == 1)));
                }
            }
        }
    }
}

#[test]
fn halving_still_requires_full_coverage_and_pairs_only_fresh_shared_draws() {
    let roots = [(2, &3), (7, &5)];
    let mut actor = SampledPlanner::new(dynamics, Guided::default(), 3);
    actor.config.max_depth = 1;
    actor.config.actions = fixed(4);
    assert_eq!(
        actor.search_halving(&roots, 2),
        Err(Error::Search(sampled::Error::InvalidConfig))
    );
    assert!(actor.model.batches.is_empty());
    actor.config.simulations = 4;
    for scenarios in MODES {
        actor.config.schedule.scenarios = scenarios;
        for outcomes in [Widening::Sqrt, Widening::ONE, Widening::Always] {
            actor.config.outcomes = outcomes;
            let paired = scenarios == Scenarios::Shared && outcomes == Widening::Always;
            assert_eq!(actor.paired_halving(2).is_ok(), paired);
            for (&root, result) in roots.iter().zip(actor.search_halving(&roots, 2).unwrap()) {
                assert_eq!(
                    result,
                    reference(&actor, root, Some(2)).finalists().unwrap()
                );
                if paired {
                    assert_eq!(result.ranked_before_final(), Some(false));
                    assert_eq!(result.paired_estimates().unwrap(), result.retained());
                } else {
                    assert_eq!(result.ranked_before_final(), None);
                    assert_eq!(
                        result.paired_estimates(),
                        Err(sampled::Error::InvalidConfig)
                    );
                }
            }
        }
    }
}

#[test]
fn sqrt_halving_batches_the_same_menu_as_a_fixed_one_level_tree() {
    let roots = [(2, &3), (7, &5), (9, &0), (18, &1)];
    for scenarios in MODES {
        for (budget, initial_rounds, width, minimum) in
            [(2, 2, 1, 1), (10, 4, 2, 1), (16, 1, 4, 2), (18, 1, 5, 3)]
        {
            let mut actor = SampledPlanner::new(dynamics, Guided::default(), budget);
            actor.config.max_depth = 1;
            actor.config.schedule = RootSchedule {
                initial_rounds,
                scenarios,
            };
            actor.gamma = 0.95;
            actor.lambda = 0.6;
            for outcomes in [Widening::Always, Widening::Sqrt, Widening::ONE] {
                actor.config.outcomes = outcomes;
                actor.config.actions = fixed(width);
                let expected = roots
                    .iter()
                    .map(|&r| reference(&actor, r, Some(minimum)).finalists().unwrap())
                    .collect::<Vec<_>>();
                actor.config.actions = Widening::Sqrt;
                for limit in [None, Some(1), Some(3)] {
                    actor.batch_limit = limit.and_then(std::num::NonZeroUsize::new);
                    actor.model.batches.clear();
                    assert_eq!(actor.search_halving(&roots, minimum).unwrap(), expected);
                    if outcomes == Widening::Always && limit.is_none() {
                        // Two continuing rows, one terminal, one truncation.
                        assert_eq!(actor.model.batches[1].len(), 3 * width as usize);
                    }
                }
            }
        }
    }
}

#[test]
fn batched_halving_shares_only_the_initial_schedule() {
    let roots = [(12, &5), (21, &3), (12, &5), (9, &0), (12, &5)];
    let mut actor = SampledPlanner::new(dynamics, Guided::default(), 1);
    actor.batch_limit = std::num::NonZeroUsize::new(2);
    actor.config.schedule.scenarios = Scenarios::Shared;
    // Reuse a planner across an elimination sweep, cached trees, and a single pass. Repeated roots straddle batch boundaries.
    for (budget, passes, width, outcomes) in [
        (18, 1, 5, Widening::Always),
        (17, 4, 4, Widening::ONE),
        (16, 2, 4, Widening::Sqrt),
        (2, 1, 2, Widening::Always),
    ] {
        actor.config.simulations = budget;
        actor.config.schedule.initial_rounds = passes;
        actor.config.outcomes = outcomes;
        for depth in [1, 3] {
            actor.config.max_depth = depth;
            // Fixing the menu is equivalent only at depth one. Below the root UCT widens each node from its own visits.
            actor.config.actions = if depth == 1 {
                fixed(width)
            } else {
                Widening::Sqrt
            };
            let expected = roots
                .iter()
                .map(|&r| reference(&actor, r, Some(2)).finalists().unwrap())
                .collect::<Vec<_>>();
            actor.config.actions = Widening::Sqrt;
            let rows = actor.search_halving(&roots, 2).unwrap();
            assert!(rows.iter().all(|x| x.root().policy.len() == width as usize));
            assert_eq!(rows, expected);
        }
    }
}

#[test]
fn sqrt_halving_reuses_the_same_decision_for_acting_and_reanalysis() {
    use crate::rl::{Policy, reanalyze};

    let roots = [(2, &3), (7, &5)];
    // The first pass uses five visits. Thirteen remain for two survivors,
    // so the shared, fresh readout must handle a partial last round.
    let mut actor = SampledPlanner::new(dynamics, Guided::default(), 18);
    actor.config.outcomes = Widening::Always;
    actor.config.schedule.scenarios = Scenarios::Shared;
    assert_eq!(
        actor.search_halving(&roots, 6),
        Err(Error::Search(sampled::Error::InvalidConfig))
    );
    assert!(actor.model.batches.is_empty());
    for paired in [false, true] {
        let mut policy = if paired {
            actor.paired_halving(2).unwrap()
        } else {
            actor.halving(2).unwrap()
        };
        let replay = reanalyze(&mut policy, roots).unwrap();
        for ((seed, state), decision) in roots.into_iter().zip(replay) {
            assert_eq!(decision, policy.act(state, &mut Rng::new(seed)).unwrap());
        }
    }
}

#[test]
fn default_frontier_is_linear_in_roots_and_visits_and_limits_can_override_it() {
    let roots = [(1, &3), (2, &4), (3, &5)];
    let sizes = |count: usize, budget: u32, limit: Option<usize>| {
        let mut actor = SampledPlanner::new(dynamics, Guided::default(), budget);
        actor.config.actions = fixed(11);
        actor.config.max_depth = 1;
        if let Some(n) = limit {
            actor = actor.with_batch_limit(n);
        }
        actor.search(&roots[..count]).unwrap();
        actor.model.batches.iter().map(Vec::len).collect::<Vec<_>>()
    };
    assert_eq!(sizes(1, 7, None), [1, 7]);
    assert_eq!(sizes(3, 7, None), [3, 7, 7, 7]);
    assert_eq!(sizes(3, 2, None), [3, 3, 3]);
    assert_eq!(sizes(1, 7, Some(0)), [1; 8]);
    assert_eq!(sizes(3, 7, Some(5)), [3, 5, 5, 5, 5, 1]);
    assert_eq!(sizes(3, 7, Some(64)), [3, 21]);
}

#[test]
fn counting_a_live_child_does_not_require_storing_it_until_a_revisit_is_possible() {
    let mut actor = SampledPlanner::new(dynamics, Guided::default(), 6);
    actor.config.actions = fixed(6);
    actor.config.max_depth = 2;
    let roots = [(2, &5)];
    let out = actor.search(&roots).unwrap().remove(0);
    assert_eq!(out.information_sets, 7);
    assert_eq!(actor.model.batches.len(), 2);
    assert_eq!(out, reference(&actor, roots[0], None).outcome().unwrap());
    actor.config.max_depth = 1;
    actor.config.simulations += 1;
    actor.config.outcomes = Widening::ONE;
    actor.model.batches.clear();
    let out = actor.search(&roots).unwrap().remove(0);
    assert_eq!(out.policy.len(), 6);
    assert_eq!(out.policy.iter().map(|m| m.visits).sum::<u32>(), 7);
    assert_eq!(actor.model.batches.len(), 7);
    assert_eq!(out, reference(&actor, roots[0], None).outcome().unwrap());
}

#[test]
fn fixed_and_sqrt_roots_match_the_tree_across_the_first_revisit() {
    let roots = [(0, &0), (1, &2), (4, &3), (11, &5)];
    for scenarios in MODES {
        for (actions, first) in [(Widening::Sqrt, 2), (fixed(7), 7)] {
            for budget in [1, first, first + 1] {
                let mut actor = SampledPlanner::new(dynamics, Guided::default(), budget);
                actor.config.actions = actions;
                actor.config.schedule.scenarios = scenarios;
                for (gamma, lambda) in [(1., 1.), (1., 0.), (0., 1.), (0.7, 0.9)] {
                    actor.gamma = gamma;
                    actor.lambda = lambda;
                    let expected = roots
                        .iter()
                        .map(|&r| reference(&actor, r, None).outcome().unwrap())
                        .collect::<Vec<_>>();
                    assert_eq!(actor.search(&roots).unwrap(), expected);
                }
            }
        }
    }
}

#[derive(Default)]
struct Duplicates {
    batches: Vec<Vec<i32>>,
    fail: Option<&'static str>,
}

impl Proposal<i32> for Duplicates {
    type Action = usize;
    type Candidate = usize;
    type Parameters = ();
    type Error = &'static str;

    fn draw(&self, _: &i32, _: &(), slot: usize, _: &mut Rng) -> Result<usize, Self::Error> {
        if slot == 4 && self.fail == Some("draw") {
            return Err("draw");
        }
        Ok(slot % 4)
    }

    fn action(&self, candidate: usize) -> usize {
        candidate
    }

    fn predict(
        &mut self,
        states: &[&i32],
        out: &mut Vec<Prediction<()>>,
    ) -> Result<(), Self::Error> {
        self.batches.push(states.iter().map(|&&s| s).collect());
        for &&s in states {
            let value = match (s < 0, self.fail) {
                (true, Some("predict")) => return Err("predict"),
                (true, Some("short")) => return Ok(()),
                (true, Some("nan")) => f64::NAN,
                _ => f64::from(s),
            };
            out.push(Prediction { policy: (), value });
        }
        Ok(())
    }
}

#[test]
fn a_fused_leaf_breaks_the_same_root_tie_in_one_step_a_tree_and_a_sweep() {
    use crate::rl::{
        Discrete, Policy,
        planning::{Deterministic, OneStep},
    };
    use crate::root::Rule;

    // The product with 3 rounds to half an ulp at 1, but its exact
    // value is slightly greater. A rounded product selects slot zero.
    let transition = |slot: usize| match slot {
        0 => Step::terminal(0, 1.),
        _ => Step {
            discount: (2f64.powi(-53) / 3.).next_up(),
            ..Step::new(3, 1.)
        },
    };
    let mut model = Deterministic::new(
        1.,
        |_: &i32, slot| Ok::<_, ()>(transition(slot).map_observation(|s| Discrete::new(s, [0, 1]))),
        |obs| f64::from(obs.state),
    )
    .unwrap();
    let one = OneStep::new(&mut model)
        .act(&Discrete::new(0, [0, 1]), &mut Rng::new(7))
        .unwrap();
    assert_eq!(one.info.values, [(0, 1.), (1, 1f64.next_up())]);
    assert_eq!(one.action, 1);

    for initial_rounds in [1, 3] {
        let mut sweep = SampledPlanner::repeated_sweep(
            |_: &i32, &slot: &usize, _: &mut Rng| Ok::<_, ()>(transition(slot)),
            Duplicates::default(),
            2,
            RootSchedule {
                initial_rounds,
                scenarios: Scenarios::Shared,
            },
        )
        .unwrap()
        .with_rule(Rule::Argmax);
        let mut tree = sampled::Tree::new(0, sweep.config, 7).unwrap();
        while let Some(r) = tree.try_request::<sampled::Error>(|_, i, _| Ok(i)).unwrap() {
            let step = transition(r.action);
            tree.resolve(step.backup(1.), f64::from(step.observation), None)
                .unwrap();
        }
        let root = tree.outcome().unwrap();
        assert_eq!(root.best_slot(), Some(one.action));
        assert_eq!(sweep.search(&[(7, &0)]).unwrap(), [root]);
        let choice = sweep.act(&0, &mut Rng::new(7)).unwrap();
        assert_eq!(choice.action, one.action);
        assert_eq!(choice.info.policy, [(0, 0.), (1, 1.)]);
    }
}

#[test]
fn repeated_slots_only_batch_live_successors_and_leave_no_partial_result_on_failure() {
    let step = |_: &i32, &a: &usize, _: &mut Rng| {
        Ok::<_, ()>(match a {
            0 => Step::terminal(-99, 1.),
            1 => Step {
                discount: 0.,
                ..Step::new(-99, 1.)
            },
            2 => Step::new(-2, 1.),
            _ => Step {
                end: End::Truncated,
                ..Step::new(-3, 1.)
            },
        })
    };
    let mut actor = SampledPlanner::new(step, Duplicates::default(), 12).with_batch_limit(4);
    actor.config.actions = fixed(12);
    actor.config.max_depth = 1;
    let roots = [(1, &0)];
    let expected = actor.search(&roots).unwrap();
    assert_eq!(
        actor.model.batches,
        [vec![0], vec![-2, -3, -2, -3], vec![-2, -3]]
    );
    assert_eq!(expected[0].policy.len(), 12);
    for (slot, arm) in expected[0].policy.iter().enumerate() {
        assert_eq!((arm.action, arm.visits), (slot % 4, 1));
        assert_eq!(arm.mean, [1., 1., -1., -2.][slot % 4]);
    }
    actor.config.max_depth = 16;
    for lambda in [1., 0.5, 0.] {
        actor.lambda = lambda;
        let group = actor.search(&roots).unwrap();
        // Three live continuations and three truncations have values,
        // but only live continuations with positive trace weight open nodes.
        assert_eq!(group[0].information_sets, if lambda == 0. { 1 } else { 4 });
        assert_eq!(group[0].policy, expected[0].policy);
    }
    actor.config.max_depth = 1;
    actor.lambda = 1.;
    for (fail, error) in [
        ("draw", Error::Proposal("draw")),
        ("predict", Error::Proposal("predict")),
        (
            "short",
            Error::Count {
                expected: 4,
                received: 0,
            },
        ),
        ("nan", Error::Search(sampled::Error::InvalidUtility)),
    ] {
        actor.model.fail = Some(fail);
        assert_eq!(actor.search(&roots), Err(error));
        actor.model.fail = None;
        assert_eq!(actor.search(&roots).unwrap(), expected);
    }
}

#[test]
fn invalid_transitions_abort_the_whole_group() {
    let mut actor = SampledPlanner::new(dynamics, Guided::default(), 3);
    actor.config.actions = fixed(4);
    actor.config.max_depth = 1;
    for (state, error) in [
        (6, Error::Search(sampled::Error::InvalidUtility)),
        (7, Error::Search(sampled::Error::InvalidDiscount)),
        (8, Error::Dynamics("simulation")),
    ] {
        assert_eq!(actor.search(&[(9, &3), (8, &state)]), Err(error));
    }
}
