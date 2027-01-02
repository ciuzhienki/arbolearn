use super::*;
use crate::sampled::Scenarios;
use std::ops::ControlFlow::{Break, Continue};

mod halving;

fn fresh(simulations: u32) -> TreeConfig {
    TreeConfig {
        simulations,
        outcomes: Widening::Always,
        ..Default::default()
    }
}

fn visit(tree: &mut Tree<(), usize>, reward: f64) -> usize {
    let slot = tree
        .try_request::<Error>(|_, slot, _| Ok(slot))
        .unwrap()
        .unwrap()
        .action;
    assert_eq!(tree.settled_slot(), None);
    tree.resolve(terminal(reward), 0., None).unwrap();
    slot
}

#[test]
fn a_settled_vote_can_change_labels_and_a_later_winner() {
    let mut tree = Tree::new((), fresh(3), 0).unwrap();
    assert_eq!(tree.settled_slot(), None);
    assert_eq!(visit(&mut tree, 1.), 0);
    assert_eq!(visit(&mut tree, 0.), 1);
    let old = tree.outcome().unwrap();
    assert_eq!(old.recommended_targets().unwrap().value, Some(1.));
    assert_eq!(tree.settled_slot(), Some(0));
    assert_eq!(visit(&mut tree, -5.), 0);
    let new = tree.outcome().unwrap();
    assert_eq!(new.best_slot(), Some(0));
    assert_eq!(new.best_mean_slot(), Some(1));
    assert_eq!(new.recommended_targets().unwrap().value, Some(-2.));
    assert_ne!(new.training_targets().policy, old.training_targets().policy);

    // One vote can now tie the leader and win on the mean.
    tree.extend_to(4);
    assert_eq!(tree.settled_slot(), None);
    assert_eq!(visit(&mut tree, 0.), 1);
    assert_eq!(tree.settled_slot(), Some(1));
    assert_eq!(tree.outcome().unwrap().best_slot(), Some(1));
}

#[test]
fn knowing_the_next_vote_can_settle_two_remaining_visits() {
    let config = TreeConfig {
        actions: Widening::Fixed(NonZeroU32::new(2).unwrap()),
        exploration: 0.,
        ..fresh(5)
    };
    let mut tree = Tree::new((), config, 0).unwrap();
    visit(&mut tree, 1.);
    visit(&mut tree, 0.);
    visit(&mut tree, 1.);
    // The lead is only one. The next vote raises it to two, so the last vote cannot reverse it even when the mean drops.
    assert_eq!(tree.settled_slot(), Some(0));
    assert_eq!(visit(&mut tree, -9.), 0);
    assert_eq!(tree.settled_slot(), Some(0));
    assert_eq!(visit(&mut tree, 0.), 1);
    assert_eq!(tree.outcome().unwrap().best_slot(), Some(0));
}

#[test]
fn rounded_uct_ties_use_the_same_random_draw_as_a_request() {
    // The exploration bonus rounds away the strictly positive mean gap.
    for (seed, next) in [(0, 1), (1, 0)] {
        let mut tree = Tree::new((), fresh(3), seed).unwrap();
        visit(&mut tree, 2_f64.powi(-60));
        visit(&mut tree, 0.);
        assert_eq!(tree.outcome().unwrap().best_slot(), Some(0));
        let before = tree.rng.clone();
        assert_eq!(tree.settled_slot(), (next == 0).then_some(0));
        assert_eq!(tree.rng, before);
        assert_eq!(visit(&mut tree, 0.), next);
        assert_eq!(tree.outcome().unwrap().best_slot(), Some(next));
    }
}

#[test]
fn only_one_forced_extra_vote_settles_after_the_first_backup() -> Result<(), Error> {
    for width in 2..=7 {
        for simulations in 2..=width * 4 + 1 {
            let config = TreeConfig {
                actions: Widening::Fixed(NonZeroU32::new(width).unwrap()),
                schedule: RootSchedule {
                    initial_rounds: 4,
                    scenarios: Scenarios::Shared,
                },
                exploration: 0.,
                ..fresh(simulations)
            };
            let mut tree = Tree::new((), config, 17)?;
            let mut full = Tree::new((), config, 17)?;
            let propose = |_: &(), slot: usize, _: &mut Rng| Ok::<_, Error>(slot % 2);
            let mut choice = None;
            loop {
                if choice.is_none()
                    && let Break((slot, action)) = tree.try_recommend(propose)?
                {
                    assert_eq!(action, slot % 2);
                    assert_eq!(tree.settled_slot(), Some(slot));
                    assert_eq!(tree.outcome().unwrap().best_slot(), Some(slot));
                    choice = Some((slot, tree.completed()));
                }
                let next = |t: &mut Tree<(), usize>| {
                    t.try_request(propose)
                        .map(|r| r.map(|r| (r.action, r.seed)))
                };
                let row = next(&mut full)?;
                assert_eq!(next(&mut tree)?, row);
                let Some((action, _)) = row else { break };
                for t in [&mut tree, &mut full] {
                    t.resolve(terminal(action as f64), 0., None)?;
                }
            }
            let result = full.outcome().unwrap();
            let (winner, stopped) = choice.unwrap();
            let forced = simulations <= 4 * width && simulations % width == 1;
            assert_eq!(stopped == 1, forced);
            assert_eq!(winner == 0, forced);
            assert_eq!(result.best_slot(), Some(winner));
            assert_eq!(result.best_mean_slot(), Some(1));
            assert_eq!(tree.outcome().unwrap(), result);
        }
    }
    Ok(())
}

#[test]
fn extension_can_create_then_remove_a_forced_winner_while_retrying() -> Result<(), Error> {
    let config = TreeConfig {
        actions: Widening::Fixed(NonZeroU32::new(3).unwrap()),
        schedule: RootSchedule {
            initial_rounds: 3,
            ..Default::default()
        },
        ..fresh(6)
    };
    let mut tree = Tree::new((), config, 42)?;
    let propose = |_: &(), slot, _: &mut Rng| Ok::<_, Error>(slot);
    let pending = tree.try_recommend(propose)?.continue_value().unwrap().seed;
    tree.extend_to(7);
    assert!(tree.resolve(terminal(f64::NAN), 0., None).is_err());
    assert_eq!(tree.settled_slot(), None);
    assert_eq!(
        tree.try_recommend(propose)?.continue_value().unwrap().seed,
        pending
    );
    tree.resolve(terminal(-1.), 0., None)?;
    assert_eq!(tree.try_recommend(propose)?.break_value(), Some((0, 0)));
    assert_eq!(tree.completed(), 1);
    tree.extend_to(8);
    assert_eq!(tree.settled_slot(), None);
    let winner = loop {
        match tree.try_recommend(propose)? {
            Break(choice) => break choice,
            Continue(req) => {
                let reward = f64::from(req.action == 1);
                tree.resolve(terminal(reward), 0., None)?;
            }
        }
    };
    assert_eq!(winner, (1, 1));
    Ok(())
}

#[test]
fn forced_rounds_and_new_slots_can_override_the_highest_mean() {
    for budget in [3, u32::MAX] {
        let config = TreeConfig {
            actions: Widening::Fixed(NonZeroU32::new(2).unwrap()),
            schedule: RootSchedule {
                initial_rounds: budget.div_ceil(2),
                ..Default::default()
            },
            ..fresh(budget)
        };
        let mut tree = Tree::new((), config, 0).unwrap();
        visit(&mut tree, 0.);
        visit(&mut tree, 1.);
        // The final count winner has to lead the current policy too.
        assert_eq!(tree.outcome().unwrap().best_slot(), Some(1));
        assert_eq!(tree.settled_slot(), None);
        let next = tree
            .try_recommend::<Error>(|_, _, _| panic!("fixed menu"))
            .unwrap();
        assert_eq!(next.continue_value().unwrap().action, 0);
        tree.resolve(terminal(0.), 0., None).unwrap();
        assert_eq!(tree.settled_slot(), Some(0));
        assert_eq!(tree.outcome().unwrap().best_slot(), Some(0));
    }

    // A new slot with just one vote cannot disturb two tied leaders.
    let mut tree = Tree::new((), fresh(5), 0).unwrap();
    for _ in 0..4 {
        visit(&mut tree, 0.);
    }
    assert_eq!(tree.settled_slot(), Some(0));
    assert_eq!(visit(&mut tree, f64::MAX), 2);
    assert_eq!(tree.outcome().unwrap().best_slot(), Some(0));
}

#[test]
fn a_single_action_can_settle_but_multiple_finalists_need_the_budget() {
    let config = TreeConfig {
        actions: Widening::ONE,
        ..fresh(u32::MAX)
    };
    let mut tree = Tree::new((), config, 1).unwrap();
    assert_eq!(tree.settled_slot(), None);
    visit(&mut tree, 0.);
    assert_eq!(tree.settled_slot(), Some(0));
    let mut tree = Tree::new_halving((), fresh(3), 1, 2).unwrap();
    for _ in 0..3 {
        visit(&mut tree, 0.);
        assert_eq!(tree.settled_slot(), None);
    }
    // Extension resumes the last pass, with no new cuts beyond the original plan.
    tree.extend_to(5);
    let propose = |_: &(), slot, _: &mut Rng| Ok::<_, Error>(slot);
    while tree.try_recommend(propose).unwrap().is_continue() {
        tree.resolve(terminal(0.), 0., None).unwrap();
    }
    assert_eq!((tree.completed(), tree.settled_slot()), (5, None));
}

fn request(tree: &mut Tree<u32, u64>) -> Option<(u32, u64, u64, u32)> {
    tree.request(|state, rng| rng.next_u64() ^ u64::from(*state))
        .unwrap()
        .map(|req| (*req.state, req.action, req.seed, req.depth))
}

fn check(config: TreeConfig, seed: u64) {
    let mut tested = Tree::new(0, config, seed).unwrap();
    let mut reference = Tree::new(0, config, seed).unwrap();
    for budget in [1, 2, 3, 4, 5, 8, 12, 13, 16, 17, 20, 21, 32, 49] {
        tested.extend_to(budget);
        reference.extend_to(budget);
        let mut prediction = None;
        let mut recommended = None;
        loop {
            if let Some(slot) = tested.settled_slot() {
                assert_eq!(tested.outcome().unwrap().best_slot(), Some(slot));
                assert_eq!(*prediction.get_or_insert(slot), slot);
            }
            if recommended.is_none() {
                let response = tested
                    .try_recommend::<Error>(|s, _, rng| Ok(rng.next_u64() ^ u64::from(*s)))
                    .unwrap();
                match response {
                    Break((slot, action)) => {
                        assert_eq!(tested.settled_slot(), Some(slot));
                        assert_eq!(tested.policy().nth(slot).unwrap().action, action);
                        recommended = Some(slot);
                    }
                    Continue(input) => {
                        let got = (*input.state, input.action, input.seed, input.depth);
                        assert_eq!(request(&mut tested), Some(got));
                    }
                }
            }
            let next = request(&mut tested);
            assert_eq!(next, request(&mut reference));
            let Some((_, action, world, depth)) = next else {
                break;
            };
            assert_eq!(tested.settled_slot(), None);
            let edge = Backup {
                reward: ((action ^ world) % 5) as f64 - 2.,
                discount: if world.is_multiple_of(3) { 0. } else { 0.75 },
            };
            for tree in [&mut tested, &mut reference] {
                tree.resolve(edge, 0.5, Some(depth)).unwrap();
            }
        }
        let winner = reference.outcome().unwrap().best_slot();
        if prediction.is_some() {
            assert_eq!(prediction, winner);
        }
        assert_eq!(recommended, winner);
        assert_eq!(tested.settled_slot(), winner);
        assert_eq!(tested.outcome(), reference.outcome());
        assert_eq!(tested.completed(), budget);
        assert_eq!(tested.samples(), reference.samples());
    }
}

#[test]
fn all_predictions_match_full_search_without_changing_requests_or_replays() {
    let fixed = Widening::Fixed(NonZeroU32::new(3).unwrap());
    for actions in [Widening::ONE, fixed, Widening::Sqrt, Widening::Always] {
        for outcomes in [Widening::ONE, Widening::Sqrt, Widening::Always] {
            for scenarios in [Scenarios::Sequential, Scenarios::BySlot, Scenarios::Shared] {
                for seed in 0..4 {
                    let mut config = TreeConfig {
                        actions,
                        outcomes,
                        simulations: 1,
                        max_depth: 3,
                        ..Default::default()
                    };
                    config.schedule.scenarios = scenarios;
                    if actions == fixed && seed % 2 == 1 {
                        config.schedule.initial_rounds = 2;
                    }
                    if seed >= 2 {
                        config.exploration = 0.;
                    }
                    check(config, seed);
                }
            }
        }
    }
}

#[test]
fn fresh_slots_need_only_the_final_ranking() {
    let fixed = Widening::Fixed(NonZeroU32::new(7).unwrap());
    for actions in [fixed, Widening::Always] {
        let config = TreeConfig {
            actions,
            exploration: 0.,
            ..fresh(7)
        };
        let mut tree = Tree::new((), config, 0).unwrap();
        let propose = |_: &(), slot: usize, _: &mut Rng| Ok::<_, Error>(slot);
        for i in 0..7 {
            let req = tree
                .try_recommend(propose)
                .unwrap()
                .continue_value()
                .unwrap();
            assert_eq!(req.action, i);
            assert_eq!(tree.review_at, 7);
            tree.resolve(terminal(i as f64), 0., None).unwrap();
        }
        let winner = tree.try_recommend(propose).unwrap().break_value();
        assert_eq!(winner, Some((6, 6)));
        // Extending beyond the fixed width allows UCT to revisit the leader.
        tree.extend_to(8);
        assert_eq!(tree.settled_slot(), (actions == fixed).then_some(6));
    }
}

#[test]
fn first_review_accounts_for_initial_coverage_even_at_the_budget_limit() {
    for (actions, budget, first) in [
        (Widening::Sqrt, 31, 16),
        (Widening::Sqrt, 128, 65),
        (Widening::Fixed(NonZeroU32::new(15).unwrap()), 16, 15),
        (Widening::Fixed(NonZeroU32::MAX), u32::MAX, u32::MAX),
    ] {
        let mut tree = Tree::new(
            (),
            TreeConfig {
                actions,
                ..fresh(budget)
            },
            5,
        )
        .unwrap();
        let req = tree.try_recommend::<Error>(|_, slot, _| Ok(slot)).unwrap();
        assert_eq!(req.continue_value().unwrap().action, 0);
        assert_eq!(tree.review_at, first);
    }
}

#[test]
fn a_recommendation_can_stop_inside_a_run_of_cached_visits() {
    let config = TreeConfig {
        simulations: 128,
        actions: Widening::Fixed(NonZeroU32::new(2).unwrap()),
        outcomes: Widening::ONE,
        exploration: 0.,
        ..Default::default()
    };
    let mut tree = Tree::new((), config, 42).unwrap();
    let pick = |t: &mut Tree<(), usize>| {
        t.try_recommend::<Error>(|_, _, _| panic!("cached"))
            .unwrap()
            .break_value()
            .unwrap()
    };
    assert_eq!(visit(&mut tree, 1.), 0);
    assert_eq!(visit(&mut tree, 0.), 1);
    assert_eq!(pick(&mut tree), (0, 0));
    assert_eq!(pick(&mut tree), (0, 0));
    assert_eq!((tree.completed(), tree.samples()), (65, 2));
    tree.extend_to(256);
    assert_eq!(pick(&mut tree), (0, 0));
    assert_eq!((tree.completed(), tree.samples()), (129, 2));
    assert!(tree.request(|_, _| panic!("cached")).unwrap().is_none());
    assert_eq!((tree.completed(), tree.samples()), (256, 2));
    assert_eq!(tree.outcome().unwrap().best_slot(), Some(0));
}

#[test]
fn extend_while_retrying_a_deep_request_then_resume_cached_visits() {
    let config = TreeConfig {
        simulations: 16,
        actions: Widening::Fixed(NonZeroU32::new(2).unwrap()),
        outcomes: Widening::ONE,
        max_depth: 3,
        exploration: 0.,
        ..Default::default()
    };
    let mut tree = Tree::new(0, config, 42).unwrap();
    let mut reference = Tree::new(0, config, 42).unwrap();
    let propose = |_: &u32, slot: usize, _: &mut Rng| Ok::<_, Error>(slot);
    for (depth, action) in [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)] {
        let expected = reference.try_request(propose).unwrap().unwrap();
        let row = (
            *expected.state,
            expected.action,
            expected.seed,
            expected.depth,
        );
        assert_eq!((row.0, row.1, row.3), (depth - 1, action, depth));
        if (depth, action) == (2, 0) {
            // The root edge is cached. A failed child proposal must consume no stream.
            let before = tree.rng.clone();
            assert!(
                tree.try_recommend::<Error>(|state, slot, rng| {
                    assert_eq!((*state, slot), (1, 0));
                    rng.next_u64();
                    Err(Error::InvalidUtility)
                })
                .is_err()
            );
            assert_eq!(tree.rng, before);
            let req = tree.try_request(propose).unwrap().unwrap();
            assert_eq!((*req.state, req.action, req.seed, req.depth), row);
            let overflow = Backup {
                reward: f64::MAX,
                discount: 1.,
            };
            assert!(tree.resolve(overflow, f64::MAX, Some(depth)).is_err());
            for t in [&mut tree, &mut reference] {
                t.extend_to(31);
                t.extend_to(1); // A smaller budget cannot cancel an outstanding request.
                assert_eq!((t.completed(), t.samples(), t.settled_slot()), (2, 2, None));
            }
        }
        let req = tree
            .try_recommend(propose)
            .unwrap()
            .continue_value()
            .unwrap();
        assert_eq!((*req.state, req.action, req.seed, req.depth), row);
        let edge = Backup {
            reward: f64::from(action == 0),
            discount: 1.,
        };
        for t in [&mut tree, &mut reference] {
            t.resolve(edge, 0., Some(depth)).unwrap();
        }
    }

    // The other twenty-five visits need no simulator. Slot zero leads 15 to 1 after 16 visits and is next, enough to settle all 15 remaining votes.
    let pick = tree
        .try_recommend::<Error>(|_, _, _| panic!("cached"))
        .unwrap();
    assert_eq!(pick.break_value(), Some((0, 0)));
    assert_eq!((tree.completed(), tree.samples()), (16, 6));
    for t in [&mut tree, &mut reference] {
        assert!(t.try_request(propose).unwrap().is_none());
        assert_eq!((t.completed(), t.samples()), (31, 6));
    }
    assert_eq!(tree.rng, reference.rng);
    assert_eq!(tree.outcome(), reference.outcome());
}
