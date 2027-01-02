use super::*;
use crate::sampled::{Tree, TreeConfig};
use crate::utility::Backup;
use std::num::NonZeroU32;

fn config(budget: u32) -> TreeConfig {
    TreeConfig {
        simulations: budget,
        actions: Widening::Fixed(NonZeroU32::new(3).unwrap()),
        outcomes: Widening::Always,
        exploration: 0.,
        ..Default::default()
    }
}

fn terminal(reward: f64) -> Backup<f64> {
    Backup {
        reward,
        discount: 0.,
    }
}

fn drive(tree: &mut Tree<(), usize>, requests: &mut Vec<(usize, u64)>) {
    while let Some(req) = tree.try_request::<Error>(|_, slot, _| Ok(slot)).unwrap() {
        let (arm, seed) = (req.action, req.seed);
        requests.push((arm, seed));
        tree.resolve(terminal(arm as f64), 0., None).unwrap();
    }
}

#[test]
fn partial_rounds_resume_before_uct_and_retries_keep_the_pending_scenario() {
    let schedule = RootSchedule {
        initial_rounds: 3,
        scenarios: Scenarios::BySlot,
    };
    let mut tree = Tree::new(
        (),
        TreeConfig {
            schedule,
            ..config(4)
        },
        41,
    )
    .unwrap();
    let mut seen = Vec::new();
    drive(&mut tree, &mut seen);
    assert_eq!(
        tree.policy().map(|m| m.visits).collect::<Vec<_>>(),
        [2, 1, 1]
    );
    tree.extend_to(11);
    let pending = tree.request(|_, _| 99).unwrap().unwrap();
    let seed = pending.seed;
    assert_eq!(pending.action, 1);
    assert_eq!(
        tree.resolve(terminal(f64::NAN), 0., None),
        Err(Error::InvalidUtility)
    );
    assert_eq!(tree.request(|_, _| 99).unwrap().unwrap().seed, seed);
    drive(&mut tree, &mut seen);
    assert_eq!(
        tree.policy().map(|m| m.visits).collect::<Vec<_>>(),
        [3, 3, 5]
    );
    assert_eq!(
        seen.iter().map(|&(a, _)| a).collect::<Vec<_>>(),
        [0, 1, 2, 0, 1, 2, 0, 1, 2, 2, 2]
    );
    let mut uninterrupted = Tree::new(
        (),
        TreeConfig {
            schedule,
            ..config(11)
        },
        41,
    )
    .unwrap();
    let mut expected = Vec::new();
    drive(&mut uninterrupted, &mut expected);
    assert_eq!(seen, expected);
    assert_eq!(tree.outcome(), uninterrupted.outcome());
}

#[test]
fn cached_visits_skip_no_draws_and_distinct_slots_can_share_scenarios() {
    let run = |scenarios, outcomes| {
        let schedule = RootSchedule {
            initial_rounds: 9,
            scenarios,
        };
        let mut tree = Tree::new(
            (),
            TreeConfig {
                outcomes,
                schedule,
                ..config(27)
            },
            43,
        )
        .unwrap();
        let mut seen = Vec::new();
        drive(&mut tree, &mut seen);
        assert_eq!(tree.samples() as usize, seen.len());
        assert_eq!(tree.completed(), 27);
        seen
    };
    let independent = run(Scenarios::BySlot, Widening::Always);
    assert_eq!(
        independent
            .iter()
            .map(|r| r.1)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        27
    );
    let paired = run(Scenarios::Shared, Widening::Always);
    for (round, other) in paired
        .as_chunks::<3>()
        .0
        .iter()
        .zip(independent.as_chunks::<3>().0)
    {
        assert!(round.iter().all(|entry| entry.1 == other[0].1));
    }
    for (scenarios, reference) in [
        (Scenarios::BySlot, independent),
        (Scenarios::Shared, paired),
    ] {
        assert_eq!(run(scenarios, Widening::Sqrt), reference[..9]);
        assert_eq!(run(scenarios, Widening::ONE), reference[..3]);
    }
}

#[test]
fn schedule_does_not_pair_successors_below_the_root() {
    let config = TreeConfig {
        max_depth: 2,
        outcomes: Widening::ONE,
        ..config(6)
    };
    let schedule = RootSchedule {
        initial_rounds: 2,
        scenarios: Scenarios::Shared,
    };
    let mut tree = Tree::new(0usize, TreeConfig { schedule, ..config }, 203).unwrap();
    let mut seeds = Vec::new();
    while let Some(req) = tree.request(|_, _| ()).unwrap() {
        let depth = req.depth;
        seeds.push(req.seed);
        tree.resolve(Backup::identity(), 0., Some(depth as usize))
            .unwrap();
    }
    assert_eq!(seeds.len(), 6);
    assert!(seeds[..3].iter().all(|s| *s == seeds[0]));
    assert_eq!(
        seeds
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        4
    );
}

#[test]
fn invalid_rounds_fail_before_search_and_large_limits_allocate_only_visited_slots() {
    let bad = |actions, initial_rounds| {
        Tree::<(), ()>::new(
            (),
            TreeConfig {
                actions,
                schedule: RootSchedule {
                    initial_rounds,
                    ..Default::default()
                },
                ..config(1)
            },
            0,
        )
        .err()
    };
    assert_eq!(bad(Widening::ONE, 0), Some(Error::InvalidConfig));
    assert_eq!(bad(Widening::Sqrt, 2), Some(Error::InvalidConfig));
    assert_eq!(bad(Widening::Always, 2), Some(Error::InvalidConfig));
    let mut tree = Tree::new(
        (),
        TreeConfig {
            actions: Widening::Fixed(NonZeroU32::MAX),
            schedule: RootSchedule {
                initial_rounds: u32::MAX,
                scenarios: Scenarios::Shared,
            },
            ..config(2)
        },
        43,
    )
    .unwrap();
    drive(&mut tree, &mut Vec::new());
    assert_eq!(tree.policy().count(), 2);
}
