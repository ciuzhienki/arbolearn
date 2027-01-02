use super::*;
use crate::sampled::{RootSchedule, Tree, TreeConfig, Widening};
use crate::utility::Backup;
use std::num::NonZeroU32;

#[test]
fn fixed_coverage_matches_initial_episode_cost_without_allocating_slots() {
    for width in [0, 1, 2, 5, u32::MAX as usize, usize::MAX] {
        for episodes in [0, 1, 9, 10, 11, u32::MAX] {
            for initial_rounds in [0, 1, 2, u32::MAX] {
                for finalists in [0, 1, 2, 5, u32::MAX] {
                    let budget = HalvingBudget {
                        episodes,
                        initial_rounds,
                        finalists,
                    };
                    // A width beyond `u32::MAX` cannot fit even one pass, including on 64-bit hosts.
                    let cost = width as u128 * u128::from(initial_rounds);
                    let valid = initial_rounds > 0
                        && finalists > 0
                        && finalists as usize <= width
                        && cost <= u128::from(episodes);
                    let expected = valid.then_some(width).ok_or(Error::InvalidConfig);
                    assert_eq!(
                        budget.plan(width, 42).map(|p| p.width as usize),
                        expected,
                        "{budget:?}, width {width}"
                    );
                    #[cfg(feature = "rl")]
                    assert_eq!(
                        budget.check_coverage(width),
                        expected.map(|_| (episodes / initial_rounds) as usize),
                        "{budget:?}, width {width}"
                    );
                }
            }
        }
    }
}

#[test]
fn one_pending_request_need_not_mean_one_survivor() {
    let budget = HalvingBudget {
        episodes: 5,
        initial_rounds: 1,
        finalists: 1,
    };
    assert!(matches!(
        HalvingRoot::<()>::new(vec![], 0, budget),
        Err(Error::InvalidConfig)
    ));
    let single = HalvingRoot::new(vec!["a"], 7, budget).unwrap();
    assert_eq!(single.sole_survivor_slot(), Some(0));
    assert_eq!(single.completed(), 0);
    assert!(single.finish().is_none());

    let mut root = HalvingRoot::new(vec![(); 4], 23, budget).unwrap();
    // Initially four slots compete. The fifth draw only covers one of
    // the two slots surviving the first cutoff.
    for n in (1..=4).rev().chain([1]) {
        assert_eq!(root.requests().len(), n);
        assert_eq!(root.sole_survivor_slot(), None);
        root.submit(root.next_request().unwrap(), &[0.]).unwrap();
    }
    assert_eq!(root.sole_survivor_slot(), None);
    assert_eq!(root.finish().unwrap().slots().len(), 2);
}

#[test]
fn reading_the_survivor_preserves_pending_scores_and_scenarios() {
    let budget = HalvingBudget {
        episodes: 8,
        initial_rounds: 1,
        finalists: 1,
    };
    let mut root = HalvingRoot::new(vec![1, 1], u64::MAX, budget).unwrap();
    let mut full = HalvingRoot::new(vec![1, 1], u64::MAX, budget).unwrap();
    for tree in [&mut root, &mut full] {
        while tree.completed() < 4 {
            let r = tree.next_request().unwrap();
            tree.submit(r, &[r.slot as f64; 2]).unwrap();
        }
    }
    let last = root.next_request().unwrap();
    assert_eq!(root.sole_survivor_slot(), Some(1));
    assert_eq!(root.completed(), 4);
    assert_eq!(
        root.submit(last, &[f64::NAN; 4]),
        Err(Error::InvalidUtility)
    );
    assert_eq!(root.sole_survivor_slot(), Some(1));
    assert_eq!(root.next_request(), Some(last));
    let other = full.next_request().unwrap();
    assert_eq!(last.seed, other.seed);
    assert!(last.scenario_seeds().eq(other.scenario_seeds()));
    root.submit(last, &[-10.; 4]).unwrap();
    full.submit(other, &[-10.; 4]).unwrap();
    assert_eq!(root.sole_survivor_slot(), Some(1));
    let result = root.finish().unwrap();
    assert_eq!(result, full.finish().unwrap());
    assert_eq!(result.slots(), [1]);
    assert_eq!(result.root().best_mean_slot(), Some(0));
}

/// A terminal tree visiting actions in serial order is the allocation
/// oracle. Use exact integer constants so summation order cannot break
/// a cutoff tie.
#[test]
fn reversed_batches_and_serial_visits_make_the_same_eliminations() {
    for n in 1..=9 {
        for finalists in 1..=n {
            for episodes in 2 * n..=6 * n + 1 {
                let budget = HalvingBudget {
                    episodes,
                    initial_rounds: 2,
                    finalists,
                };
                let actions: Vec<_> = (0..n).collect();
                let mut batch = HalvingRoot::new(actions, 421, budget).unwrap();
                let config = TreeConfig {
                    simulations: episodes,
                    max_depth: 1,
                    actions: Widening::Fixed(NonZeroU32::new(n).unwrap()),
                    outcomes: Widening::Always,
                    schedule: RootSchedule {
                        initial_rounds: 2,
                        scenarios: Scenarios::Shared,
                    },
                    ..Default::default()
                };
                let mut tree = Tree::new_halving((), config, 421, finalists).unwrap();
                let score = |a: u32| f64::from(a % 3);
                while let Some(r) = tree
                    .try_request::<Error>(|_, slot, _| Ok(slot as u32))
                    .unwrap()
                {
                    let reward = score(r.action);
                    tree.resolve(
                        Backup {
                            reward,
                            discount: 0.,
                        },
                        0.,
                        None,
                    )
                    .unwrap();
                }
                let mut phase = 421;
                let expected = tree.finalists().unwrap();
                let single = match expected.slots() {
                    [slot] => Some(*slot),
                    _ => None,
                };
                while batch.next_request().is_some() {
                    let pending: Vec<_> = batch.requests().collect();
                    for r in pending.into_iter().rev() {
                        if let Some(slot) = batch.sole_survivor_slot() {
                            assert_eq!(single, Some(slot));
                        }
                        assert_eq!(r.seed, phase);
                        let y = score(batch.actions()[r.slot]);
                        batch.submit(r, &vec![y; r.episodes]).unwrap();
                    }
                    phase += 1;
                }
                assert_eq!(batch.completed(), episodes);
                assert_eq!(batch.sole_survivor_slot(), single);
                let result = batch.finish().unwrap();
                assert_eq!(result.slots(), expected.slots());
                assert_eq!(result.root(), expected.root());
                assert_eq!(result.paired_estimates(), expected.paired_estimates());
                let scores = expected.paired_estimates().unwrap();
                let retained = scores.best_mean_slot().unwrap();
                assert_eq!(result.best_paired_slot(), Ok(expected.slots()[retained]));
            }
        }
    }
}

#[test]
fn malformed_replies_leave_slots_pending_and_cannot_bias_means() {
    let b = HalvingBudget {
        episodes: 27,
        initial_rounds: 2,
        finalists: 2,
    };
    let mut tree = HalvingRoot::new(vec!["a", "b", "c", "d"], u64::MAX, b).unwrap();
    let requests: Vec<_> = tree.requests().collect();
    let first = requests[0];
    let mut bad = vec![10.; first.episodes];
    *bad.last_mut().unwrap() = f64::NAN;
    assert_eq!(tree.submit(first, &bad), Err(Error::InvalidUtility));
    assert_eq!(tree.submit(first, &bad[..1]), Err(Error::InvalidConfig));
    for stale in [
        HalvingRequest {
            slot: usize::MAX,
            ..first
        },
        HalvingRequest { seed: 0, ..first },
        HalvingRequest {
            episodes: 0,
            ..first
        },
    ] {
        assert_eq!(tree.submit(stale, &[]), Err(Error::NoRequest));
    }
    assert_eq!(tree.completed(), 0);
    assert_eq!(tree.requests().collect::<Vec<_>>(), requests);
    for r in requests {
        let scores = vec![1.; r.episodes];
        tree.submit(r, &scores).unwrap();
        assert_eq!(tree.submit(r, &scores), Err(Error::NoRequest));
    }
    assert_eq!(tree.next_request().unwrap().seed, 0);
    while let Some(r) = tree.next_request() {
        tree.submit(r, &vec![1.; r.episodes]).unwrap();
    }
    assert_eq!(tree.submit(first, &[]), Err(Error::NoRequest));
    let result = tree.finish().unwrap();
    assert!(result.root().policy.iter().all(|s| s.mean == 1.));
}

#[test]
fn matching_scenarios_cannot_redirect_a_reply_to_another_slot_or_root() {
    let new_root = || {
        let budget = HalvingBudget {
            episodes: 4,
            initial_rounds: 2,
            finalists: 2,
        };
        HalvingRoot::new(vec!['a', 'b'], 42, budget).unwrap()
    };
    let mut root = new_root();
    let pending: Vec<_> = root.requests().collect();
    let first = pending[0];
    let mut redirected = first;
    redirected.slot = pending[1].slot;
    assert!(redirected.scenario_seeds().eq(pending[1].scenario_seeds()));
    assert_eq!(root.submit(redirected, &[10.; 2]), Err(Error::NoRequest));

    // Identical seeds and schedule, with the second root issued on a
    // different thread and then moved back to the submitting thread.
    #[cfg(not(target_family = "wasm"))]
    let mut other = std::thread::spawn(new_root).join().unwrap();
    #[cfg(target_family = "wasm")]
    let mut other = new_root();
    let foreign = other.next_request().unwrap();
    assert!(first.scenario_seeds().eq(foreign.scenario_seeds()));
    assert_ne!(first, foreign);
    assert_eq!(root.submit(foreign, &[10.; 2]), Err(Error::NoRequest));
    assert_eq!(other.submit(first, &[10.; 2]), Err(Error::NoRequest));
    assert_eq!(root.completed(), 0);
    assert_eq!(root.requests().collect::<Vec<_>>(), pending);
    assert_eq!(other.next_request(), Some(foreign));

    for tree in [&mut root, &mut other] {
        while let Some(r) = tree.next_request() {
            tree.submit(r, &[r.slot as f64; 2]).unwrap();
        }
    }
    assert_eq!(root.finish().unwrap(), other.finish().unwrap());
}

#[test]
fn early_finish_exposes_no_partial_ranking() {
    let b = HalvingBudget {
        episodes: 6,
        initial_rounds: 1,
        finalists: 2,
    };
    assert!(HalvingRoot::new(vec![1], 0, b).is_err());
    let mut tree = HalvingRoot::new(vec![1, 2, 3], 0, b).unwrap();
    let r = tree.next_request().unwrap();
    tree.submit(r, &vec![0.; r.episodes]).unwrap();
    assert!(tree.finish().is_none());
}

#[test]
fn retry_and_completion_order_preserve_cancellation_and_partial_corrections() {
    let budget = HalvingBudget {
        episodes: 78,
        initial_rounds: 3,
        finalists: 4,
    };
    let run = |reverse| {
        let mut root = HalvingRoot::new((0..8).collect(), 8, budget).unwrap();
        let mut partial = false;
        while root.next_request().is_some() {
            let mut requests: Vec<_> = root.requests().collect();
            partial |= requests.iter().any(|r| r.episodes != requests[0].episodes);
            if reverse {
                requests.reverse();
            }
            for r in requests {
                let mut scores: Vec<_> = (0..r.episodes)
                    .map(|i| match i % 4 {
                        0 => 1e30,
                        2 => -1e30,
                        _ => (r.slot % 4) as f64,
                    })
                    .collect();
                if reverse {
                    let last = scores.pop().unwrap();
                    scores.push(f64::NEG_INFINITY);
                    let before = root.completed();
                    assert_eq!(root.submit(r, &scores), Err(Error::InvalidUtility));
                    assert_eq!(root.completed(), before);
                    *scores.last_mut().unwrap() = last;
                }
                root.submit(r, &scores).unwrap();
            }
        }
        assert!(partial);
        root.finish().unwrap()
    };
    let forward = run(false);
    let reverse = run(true);
    assert_eq!(forward, reverse);
    assert_eq!(
        forward.paired_estimates().unwrap(),
        reverse.paired_estimates().unwrap()
    );
}

#[test]
fn common_phase_starts_never_replay_the_proposal_streams() {
    let budget = HalvingBudget {
        episodes: 6,
        initial_rounds: 3,
        finalists: 2,
    };
    for seed in [0, 31, u64::MAX] {
        let draw = |_, rng: &mut Rng| Ok::<_, Error>(rng.next_u64());
        let batch = HalvingRoot::try_draw(2, seed, budget, draw).unwrap();
        let first = batch.next_request().unwrap().seed;
        let more = HalvingRoot::try_draw(2, seed, budget, |slot, rng| {
            for _ in 0..=slot {
                rng.next_u64();
            }
            draw(slot, rng)
        })
        .unwrap();
        assert_eq!(first, more.next_request().unwrap().seed);
        for request in batch.requests() {
            assert_eq!(request.seed, first);
            let mut episodes = Rng::new(request.seed);
            for _ in 0..request.episodes {
                // Starting episodes from the search seed would make both
                // proposals appear to match one of the three targets.
                let target = episodes.fork().next_u64();
                assert!(!batch.actions().contains(&target));
            }
        }
    }
}

#[test]
fn indexed_simulations_match_each_proposal_and_draw_of_a_serial_tree() {
    let width = 9;
    let seed = u64::MAX;
    let draw = |slot: usize, r: &mut Rng| {
        for _ in 0..slot {
            r.next_u64();
        }
        Ok::<_, Error>((slot, r.next_u64()))
    };
    for episodes in 18..=90 {
        let b = HalvingBudget {
            episodes,
            initial_rounds: 2,
            finalists: 2,
        };
        let mut batch = HalvingRoot::try_draw(width, seed, b, draw).unwrap();
        let config = TreeConfig {
            simulations: episodes,
            max_depth: 1,
            actions: Widening::Fixed(NonZeroU32::new(width as u32).unwrap()),
            outcomes: Widening::Always,
            schedule: RootSchedule {
                initial_rounds: 2,
                scenarios: Scenarios::Shared,
            },
            ..Default::default()
        };
        let mut tree = Tree::new_halving((), config, seed, 2).unwrap();
        let mut expected = vec![Vec::new(); width];
        while let Some(r) = tree
            .try_request::<Error>(|_, slot, rng| draw(slot, rng))
            .unwrap()
        {
            let i = r.action.0;
            assert_eq!(r.action, batch.actions()[i]);
            expected[i].push(r.seed);
            tree.resolve(
                Backup {
                    reward: (i % 4) as f64,
                    discount: 0.,
                },
                0.,
                None,
            )
            .unwrap();
        }
        let mut actual = vec![Vec::new(); width];
        let mut phase = batch.next_request().unwrap().seed;
        while batch.next_request().is_some() {
            let mut work: Vec<_> = batch.requests().collect();
            work.reverse();
            for r in work {
                assert_eq!(r.seed, phase);
                assert_eq!(actual[r.slot].len(), r.first as usize);
                actual[r.slot].extend(r.scenario_seeds());
                batch
                    .submit(r, &vec![(r.slot % 4) as f64; r.episodes])
                    .unwrap();
            }
            phase = phase.wrapping_add(1);
        }
        assert_eq!(actual, expected);
    }
}

#[test]
fn draw_validates_the_budget_and_propagates_the_first_failure() {
    let b = HalvingBudget {
        episodes: 8,
        initial_rounds: 1,
        finalists: 2,
    };
    let mut seen = vec![];
    let mut propose = |slot, _: &mut Rng| {
        seen.push(slot);
        if slot == 2 {
            Err(Error::InvalidUtility)
        } else {
            Ok(slot)
        }
    };
    assert!(matches!(
        HalvingRoot::try_draw(9, 7, b, &mut propose),
        Err(Error::InvalidConfig)
    ));
    assert!(matches!(
        HalvingRoot::try_draw(8, 7, b, propose),
        Err(Error::InvalidUtility)
    ));
    assert_eq!(seen, [0, 1, 2]);
}

#[test]
fn select_the_original_slot_without_cloning_or_comparing_models() {
    struct Model(f64);
    let budget = HalvingBudget {
        episodes: 13,
        initial_rounds: 1,
        finalists: 2,
    };
    let mut root = HalvingRoot::new(
        vec![Model(1.), Model(-2.), Model(3.), Model(3.)],
        78,
        budget,
    )
    .unwrap();
    while let Some(request) = root.next_request() {
        let score = root.actions()[request.slot].0;
        root.submit(request, &vec![score; request.episodes])
            .unwrap();
    }
    let result = root.finish().unwrap();
    assert_eq!(result.slots(), [2, 3]);
    assert_eq!(result.best_paired_slot(), Ok(2));
}
