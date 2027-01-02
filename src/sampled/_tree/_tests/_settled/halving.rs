use super::*;

#[test]
fn failed_and_pending_requests_preserve_the_tree_when_halving_stops_early() {
    let mut reference = Tree::new_halving((), fresh(16), 9, 1).unwrap();
    let mut tree = Tree::new_halving((), fresh(16), 9, 1).unwrap();
    // Halving can visit the same proposal many times. Fail only the first new one before the schedule has a result to use.
    assert!(
        tree.try_recommend::<Error>(|_, _, rng| {
            rng.next_u64();
            Err(Error::InvalidUtility)
        })
        .is_err()
    );
    // Four opening votes, four split between two slots, then one for the survivor.
    for _ in 0..9 {
        let r = reference.request(|_, rng| rng.next_u64()).unwrap().unwrap();
        let expected = (r.action, r.seed);
        let req = tree
            .try_recommend::<Error>(|_, _, rng| Ok(rng.next_u64()))
            .unwrap()
            .continue_value()
            .unwrap();
        assert_eq!((req.action, req.seed), expected);
        assert!(tree.resolve(terminal(f64::NAN), 0., None).is_err());
        assert_eq!(tree.settled_slot(), None);
        let retry = tree
            .try_recommend::<Error>(|_, _, _| panic!("pending"))
            .unwrap()
            .continue_value()
            .unwrap();
        assert_eq!((retry.action, retry.seed), expected);
        for t in [&mut tree, &mut reference] {
            t.resolve(terminal((expected.0 % 5) as f64), 0., None)
                .unwrap();
        }
    }
    let (winner, action) = tree
        .try_recommend::<Error>(|_, _, _| panic!("finished"))
        .unwrap()
        .break_value()
        .unwrap();
    assert_eq!(tree.completed(), 9);
    assert_eq!(tree.settled_slot(), Some(winner));
    assert_eq!(tree.finalists().unwrap().slots(), [winner]);
    assert_eq!(tree.policy().nth(winner).unwrap().action, action);
    while let Some(r) = reference.request(|_, rng| rng.next_u64()).unwrap() {
        let req = tree.request(|_, _| panic!("fixed menu")).unwrap().unwrap();
        assert_eq!((req.action, req.seed), (r.action, r.seed));
        for t in [&mut tree, &mut reference] {
            t.resolve(terminal(-100.), 0., None).unwrap();
        }
    }
    assert_eq!(tree.completed(), 16);
    assert_eq!(tree.finalists(), reference.finalists());
    assert_eq!(tree.outcome().unwrap().best_slot(), Some(winner));
}

#[test]
fn a_cut_without_a_successful_backup_cannot_settle_the_visit_winner() -> Result<(), Error> {
    let config = TreeConfig {
        actions: Widening::Fixed(NonZeroU32::new(2).unwrap()),
        outcomes: Widening::ONE,
        ..fresh(4)
    };
    let mut tree = Tree::new_halving(0, config, 17, 1)?;
    let propose = |_: &usize, slot, _: &mut Rng| Ok::<_, Error>(slot);
    for i in 0..2 {
        assert_eq!(tree.try_request(propose)?.unwrap().action, i);
        tree.resolve(Backup::identity(), 0., Some(i))?;
    }
    // Start the new phase outside `try_recommend`. The child still needs a proposal.
    let before = tree.rng.clone();
    assert!(
        tree.try_request(|_, _, rng| {
            rng.next_u64();
            Err(Error::InvalidUtility)
        })
        .is_err()
    );
    assert_eq!(tree.rng, before);
    let finalist = tree.finalists().unwrap();
    let &[winner] = finalist.slots() else {
        panic!("expected a single survivor")
    };
    assert_eq!((tree.completed(), tree.settled_slot()), (2, None));
    let req = tree.try_recommend(propose)?.continue_value().unwrap();
    assert_eq!((*req.state, req.depth), (winner, 2));
    tree.extend_to(17);
    tree.resolve(terminal(-100.), 0., None)?;
    assert_eq!(tree.settled_slot(), Some(winner));
    assert_eq!(
        tree.try_recommend(propose)?.break_value(),
        Some((winner, winner))
    );
    assert_eq!(tree.completed(), 3);
    assert_eq!(tree.outcome().unwrap().best_mean_slot(), Some(1 - winner));
    Ok(())
}

#[test]
fn halving_stops_inside_cached_visits_and_keeps_the_cut_on_extension() -> Result<(), Error> {
    let config = TreeConfig {
        outcomes: Widening::ONE,
        ..fresh(16)
    };
    let mut tree = Tree::new_halving((), config, 7, 1)?;
    for i in 0..4 {
        assert_eq!(visit(&mut tree, i as f64), i);
    }
    for budget in [16, 23] {
        tree.extend_to(budget);
        let choice = tree.try_recommend::<Error>(|_, _, _| panic!("cached"))?;
        assert_eq!(choice.break_value(), Some((3, 3)));
        assert_eq!((tree.completed(), tree.samples()), (9, 4));
    }
    assert!(tree.request(|_, _| panic!("cached"))?.is_none());
    assert_eq!((tree.completed(), tree.samples()), (23, 4));
    assert_eq!(tree.outcome().unwrap().best_slot(), Some(3));
    Ok(())
}

#[test]
fn small_halving_budgets_match_full_search_with_ties_and_duplicates() -> Result<(), Error> {
    for width in 1..=6 {
        for simulations in width..=16 {
            for initial_rounds in 1..=simulations / width {
                let config = TreeConfig {
                    actions: Widening::Fixed(NonZeroU32::new(width).unwrap()),
                    schedule: RootSchedule {
                        initial_rounds,
                        scenarios: Scenarios::Shared,
                    },
                    ..fresh(simulations)
                };
                for minimum in 1..=width {
                    check_halving(config, minimum)?;
                }
            }
        }
    }
    Ok(())
}

fn check_halving(config: TreeConfig, minimum: u32) -> Result<(), Error> {
    let seed = u64::from(config.simulations);
    let mut tree = Tree::new_halving((), config, seed, minimum)?;
    let mut full = Tree::new_halving((), config, seed, minimum)?;
    let propose = |_: &(), slot: usize, _: &mut Rng| Ok::<_, Error>(slot % 2);
    let mut choice = None;
    loop {
        if choice.is_none()
            && let Break((slot, action)) = tree.try_recommend(propose)?
        {
            assert_eq!(action, slot % 2);
            choice = Some((slot, tree.completed(), tree.settled_slot()));
        }
        let next = |t: &mut Tree<(), usize>| {
            t.try_request(propose)
                .map(|r| r.map(|r| (r.action, r.seed)))
        };
        let row = next(&mut full)?;
        assert_eq!(next(&mut tree)?, row);
        let Some((_, world)) = row else { break };
        // Every complete pass ties, even across distinct proposals.
        for t in [&mut tree, &mut full] {
            t.resolve(terminal((world % 3) as f64), 0., None)?;
        }
    }
    let result = full.finalists().unwrap();
    assert_eq!(tree.finalists().as_ref(), Some(&result));
    let best = result.root().best_slot().unwrap();
    let mut expected = config.simulations;
    let settled = if let &[slot] = result.slots() {
        // At the final cut the winner tied the last eliminated rival in visits.
        // The excess beyond a one-vote lead is exactly the suffix we can skip.
        let policy = &result.root().policy;
        let rival = policy
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != slot)
            .map(|(_, m)| m.visits)
            .max()
            .unwrap_or(0);
        expected -= policy[slot].visits - rival - 1;
        Some(slot)
    } else {
        None
    };
    assert_eq!(choice, Some((best, expected, settled)));
    Ok(())
}
