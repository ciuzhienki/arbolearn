use super::*;

mod _settled;

fn terminal(reward: f64) -> Backup<f64> {
    Backup {
        reward,
        discount: 0.,
    }
}

fn repeated_rounds(width: u32, simulations: u32) -> TreeConfig {
    TreeConfig {
        simulations,
        max_depth: 1,
        actions: Widening::Fixed(NonZeroU32::new(width).unwrap()),
        outcomes: Widening::Always,
        schedule: RootSchedule {
            initial_rounds: 8,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn widening_draws_match_every_uct_prefix() -> Result<(), Error> {
    let fixed = Widening::Fixed(NonZeroU32::new(7).unwrap());
    for actions in [Widening::ONE, fixed, Widening::Sqrt, Widening::Always] {
        let config = TreeConfig {
            actions,
            outcomes: Widening::Always,
            simulations: 65,
            ..Default::default()
        };
        let mut tree = Tree::new((), config, 11)?;
        assert_eq!(actions.draws(0), 0);
        while tree.request(|_, _| ())?.is_some() {
            tree.resolve(terminal(0.), 0., None)?;
            assert_eq!(
                tree.policy().count(),
                actions.draws(tree.completed()) as usize
            );
        }
    }
    assert_eq!(Widening::Sqrt.draws(u32::MAX), 65536);
    assert_eq!(Widening::Always.draws(u32::MAX), u32::MAX);
    assert_eq!(fixed.draws(u32::MAX), 7);
    Ok(())
}

#[test]
fn every_prefix_matches_exact_returns_across_the_handoff_to_uct() -> Result<(), Error> {
    let m = f64::MAX;
    let tape = [
        [m, m, 1., -m, -m, -1., 0., 0.],
        [0.; 8],
        [-1., 0., 0., 0., 0., 0., 0., 5.],
    ];
    let mut tree = Tree::new((), repeated_rounds(3, 1), 41)?;
    let mut history = tape.map(|_| Vec::new());
    for t in 0..48 {
        tree.extend_to(t + 1);
        let slot = tree.try_request::<Error>(|_, i, _| Ok(i))?.unwrap().action;
        if t == 24 {
            // Equal visit counts. Only the last draw puts slot two ahead.
            assert_eq!(slot, 2);
        }
        let y = tape[slot].get(history[slot].len()).copied().unwrap_or(0.1);
        tree.resolve(terminal(y), 0., None)?;
        history[slot].push(y);
        assert_eq!(tree.policy().count(), (t as usize + 1).min(3));
        for edge in tree.policy() {
            let xs = &history[edge.action];
            let exact = crate::root::Branch::from_returns((), xs).unwrap().value;
            assert_eq!(edge.visits as usize, xs.len());
            assert_eq!(
                edge.mean.to_bits(),
                exact.to_bits(),
                "visit {t}, slot {}",
                edge.action
            );
        }
    }
    Ok(())
}

#[test]
fn halving_preserves_ties_and_one_ulp_leads_across_batches() -> Result<(), Error> {
    use crate::sampled::{HalvingBudget, HalvingRoot, Scenarios};
    // Two cuts after 8 and 24 draws per survivor. Extend the final
    // 56-draw comparison by one unpaired draw without moving either cut.
    let budget = HalvingBudget {
        episodes: 193,
        initial_rounds: 8,
        finalists: 2,
    };
    let m = f64::MAX;
    for tape in [
        [1., 1., 1., 1., 0., 0., 0., 0.],
        [m, m, 1., -m, -m, -1., 2., 2.],
    ] {
        for ranked in [false, true] {
            let draw = |slot: usize, n: usize| {
                let i = if slot.is_multiple_of(2) {
                    n % 8
                } else {
                    7 - n % 8
                };
                if ranked && slot == 7 && i == 2 {
                    1. + 4. * f64::EPSILON // one ulp at the eight-draw mean of 0.5
                } else {
                    tape[i]
                }
            };
            let mut batch = HalvingRoot::new((0..8).collect::<Vec<usize>>(), 41, budget)?;
            while let Some(r) = batch.next_request() {
                let ys: Vec<_> = (0..r.episodes)
                    .map(|i| draw(r.slot, r.first as usize + i))
                    .collect();
                batch.submit(r, &ys)?;
            }
            let expected = batch.finish().unwrap();
            assert_eq!(expected.ranked_before_final(), Some(ranked));
            assert!(!ranked || expected.slots().contains(&7));
            let paired = expected.paired_estimates()?;
            for edge in &paired.policy {
                let ulp = u64::from(ranked && edge.action == 7);
                assert_eq!(edge.mean.to_bits(), 0.5f64.to_bits() + ulp);
            }
            for scenarios in [Scenarios::Sequential, Scenarios::Shared] {
                let mut cfg = repeated_rounds(8, 192);
                cfg.schedule.scenarios = scenarios;
                let mut tree = Tree::new_halving((), cfg, 41, budget.finalists)?;
                let mut counts = [0; 8];
                for limit in [192, budget.episodes] {
                    tree.extend_to(limit);
                    while let Some(r) = tree.try_request::<Error>(|_, i, _| Ok(i))? {
                        let slot = r.action;
                        let y = draw(slot, counts[slot]);
                        counts[slot] += 1;
                        tree.resolve(terminal(y), 0., None)?;
                    }
                }
                let actual = tree.finalists().unwrap();
                assert_eq!(actual.slots(), expected.slots());
                assert_eq!(actual.root(), expected.root());
                if scenarios == Scenarios::Shared {
                    assert_eq!(actual.paired_estimates()?, paired);
                    assert_eq!(actual.ranked_before_final(), Some(ranked));
                }
            }
        }
    }
    Ok(())
}

// Game receives a `usize` seed. The two engines see all 64 bits on this target.
#[cfg(target_pointer_width = "64")]
#[test]
fn deterministic_requests_match_the_information_set_engine_at_every_budget() {
    use crate::sampled::{self, Config, Game, Turn};
    struct World(Vec<u64>, Backup<f64>);
    impl Game for World {
        type Key = Vec<u64>;
        type Action = f64;
        type Utility = f64;
        fn turn(&self) -> Turn<f64> {
            Turn::Decision(0)
        }
        fn information(&self, _: u8) -> Self::Key {
            self.0.clone()
        }
        fn generated(&self, _: u8) -> bool {
            true
        }
        fn action(&self, _: u8, seed: usize) -> Self::Action {
            Rng::new(seed as u64).open01()
        }
        fn play(&mut self, actions: &[f64]) {
            self.0.push(actions[0].to_bits());
            self.1 = Backup {
                reward: actions[0],
                discount: 0.5,
            };
        }
        fn last_transition(&self) -> Option<Backup<f64>> {
            Some(self.1)
        }
    }

    for seed in 0..5 {
        let mut tree = Tree::new(
            (),
            TreeConfig {
                simulations: 1,
                max_depth: 5,
                outcomes: Widening::ONE,
                ..Default::default()
            },
            seed,
        )
        .unwrap();
        assert_eq!(tree.outcome(), None);
        for simulations in [1, 3, 24, 128, 513] {
            tree.extend_to(simulations);
            let count = tree.samples();
            while let Some(req) = tree.request(|_, rng| rng.open01()).unwrap() {
                let edge = Backup {
                    reward: req.action,
                    discount: 0.5,
                };
                tree.resolve(edge, 0.75, Some(())).unwrap();
            }
            let cfg = Config {
                simulations,
                max_depth: 5,
                seed,
                ..Config::default()
            };
            let oracle =
                sampled::search(0, cfg, |_| World(vec![], Backup::identity()), |_, _| 0.75)
                    .unwrap();
            assert_eq!(tree.outcome().unwrap(), oracle);
            assert_eq!(tree.completed(), simulations);
            assert_eq!(tree.samples() as usize, oracle.edges);
            assert!(tree.samples() >= count);
        }
    }
}

#[test]
fn progressive_outcome_reuse_unlocks_delayed_rewards_in_continuous_noise() {
    let budget = 1024;
    for (outcomes, draws) in [
        (Widening::ONE, 1),
        (Widening::Sqrt, 32),
        (Widening::Always, budget),
    ] {
        let mut tree = Tree::new(
            None,
            TreeConfig {
                actions: Widening::ONE,
                outcomes,
                simulations: budget,
                max_depth: 2,
                ..Default::default()
            },
            192,
        )
        .unwrap();
        let mut fresh = Vec::new();
        while let Some(req) = tree.request(|state, _| *state).unwrap() {
            match req.action {
                None => {
                    assert_eq!(req.depth, 1);
                    let seed = req.seed;
                    fresh.push(seed);
                    tree.resolve(
                        Backup {
                            reward: 1.,
                            discount: 0.5,
                        },
                        0.,
                        Some(Some(seed)),
                    )
                    .unwrap();
                }
                Some(seed) => {
                    assert_eq!(req.depth, 2);
                    assert!(fresh.contains(&seed));
                    tree.resolve(Backup::identity(), 4., Some(None)).unwrap();
                }
            }
        }
        assert_eq!(fresh.len(), draws as usize);
        let root = tree.policy().next().unwrap();
        assert_eq!(root.visits, budget);
        assert!((root.mean - (3. - 2. * f64::from(draws) / f64::from(budget))).abs() < 1e-12);
    }
}

#[test]
fn nature_samples_slots_including_repeated_outcomes_without_favoring_higher_q() {
    let mut tree = Tree::new(
        (),
        TreeConfig {
            simulations: 100_000,
            actions: Widening::ONE,
            outcomes: Widening::Fixed(NonZeroU32::new(10).unwrap()),
            ..Default::default()
        },
        4841,
    )
    .unwrap();
    let mut draws = 0;
    while tree.request(|_, _| ()).unwrap().is_some() {
        let rare = draws == 5;
        draws += 1;
        tree.resolve(terminal(if rare { 10. } else { 0. }), f64::NAN, Some(()))
            .unwrap();
    }
    assert_eq!(draws, 10);
    assert_eq!(tree.samples(), 10);
    assert!((tree.policy().next().unwrap().mean - 1.).abs() < 0.04);
    assert_eq!(tree.outcome().unwrap().information_sets, 1);
}

#[test]
fn retrying_failed_proposals_and_replies_preserves_the_next_draw() {
    let config = TreeConfig {
        simulations: 64,
        outcomes: Widening::ONE,
        ..Default::default()
    };
    let mut a = Tree::new(1_u32, config, 773).unwrap();
    let mut b = Tree::new(1_u32, config, 773).unwrap();
    assert_eq!(a.resolve(terminal(1.), 0., None), Err(Error::NoRequest));
    let propose = |s: &u32, rng: &mut Rng| rng.next_u64() ^ u64::from(*s);
    let fields = |req: Request<'_, u32, u64>| (*req.state, req.action, req.seed, req.depth);
    while let Some(reference) = b.request(propose).unwrap() {
        let expected = fields(reference);
        let old = a.outcome();
        let error = a
            .try_request(|_, _, rng| {
                rng.next_u64();
                Err(Error::NoActions)
            })
            .unwrap_err();
        assert_eq!(error, Error::NoActions);
        assert_eq!(fields(a.request(propose).unwrap().unwrap()), expected);
        for (edge, v, e) in [
            (terminal(f64::INFINITY), 0., Error::InvalidUtility),
            (Backup::identity(), f64::NAN, Error::InvalidUtility),
            (
                Backup {
                    reward: 0.,
                    discount: 2.,
                },
                0.,
                Error::InvalidDiscount,
            ),
            (
                Backup {
                    reward: f64::MAX,
                    discount: 1.,
                },
                f64::MAX,
                Error::InvalidUtility,
            ),
        ] {
            assert_eq!(a.resolve(edge, v, Some(0)), Err(e));
            assert_eq!(a.outcome(), old);
            assert_eq!(
                fields(a.request(|_, _| panic!("pending")).unwrap().unwrap()),
                expected
            );
        }
        let edge = Backup {
            reward: (expected.1 % 13) as f64,
            discount: 0.5,
        };
        for t in [&mut a, &mut b] {
            t.resolve(edge, 2., Some(expected.0 + 1)).unwrap();
        }
    }
    assert_eq!(a.outcome(), b.outcome());
}

#[test]
fn invalid_limits_fail_before_sampling_and_fixed_slots_have_no_gaps() {
    for config in [
        TreeConfig {
            simulations: 0,
            ..Default::default()
        },
        TreeConfig {
            max_depth: 0,
            ..Default::default()
        },
        TreeConfig {
            exploration: f64::NAN,
            ..Default::default()
        },
        TreeConfig {
            exploration: -0.1,
            ..Default::default()
        },
    ] {
        assert_eq!(config.check(), Err(Error::InvalidConfig));
    }
    for (actions, slots) in [
        (Widening::ONE, 1),
        (Widening::Sqrt, 12),
        (Widening::Always, 128),
    ] {
        let mut t = Tree::new(
            (),
            TreeConfig {
                actions,
                outcomes: Widening::ONE,
                ..Default::default()
            },
            0,
        )
        .unwrap();
        while t.request(|_, _| 1.).unwrap().is_some() {
            t.resolve(Backup::identity(), 1., None).unwrap();
        }
        assert_eq!(t.policy().count(), slots);
        assert_eq!(t.samples(), slots as u32);
        assert_eq!(t.policy().map(|m| m.visits).sum::<u32>(), 128);
        t.extend_to(1);
        assert!(t.request(|_, _| panic!("spent")).unwrap().is_none());
    }
}

#[test]
fn a_new_action_every_visit_never_retains_the_unreachable_subtree() {
    let config = TreeConfig {
        actions: Widening::Always,
        simulations: 128,
        ..Default::default()
    };
    let mut tree = Tree::new(0, config, 123).unwrap();
    while let Some(req) = tree.request(|_, rng| rng.open01()).unwrap() {
        assert_eq!(req.depth, 1);
        tree.resolve(Backup::identity(), 1., Some(1)).unwrap();
    }
    let result = tree.outcome().unwrap();
    assert_eq!(result.information_sets, 1);
    assert_eq!(result.edges, 128);
    assert_eq!(tree.samples(), 128);
}

#[test]
fn cached_leaf_and_first_response_back_up_the_same_small_reward() {
    let m = 2f64.powi(54);
    let mut tree = Tree::new(
        (),
        TreeConfig {
            simulations: 4,
            actions: Widening::ONE,
            outcomes: Widening::ONE,
            ..TreeConfig::default()
        },
        113,
    )
    .unwrap();
    // The first visit uses the rounded prediction m. All three later visits know the final unit reward.
    assert_eq!(tree.request(|_, _| ()).unwrap().unwrap().depth, 1);
    tree.resolve(
        Backup {
            reward: -m,
            discount: 1.,
        },
        m,
        Some(()),
    )
    .unwrap();
    assert_eq!(tree.policy().next().unwrap().mean, 0.);
    assert_eq!(tree.request(|_, _| ()).unwrap().unwrap().depth, 2);
    tree.resolve(
        Backup {
            reward: m,
            discount: 1.,
        },
        1.,
        None,
    )
    .unwrap();
    assert_eq!(tree.policy().next().unwrap().mean, 0.5);
    assert!(tree.request(|_, _| ()).unwrap().is_none());
    assert_eq!(tree.completed(), 4);
    assert_eq!(tree.samples(), 2);
    assert_eq!(tree.policy().next().unwrap().mean, 0.75);
}
