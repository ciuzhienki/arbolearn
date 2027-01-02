//! Pause, extend, and retry sampled searches, including their random streams.

use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};

fn guess(rng: &mut Rng) -> Guess {
    Guess {
        bit: index(rng, 2),
        reveal: true,
        turn: Turn::Decision(0),
    }
}

fn signal(rng: &mut Rng) -> Signal {
    Signal {
        turn: Turn::Decision(0),
        bit: index(rng, 2),
        payoff: 0.0,
        repeat: false,
    }
}

fn chunks<G: Game<Action = usize>>(observer: Player, sample: fn(&mut Rng) -> G) {
    for width in [Width::All, Width::Progressive, Width::Ranked] {
        for seed in 0..4 {
            let config = Config {
                simulations: 17,
                seed,
                width,
                ..Config::default()
            };
            let mut s = Session::new(observer, config).unwrap();
            assert_eq!(s.outcome(), None);
            assert_eq!(s.policy().count(), 0);
            assert_eq!((s.completed(), s.remaining()), (0, 17));
            assert_eq!(s.rollouts(0, |_| panic!("zero limit")), Ok(0));
            for (total, limit, completed) in [
                (0, 1, 1),
                (1, 4, 5),
                (17, 34, 17),
                (53, 11, 28),
                (53, 100, 53),
                (257, u32::MAX, 257),
            ] {
                let before = s.completed();
                s.extend_to(total);
                assert_eq!(s.rollouts(limit, sample), Ok(completed - before));
                assert_eq!(s.completed(), completed);
                let reference = rollouts(
                    observer,
                    Config {
                        simulations: completed,
                        ..config
                    },
                    sample,
                )
                .unwrap();
                assert_eq!(s.policy().collect::<Vec<_>>(), reference.policy);
                assert_eq!(s.outcome(), Some(reference));
            }
            assert_eq!(s.remaining(), 0);
            assert_eq!(s.rollouts(u32::MAX, |_| panic!("budget exhausted")), Ok(0));
            s.extend_to(u32::MAX);
            assert_eq!(s.remaining(), u32::MAX - 257);
        }
    }
}

#[test]
fn each_prefix_matches_a_fresh_search_at_the_same_budget() {
    chunks(0, guess);
    chunks(0, signal);
    for p in 0..3 {
        chunks(p, |_| Matrix {
            matching: true,
            width: 37,
            result: None,
        });
    }
}

#[test]
fn retrying_a_failed_world_keeps_only_the_successful_prefix() {
    let config = Config {
        simulations: 256,
        seed: 71,
        ..Config::default()
    };
    for fail_at in [0, 1, 7, 63] {
        let mut s = Session::new(0, config).unwrap();
        let mut called = 0;
        let result = s.rollouts(256, |rng| {
            let mut world = signal(rng);
            world.repeat = called == fail_at;
            called += 1;
            world
        });
        assert_eq!(result, Err(Error::RepeatedInformation));
        assert_eq!(called, fail_at + 1);
        assert_eq!(s.completed(), fail_at);
        let expected = (fail_at != 0).then(|| {
            rollouts(
                0,
                Config {
                    simulations: fail_at,
                    ..config
                },
                signal,
            )
            .unwrap()
        });
        assert_eq!(s.outcome(), expected);
        assert_eq!(s.rollouts(256, signal), Ok(256 - fail_at));
        assert_eq!(s.outcome(), Some(rollouts(0, config, signal).unwrap()));
    }
}

#[test]
fn a_rejected_leaf_restores_shuffle_world_and_evaluator_draws() {
    for width in [Width::All, Width::Progressive, Width::Ranked] {
        let config = Config {
            width,
            simulations: 89,
            max_depth: 1,
            ..Config::default()
        };
        let calls = Cell::new(0);
        let world = |_: &mut Rng| Wide {
            calls: &calls,
            n: 127,
            key: 5,
            turn: Turn::Decision(0),
        };
        let leaf = |_: &Wide<'_>, r: &mut Rng| ZeroSum(r.open01());
        let mut session = Session::new(0, config).unwrap();
        session.search(16, world, leaf).unwrap();
        let before = session.outcome();
        let mut draws = Vec::new();
        for panic_at_leaf in [false, true] {
            let failed = catch_unwind(AssertUnwindSafe(|| {
                session.search(
                    20,
                    |r| {
                        draws.push(r.next_u64());
                        world(r)
                    },
                    |_, r| {
                        let _draw = r.next_u64();
                        assert!(!panic_at_leaf, "interrupted evaluator");
                        ZeroSum(f64::NAN)
                    },
                )
            }));
            match failed {
                Ok(value) => assert_eq!(value, Err(Error::InvalidUtility)),
                Err(_) => assert!(panic_at_leaf),
            }
            assert_eq!(session.outcome(), before);
            assert_eq!(session.completed(), 16);
        }
        assert_eq!(draws[0], draws[1]);
        session
            .search(
                1,
                |r| {
                    assert_eq!(r.next_u64(), draws[0]);
                    world(r)
                },
                leaf,
            )
            .unwrap();
        session.search(u32::MAX, world, leaf).unwrap();
        assert_eq!(
            session.outcome(),
            Some(search(0, config, world, leaf).unwrap())
        );
        assert_eq!(session.search(1, |_| panic!(), |_, _| panic!()), Ok(0));
    }
}

#[test]
fn rejected_joint_payoffs_cannot_install_an_earlier_players_move() {
    struct Pair(Option<GeneralSum<2>>, bool);
    impl Game for Pair {
        type Action = usize;
        type Utility = GeneralSum<2>;
        type Key = ();
        fn turn(&self) -> Turn<Self::Utility> {
            self.0.map_or(Turn::Simultaneous, Turn::Terminal)
        }
        fn information(&self, _: Player) {}
        fn action_count(&self, _: Player) -> usize {
            9
        }
        fn action(&self, _: Player, i: usize) -> usize {
            i
        }
        fn play(&mut self, actions: &[usize]) {
            self.0 = Some(GeneralSum([
                actions[0] as f64 / 9.0,
                if self.1 { 2.0 } else { actions[1] as f64 / 9.0 },
            ]));
        }
    }
    let config = Config::default();
    let mut s = Session::new(0, config).unwrap();
    for n in [0, 1, 3, 16] {
        s.rollouts(n, |_| Pair(None, false)).unwrap();
        let before = s.outcome();
        assert_eq!(
            s.rollouts(1, |_| Pair(None, true)),
            Err(Error::InvalidUtility)
        );
        assert_eq!(s.outcome(), before);
    }
    s.rollouts(u32::MAX, |_| Pair(None, false)).unwrap();
    assert_eq!(
        s.outcome(),
        Some(rollouts(0, config, |_| Pair(None, false)).unwrap())
    );
}

#[test]
fn retrying_a_depth_limit_can_use_an_explicit_leaf_evaluator() {
    let config = Config {
        simulations: 13,
        max_depth: 1,
        ..Config::default()
    };
    let calls = Cell::new(0);
    let sample = |_: &mut Rng| Wide {
        calls: &calls,
        n: 20,
        key: 0,
        turn: Turn::Decision(0),
    };
    let mut s = Session::new(0, config).unwrap();
    assert_eq!(s.rollouts(1, sample), Err(Error::DepthLimit));
    assert!(s.outcome().is_none());
    s.search(13, sample, |_, _| ZeroSum(0.5)).unwrap();
    assert_eq!(
        s.outcome(),
        Some(search(0, config, sample, |_, _| ZeroSum(0.5)).unwrap())
    );
}

#[test]
fn another_observer_key_or_another_action_count_does_not_replace_the_root() {
    let config = Config {
        simulations: 80,
        ..Config::default()
    };
    let calls = Cell::new(0);
    let world = |key, n| Wide {
        calls: &calls,
        n,
        key,
        turn: Turn::Decision(0),
    };
    let mut s = Session::new(0, config).unwrap();
    s.rollouts(7, |_| world(33, 71)).unwrap();
    let before = s.outcome();
    for (key, n, error) in [
        (12, 71, Error::InconsistentRoot),
        (33, 60, Error::InconsistentInformation),
        (33, 0, Error::NoActions),
    ] {
        assert_eq!(s.rollouts(32, |_| world(key, n)), Err(error));
        assert_eq!(s.outcome(), before);
    }
    s.rollouts(s.remaining(), |_| world(33, 71)).unwrap();
    assert_eq!(
        s.outcome(),
        Some(rollouts(0, config, |_| world(33, 71)).unwrap())
    );
}

#[test]
fn first_sample_failure_leaves_the_choice_of_observer_key_open() {
    let calls = Cell::new(0);
    let mut s = Session::new(
        0,
        Config {
            max_depth: 1,
            simulations: 3,
            ..Config::default()
        },
    )
    .unwrap();
    let world = |key| Wide {
        calls: &calls,
        n: 19,
        key,
        turn: Turn::Decision(0),
    };
    assert_eq!(s.rollouts(1, |_| world(5)), Err(Error::DepthLimit));
    assert_eq!(s.search(3, |_| world(7), |_, _| ZeroSum(-0.25)), Ok(3));
    let result = s.outcome().unwrap();
    assert_eq!((result.information_sets, result.edges), (1, 3));
    assert!(
        result
            .policy
            .iter()
            .all(|v| v.visits == 1 && v.mean == -0.25)
    );
}

#[test]
fn portable_uct_replays_past_failures_and_budget_changes() {
    let config = Config {
        seed: 299,
        simulations: 4096,
        ..Config::default()
    };
    let mut uninterrupted = Session::new_portable(0, config).unwrap();
    uninterrupted.rollouts(4096, guess).unwrap();
    let mut paused = Session::new_portable(
        0,
        Config {
            simulations: 16,
            ..config
        },
    )
    .unwrap();
    assert_eq!(paused.rollouts(16, guess), Ok(16));
    paused.extend_to(4096);
    assert_eq!(
        paused.rollouts(1, |rng| {
            let mut state = guess(rng);
            state.turn = Turn::Chance;
            state
        }),
        Err(Error::InvalidRoot)
    );
    while paused.remaining() > 0 {
        paused.rollouts(211, guess).unwrap();
    }
    assert_eq!(paused.outcome(), uninterrupted.outcome());
}
