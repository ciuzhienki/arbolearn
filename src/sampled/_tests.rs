use super::*;
use crate::game::{GeneralSum, ZeroSum};
use std::cell::Cell;
use std::collections::HashSet;

mod _generated;
mod _joint;
mod _sessions;
mod _targets;

/// Player 0 chooses whether to enter. Player 1 must guess a hidden bit.
/// A perfect-information player would always guess right.
#[derive(Clone)]
struct Guess {
    bit: usize,
    reveal: bool,
    turn: Turn<ZeroSum>,
}

impl Game for Guess {
    type Action = usize;
    type Utility = ZeroSum;
    type Key = usize;

    fn turn(&self) -> Turn<ZeroSum> {
        self.turn
    }
    fn information(&self, p: Player) -> usize {
        if self.reveal && p == 1 { self.bit } else { 0 }
    }
    fn action_count(&self, _: Player) -> usize {
        2
    }
    fn action(&self, _: Player, index: usize) -> usize {
        index
    }
    fn play(&mut self, actions: &[usize]) {
        self.turn = match (self.turn, actions) {
            (Turn::Decision(0), [0]) => Turn::Terminal(ZeroSum(-0.4)),
            (Turn::Decision(0), [1]) => Turn::Decision(1),
            (Turn::Decision(1), [guess]) => {
                Turn::Terminal(ZeroSum(if *guess == self.bit { -1.0 } else { 1.0 }))
            }
            _ => panic!("expected one action"),
        }
    }
}

#[test]
fn opponent_can_only_condition_on_information_they_observe() {
    for (reveal, best, sets) in [(false, 1, 2), (true, 0, 3)] {
        let run = || {
            rollouts(
                0,
                Config {
                    simulations: 2048,
                    ..Config::default()
                },
                |rng| Guess {
                    bit: index(rng, 2),
                    reveal,
                    turn: Turn::Decision(0),
                },
            )
            .unwrap()
        };
        let result = run();
        assert_eq!(result, run());
        assert_eq!(result.best(), Some(best));
        assert_eq!(result.information_sets, sets);
        assert_eq!(result.policy.iter().map(|a| a.visits).sum::<u32>(), 2048);
    }
}

#[test]
fn best_known_replays_wins_in_the_acting_players_coordinates() {
    let root = Guess {
        bit: 1,
        reveal: true,
        turn: Turn::Decision(1),
    };
    let outcome = Outcome {
        policy: vec![
            Move {
                action: 0,
                visits: 3,
                mean: 1.0,
                probability: 0.75,
            },
            Move {
                action: 1,
                visits: 1,
                mean: 1.0,
                probability: 0.25,
            },
        ],
        information_sets: 1,
        edges: 2,
    };
    // Both estimates look like wins, but only the second move wins on replay.
    assert_eq!(outcome.best(), Some(0));
    assert_eq!(outcome.best_known(&root, 1.0), Some(1));
    let entry = Guess {
        turn: Turn::Decision(0),
        ..root
    };
    assert_eq!(outcome.best_known(&entry, 1.0), outcome.best());
    let finished = Guess {
        turn: Turn::Terminal(ZeroSum(0.0)),
        ..root
    };
    assert_eq!(outcome.best_known(&finished, 1.0), None);
}

struct Matrix {
    matching: bool,
    width: usize,
    result: Option<GeneralSum<3>>,
}

impl Game for Matrix {
    type Action = usize;
    type Utility = GeneralSum<3>;
    type Key = ();

    fn turn(&self) -> Turn<Self::Utility> {
        self.result.map_or(Turn::Simultaneous, Turn::Terminal)
    }
    fn information(&self, _: Player) {}
    fn action_count(&self, p: Player) -> usize {
        if p == 2 { 1 } else { self.width }
    }
    fn action(&self, _: Player, index: usize) -> usize {
        index
    }
    fn play(&mut self, actions: &[usize]) {
        let &[a, b, 0] = actions else {
            panic!("expected one atomic move with a pass")
        };
        let values = if self.matching {
            let win = if a == b { 1.0 } else { -1.0 };
            [win, -win, 0.0]
        } else {
            [f64::from(a == 0), f64::from(b == 1), 0.5]
        };
        self.result = Some(GeneralSum(values));
    }
}

#[test]
fn independent_exp3_players_mix_and_respect_each_players_payoff() {
    let config = Config {
        simulations: 8192,
        ..Config::default()
    };
    for p in 0..2 {
        for matching in [true, false] {
            let out = rollouts(p, config, |_| Matrix {
                matching,
                width: 2,
                result: None,
            })
            .unwrap();
            assert_eq!((out.information_sets, out.edges), (3, 5));
            let chosen = out
                .policy
                .iter()
                .find(|a| a.action == usize::from(p))
                .unwrap();
            if matching {
                assert!((chosen.probability - 0.5).abs() < 0.1, "{out:?}");
            } else {
                assert!(chosen.probability > 0.9, "{out:?}");
            }
            assert!(out.sample(&mut Rng::new(0)).is_some());
        }
    }
}

#[test]
fn joint_actions_never_form_a_cartesian_product_or_a_dense_vector() {
    for width in [Width::All, Width::Progressive, Width::Ranked] {
        let config = Config {
            width,
            simulations: 64,
            ..Config::default()
        };
        let out = rollouts(1, config, |_| Matrix {
            matching: true,
            width: usize::MAX,
            result: None,
        })
        .unwrap();
        assert!(out.edges <= if width == Width::All { 129 } else { 17 });
        assert_eq!(out.policy.iter().map(|a| a.visits).sum::<u32>(), 64);
        if width == Width::Ranked {
            assert!(out.policy.iter().all(|a| a.action < 8));
        }
    }
}

struct Wide<'a> {
    calls: &'a Cell<usize>,
    n: usize,
    key: usize,
    turn: Turn<ZeroSum>,
}

impl Game for Wide<'_> {
    type Action = usize;
    type Utility = ZeroSum;
    type Key = usize;

    fn turn(&self) -> Turn<ZeroSum> {
        self.turn
    }
    fn information(&self, _: Player) -> usize {
        self.key
    }
    fn action_count(&self, _: Player) -> usize {
        self.n
    }
    fn action(&self, _: Player, i: usize) -> usize {
        assert!(i < self.n);
        self.calls.set(self.calls.get() + 1);
        i
    }
    fn play(&mut self, actions: &[usize]) {
        self.turn = match self.turn {
            Turn::Decision(_) => Turn::Chance,
            Turn::Chance => {
                assert_eq!(actions, &[7]);
                Turn::Terminal(ZeroSum(0.5))
            }
            _ => panic!("unexpected turn"),
        }
    }
    fn chance(&self, _: &mut Rng) -> Option<usize> {
        Some(7)
    }
}

#[test]
fn indexed_moves_are_generated_once_even_with_chance_and_full_width() {
    for (width, n, expected) in [
        (Width::All, 37, 37),
        (Width::All, usize::MAX, 257),
        (Width::Progressive, usize::MAX, 17),
        (Width::Ranked, usize::MAX, 17),
    ] {
        let calls = Cell::new(0);
        let config = Config {
            width,
            simulations: 257,
            max_depth: 2,
            ..Config::default()
        };
        let out = rollouts(0, config, |_| Wide {
            calls: &calls,
            n,
            key: 0,
            turn: Turn::Decision(0),
        })
        .unwrap();
        let actions: HashSet<_> = out.policy.iter().map(|m| m.action).collect();
        assert_eq!(
            (calls.get(), out.edges, actions.len()),
            (expected, expected, expected)
        );
        assert!(out.policy.iter().all(|m| m.mean == 0.5));
        if width == Width::Ranked {
            assert!(actions.iter().all(|&a| a < expected));
        }
    }
}

#[test]
fn reject_inconsistent_worlds_empty_actions_and_wrong_observer() {
    let calls = Cell::new(0);
    let config = Config {
        simulations: 2,
        ..Config::default()
    };
    for (key, n, expected) in [
        (1, 2, Error::InconsistentRoot),
        (0, 3, Error::InconsistentInformation),
        (0, 0, Error::NoActions),
    ] {
        let mut first = true;
        let result = rollouts(0, config, |_| {
            let (key, n) = if std::mem::take(&mut first) {
                (0, 2)
            } else {
                (key, n)
            };
            Wide {
                calls: &calls,
                key,
                n,
                turn: Turn::Decision(0),
            }
        });
        assert_eq!(result, Err(expected));
    }
    let sample = |_: &mut Rng| Wide {
        calls: &calls,
        n: 2,
        key: 0,
        turn: Turn::Decision(0),
    };
    assert_eq!(rollouts(1, config, sample), Err(Error::InvalidRoot));
    assert_eq!(rollouts(2, config, sample), Err(Error::InvalidPlayer));
}

#[test]
fn reject_nonfinite_payoffs_even_for_players_who_never_acted() {
    struct Forced(Turn<GeneralSum<3>>);

    impl Game for Forced {
        type Action = ();
        type Utility = GeneralSum<3>;
        type Key = ();

        fn turn(&self) -> Turn<Self::Utility> {
            self.0
        }
        fn information(&self, _: Player) {}
        fn action_count(&self, _: Player) -> usize {
            1
        }
        fn action(&self, _: Player, _: usize) {}
        fn play(&mut self, _: &[()]) {
            self.0 = match self.0 {
                Turn::Decision(0) => Turn::Decision(1),
                _ => Turn::Terminal(GeneralSum([0.0, 1.0, f64::INFINITY])),
            };
        }
    }

    let config = Config {
        simulations: 1,
        ..Config::default()
    };
    let sample = |_: &mut Rng| Forced(Turn::Decision(0));
    assert_eq!(rollouts(0, config, sample), Err(Error::InvalidUtility));
    assert_eq!(
        search(0, config, sample, |_, _| GeneralSum([0.0, 1.0, f64::NAN])),
        Err(Error::InvalidUtility)
    );
}

#[test]
fn cutoff_uses_evaluator_but_never_silently_truncates_rollouts() {
    let calls = Cell::new(0);
    let config = Config {
        simulations: 8,
        max_depth: 1,
        ..Config::default()
    };
    let sample = |_: &mut Rng| Wide {
        calls: &calls,
        n: 2,
        key: 0,
        turn: Turn::Decision(0),
    };
    assert_eq!(rollouts(0, config, sample), Err(Error::DepthLimit));
    let out = search(0, config, sample, |g, _| {
        assert_eq!(g.turn(), Turn::Chance);
        ZeroSum(3.0)
    })
    .unwrap();
    assert!(out.policy.iter().all(|m| m.mean == 3.0));
    assert_eq!(
        search(0, config, sample, |_, _| ZeroSum(f64::NAN)),
        Err(Error::InvalidUtility)
    );
    assert_eq!(
        rollouts(
            0,
            Config {
                joint_range: (0.0, 0.1),
                ..config
            },
            |_| Matrix {
                matching: true,
                width: 2,
                result: None
            }
        ),
        Err(Error::InvalidUtility)
    );
}

/// A forced decision leads to a simultaneous guess. Only the second player observes the bit. Nature resolves the game after the joint move.
struct Signal {
    turn: Turn<ZeroSum>,
    bit: usize,
    payoff: f64,
    repeat: bool,
}

impl Game for Signal {
    type Action = usize;
    type Utility = ZeroSum;
    type Key = usize;

    fn turn(&self) -> Turn<ZeroSum> {
        self.turn
    }

    fn information(&self, p: Player) -> usize {
        match self.turn {
            Turn::Decision(_) => 0,
            _ if p == 1 => self.bit,
            _ => 1,
        }
    }

    fn action_count(&self, _: Player) -> usize {
        if self.turn == Turn::Simultaneous {
            2
        } else {
            1
        }
    }
    fn action(&self, _: Player, i: usize) -> usize {
        i
    }

    fn play(&mut self, actions: &[usize]) {
        self.turn = match (self.turn, actions) {
            (Turn::Decision(0), [0]) if self.repeat => self.turn,
            (Turn::Decision(0), [0]) => Turn::Simultaneous,
            (Turn::Simultaneous, [a, b]) => {
                self.payoff = f64::from(*a == self.bit) - f64::from(*b == self.bit);
                Turn::Chance
            }
            (Turn::Chance, [7]) => Turn::Terminal(ZeroSum(self.payoff)),
            _ => panic!("unexpected transition"),
        }
    }

    fn chance(&self, _: &mut Rng) -> Option<usize> {
        Some(7)
    }
}

#[test]
fn hidden_joint_turn_uses_each_players_key_and_applies_chance_after_both_moves() {
    let cfg = Config {
        simulations: 2048,
        max_depth: 3,
        ..Config::default()
    };
    let sample = |rng: &mut Rng| Signal {
        turn: Turn::Decision(0),
        bit: index(rng, 2),
        payoff: 0.0,
        repeat: false,
    };
    let out = rollouts(0, cfg, sample).unwrap();
    assert_eq!(out.information_sets, 4);
    assert_eq!(out.edges, 7);
    assert!((-0.6..-0.3).contains(&out.policy[0].mean));
    assert_eq!(
        rollouts(0, cfg, |rng| Signal {
            repeat: true,
            ..sample(rng)
        }),
        Err(Error::RepeatedInformation)
    );
}

#[test]
fn invalid_configuration_fails_before_sampling() {
    for config in [
        Config {
            simulations: 0,
            ..Config::default()
        },
        Config {
            max_depth: 0,
            ..Config::default()
        },
        Config {
            exploration: f64::NAN,
            ..Config::default()
        },
        Config {
            joint_range: (1.0, 1.0),
            ..Config::default()
        },
    ] {
        assert_eq!(
            rollouts::<Guess>(0, config, |_| panic!("unexpected sample")),
            Err(Error::InvalidConfig)
        );
    }
}
