//! Each node backs up the suffix starting at its own action.

use super::*;
use crate::game::GeneralSum;

type Pay = GeneralSum<2>;

#[derive(Clone)]
struct Path {
    at: usize,
    last: Option<Backup<Pay>>,
    // Turn, reward and discount for the move leaving this position.
    steps: Vec<(Turn<Pay>, Option<Backup<Pay>>)>,
}

impl Game for Path {
    type Key = usize;
    type Action = u8;
    type Utility = Pay;

    fn turn(&self) -> Turn<Pay> {
        self.steps[self.at].0
    }
    fn information(&self, _: Player) -> usize {
        self.at
    }
    fn action_count(&self, _: Player) -> usize {
        1
    }
    fn action(&self, _: Player, _: usize) -> u8 {
        0
    }
    fn chance(&self, _: &mut Rng) -> Option<u8> {
        Some(0)
    }
    fn play(&mut self, actions: &[u8]) {
        let n = if self.turn() == Turn::Simultaneous {
            2
        } else {
            1
        };
        assert_eq!(actions.len(), n);
        self.last = self.steps[self.at].1;
        self.at += 1;
    }
    fn last_transition(&self) -> Option<Backup<Pay>> {
        self.last
    }
}

fn edge(reward: [f64; 2], discount: f64) -> Option<Backup<Pay>> {
    Some(Backup {
        reward: GeneralSum(reward),
        discount,
    })
}

fn line() -> Path {
    Path {
        at: 0,
        last: None,
        steps: vec![
            (Turn::Decision(0), edge([100., -100.], 0.5)),
            (Turn::Chance, edge([5., 6.], 0.5)),
            (Turn::Chance, None),
            (Turn::Decision(1), None),
            (Turn::Simultaneous, edge([0.25, 0.5], 0.5)),
            (Turn::Decision(0), edge([-4., -4.], 0.5)),
            (Turn::Terminal(GeneralSum([10., 8.])), None),
        ],
    }
}

fn expected(at: usize) -> Pay {
    GeneralSum(match at {
        0 => [102.6875, -96.875],
        1 => [5.375, 6.25],
        2..=4 => [0.75, 0.5],
        5 => [1., 0.],
        _ => panic!("terminal"),
    })
}

#[test]
fn every_division_between_tree_and_rollout_yields_the_same_conditional_returns() {
    let config = Config {
        simulations: 21,
        ..Config::default()
    };
    let world = |_: &mut Rng| line();
    let reference = super::super::rollouts(0, config, world).unwrap();
    for chunk in 0..=config.simulations {
        let mut s = Session::new(0, config).unwrap();
        s.rollouts(chunk, world).unwrap();
        s.search(s.remaining(), world, |state, _| expected(state.at))
            .unwrap();
        assert_eq!(s.outcome().unwrap(), reference);
        assert_eq!(s.policy().next().unwrap().mean, expected(0).of(0));
        for (&(player, at), &node) in &s.ids {
            let action = s.nodes[node].policy().next().unwrap();
            assert_eq!(action.mean, expected(at).of(player));
        }
        assert_eq!(s.ids.len(), 4);
    }
    for max_depth in 1..=6 {
        let config = Config {
            max_depth,
            ..config
        };
        let out = super::super::search(0, config, world, |s, _| expected(s.at)).unwrap();
        assert_eq!(out.policy, reference.policy);
    }
}

#[test]
fn closed_edges_need_no_successor_or_evaluation_in_tree_or_rollout() {
    let mut state = line();
    state.steps.truncate(4);
    state.steps[3].1 = edge([0.75, 0.5], 0.);
    let mut session = Session::new(0, Config::default()).unwrap();
    session.rollouts(1, |_| state.clone()).unwrap();
    session
        .search(10, |_| state.clone(), |_, _| panic!("closed"))
        .unwrap();
    assert_eq!(session.policy().next().unwrap().mean, expected(0).of(0));
    state.steps.truncate(1);
    state.steps[0].1 = edge([-4., -20.], 0.);
    let result = super::super::rollouts(0, Config::default(), |_| state.clone()).unwrap();
    assert_eq!(result.policy[0].mean, -4.);
}

#[test]
fn invalid_intermediate_returns_and_discounts_are_atomic() {
    let config = Config {
        simulations: 8,
        ..Default::default()
    };
    let mut s = Session::new(0, config).unwrap();
    for prefix in [0, 4] {
        s.rollouts(prefix, |_| line()).unwrap();
        let original = s.outcome();
        for (at, bad, cause) in [
            (0, edge([0.; 2], f64::NAN), Error::InvalidDiscount),
            (5, edge([1.; 2], 1.1), Error::InvalidDiscount),
            (1, edge([0., f64::NAN], 0.), Error::InvalidUtility),
            (5, edge([0., f64::NEG_INFINITY], 1.), Error::InvalidUtility),
        ] {
            let mut state = line();
            state.steps[at].1 = bad;
            assert_eq!(s.rollouts(1, |_| state.clone()), Err(cause));
            assert_eq!(s.outcome(), original);
        }
    }
    // The root coordinates exceed the declared joint range, but only the joint return must fit.
    let original = s.outcome();
    let mut bad = line();
    bad.steps[4].1 = edge([0., 2.], 1.);
    assert_eq!(s.rollouts(1, |_| bad.clone()), Err(Error::InvalidUtility));
    assert_eq!(s.outcome(), original);
    let mut overflow = line();
    overflow.steps[5].1 = edge([f64::MAX, 0.], 1.);
    overflow.steps[6].0 = Turn::Terminal(GeneralSum([f64::MAX, 0.]));
    assert_eq!(
        s.rollouts(1, |_| overflow.clone()),
        Err(Error::InvalidUtility)
    );
    assert_eq!(s.outcome(), original);
    s.rollouts(s.remaining(), |_| line()).unwrap();
    assert_eq!(
        s.outcome(),
        Some(super::super::rollouts(0, config, |_| line()).unwrap())
    );
}

#[test]
fn known_wins_include_the_last_reward_and_discount() {
    let board = Path {
        at: 0,
        last: None,
        steps: vec![
            (Turn::Decision(0), edge([0.5, 0.], 0.25)),
            (Turn::Terminal(GeneralSum([2., 0.])), None),
        ],
    };
    let mut out = super::super::rollouts(0, Config::default(), |_| board.clone()).unwrap();
    assert_eq!(out.policy[0].mean, 1.);
    out.policy.push(Move {
        action: 7,
        mean: 0.,
        visits: 999,
        probability: 0.,
    });
    assert_eq!(out.best(), Some(7));
    assert_eq!(out.best_known(&board, 1.), Some(0));
    let closed = Path {
        steps: vec![(Turn::Decision(0), edge([1., 0.], 0.))],
        ..board
    };
    assert_eq!(out.best_known(&closed, 1.), Some(0));
}

#[test]
fn rollout_suffix_keeps_its_low_part_when_the_tree_reaches_it() {
    let m = 2f64.powi(54);
    for player in [0, 1] {
        let world = |_: &mut Rng| Path {
            at: 0,
            last: None,
            steps: vec![
                (Turn::Decision(player), edge([-m, m], 1.)),
                (Turn::Decision(1 - player), edge([m, -m], 1.)),
                (Turn::Decision(player), edge([1., -1.], 1.)),
                (Turn::Terminal(GeneralSum([0., 0.])), None),
            ],
        };
        let config = Config {
            simulations: 12,
            ..Config::default()
        };
        let mut search = Session::new(player, config).unwrap();
        let sign = if player == 0 { 1. } else { -1. };
        for completed in 1..=config.simulations {
            assert_eq!(search.rollouts(1, world), Ok(1));
            assert_eq!(search.completed(), completed);
            assert_eq!(search.policy().next().unwrap().mean, sign);
        }
        assert_eq!(
            super::super::rollouts(player, config, world).unwrap(),
            search.outcome().unwrap()
        );
        for (&(p, depth), &id) in &search.ids {
            let expected = if depth == 1 {
                GeneralSum([m, -m])
            } else {
                GeneralSum([1., -1.])
            };
            assert_eq!(
                search.nodes[id].policy().next().unwrap().mean,
                expected.of(p)
            );
        }
    }
}

#[test]
fn only_a_real_bootstrap_at_the_join_rounds_a_discounted_payoff() {
    let m = 2f64.powi(54);
    let config = Config {
        simulations: 2,
        ..Config::default()
    };
    for cut in [false, true] {
        let world = |_: &mut Rng| {
            let mut steps = vec![
                (Turn::Decision(0), edge([-m / 2., 0.], 0.5)),
                (Turn::Decision(0), edge([m, 0.], if cut { 0. } else { 1. })),
            ];
            if !cut {
                steps.push((Turn::Terminal(GeneralSum([1., 0.])), None));
            }
            Path {
                at: 0,
                last: None,
                steps,
            }
        };
        let simulated = super::super::rollouts(0, config, world).unwrap();
        let predicted = super::super::search(0, config, world, |s, _| {
            assert_eq!(s.at, 1);
            GeneralSum([m, 0.])
        })
        .unwrap();
        assert_eq!(simulated.policy[0].mean, if cut { 0. } else { 0.5 });
        assert_eq!(predicted.policy[0].mean, if cut { 0. } else { 0.25 });
        assert_eq!(simulated.policy[0].visits, 2);
        assert_eq!(predicted.policy[0].visits, 2);
    }
}
