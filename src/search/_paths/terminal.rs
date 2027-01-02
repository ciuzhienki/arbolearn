//! Values and uncertainty for moves ending the game on the current path.

use super::*;

/// Every visit ends on this path, without a terminal node to cache.
#[derive(Clone)]
struct PathWin<const PAID: bool> {
    terminal: f64,
    discount: f64,
}

impl<const PAID: bool> Game for PathWin<PAID> {
    type Action = u8;
    type Utility = ZeroSum;
    const REWARDS: bool = PAID;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        out.extend([0, 1]);
    }

    fn play(&mut self, _: u8) {}

    fn try_play(&mut self, _: u8) -> Step<ZeroSum> {
        Step::Terminal(ZeroSum(self.terminal))
    }

    fn reward(&self, action: u8) -> (ZeroSum, f64) {
        (ZeroSum(f64::from(action)), self.discount)
    }

    fn outcome(&self) -> Option<ZeroSum> {
        None
    }
}

#[test]
fn zero_discount_fixes_a_path_terminal_even_after_one_visit() {
    // Both runs have the same action values. A nonzero discount leaves the continuation uncertain, so the first action wins the tie in visits.
    for (discount, error, played) in [(0., Some(0.), 1), (0.5, None, 0)] {
        let mut search = Search::new(
            PathWin::<true> {
                terminal: 0.,
                discount,
            },
            Config {
                interior: Interior::Uct { c: 4. },
                lower_bound: Some(LowerBound::default()),
                ..Config::default()
            },
        );
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                noise: Noise::Zero,
                ..Spec::halving(2)
            })
            .unwrap();
        run(&mut search, 1, &mut Uniform);
        let out = search.outcome();
        for action in out.actions() {
            assert_eq!(action.visits, 1);
            assert_eq!(action.value, Some(ZeroSum(f64::from(action.action))));
            assert_eq!(action.spread.unwrap().error, error);
        }
        assert_eq!(out.played_action(), Some(played));
    }
}

#[test]
fn path_means_survive_repeated_extreme_returns() {
    for k in [1, 4, 32] {
        let mut search = Search::new(
            PathWin::<false> {
                terminal: f64::MAX,
                discount: 1.,
            },
            Config {
                variance: true,
                ..Config::default()
            },
        );
        search.begin(Spec::halving(16)).unwrap();
        run(&mut search, k, &mut Uniform);
        let report = search.outcome();
        let action = &report.actions()[0];
        assert_eq!(action.value, Some(ZeroSum(f64::MAX)));
        assert_eq!(action.spread.unwrap().noise, 0.);
        assert_eq!(report.spread(0).unwrap().luck, 0.);
        assert!((report.value().0 / f64::MAX - 16. / 17.).abs() < 1e-13);
        assert_eq!(report.policy_value(), action.value);
    }
}

#[test]
fn an_overflowing_player_cannot_change_another_players_decision_mean() {
    use crate::game::GeneralSum;

    #[derive(Clone)]
    struct Position {
        payoff: GeneralSum<4>,
        path: bool,
        done: bool,
    }

    impl Game for Position {
        type Action = u8;
        type Utility = GeneralSum<4>;
        fn to_move(&self) -> u8 {
            1
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            if !self.done {
                out.extend([0, 1]);
            }
        }
        fn play(&mut self, _: u8) {
            self.done = true;
        }
        fn try_play(&mut self, action: u8) -> Step<Self::Utility> {
            if self.path {
                return Step::Terminal(self.payoff);
            }
            self.play(action);
            Step::Legal
        }
        fn outcome(&self) -> Option<Self::Utility> {
            self.done.then_some(self.payoff)
        }
    }

    for sign in [-1., 1.] {
        let tiny = sign * f64::from_bits(1);
        let large = sign * 2_f64.powi(100);
        for other in [0., sign * f64::MAX] {
            for path in [false, true] {
                let root = Position {
                    payoff: GeneralSum([other, tiny, large, -0.25]),
                    path,
                    done: false,
                };
                let mut search = Search::new(
                    root,
                    Config {
                        interior: Interior::Uct { c: 4. },
                        ..Config::default()
                    },
                );
                search
                    .begin(Spec {
                        root: RootPolicy::Interior,
                        noise: Noise::Zero,
                        ..Spec::halving(2)
                    })
                    .unwrap();
                let mut pending = Vec::new();
                search.step(1, &mut pending);
                let token = pending.pop().unwrap().token;
                search
                    .resolve(
                        token,
                        Evaluation {
                            value: GeneralSum([other, 0., -2. * large, 1.]),
                            actions: &[0, 1],
                            priors: &[1., 1.],
                        },
                    )
                    .unwrap();
                search.step(1, &mut pending);
                search.step(1, &mut pending);
                assert!(pending.is_empty());
                let out = search.outcome();
                assert!(out.actions().iter().map(|a| a.visits).eq([1, 1]));
                // The prediction and two equal terminal observations give `2 * tiny / 3`, which rounds to `tiny`. The third coordinate cancels exactly, and the last keeps the ordinary summation order.
                assert_eq!(out.value(), GeneralSum([other, tiny, 0., 1. / 6.]));
            }
        }
    }
}

fn shared_returns(
    old: [f64; 4],
    new: [f64; 4],
    path: bool,
    first: u32,
    next: u32,
    variance: bool,
) -> [ActionStats<u8, crate::game::GeneralSum<4>>; 2] {
    use crate::driver::{Evaluated, Evaluator};
    use crate::game::GeneralSum;

    #[derive(Clone)]
    struct Fork {
        first: Option<u8>,
        done: bool,
        path: bool,
        old: GeneralSum<4>,
        new: GeneralSum<4>,
    }
    impl Game for Fork {
        type Action = u8;
        type Utility = GeneralSum<4>;
        fn to_move(&self) -> u8 {
            1
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            if self.first.is_none() {
                out.extend([0, 1]);
            } else if !self.done {
                out.push(0);
            }
        }
        fn play(&mut self, action: u8) {
            if self.first.is_none() {
                self.first = Some(action);
            } else {
                self.done = true;
            }
        }
        fn try_play(&mut self, action: u8) -> Step<Self::Utility> {
            match self.first {
                Some(0) => Step::Terminal(self.old),
                Some(_) if self.path => Step::Terminal(self.new),
                _ => {
                    self.play(action);
                    Step::Legal
                }
            }
        }
        fn outcome(&self) -> Option<Self::Utility> {
            self.done.then_some(self.new)
        }
        fn key(&self) -> Option<u128> {
            (self.first.is_some() && !self.done).then_some(7)
        }
    }
    struct Predict;
    impl Evaluator<Fork> for Predict {
        fn evaluate(&mut self, batch: &[&Fork], out: &mut Vec<Evaluated<u8, GeneralSum<4>>>) {
            for position in batch {
                let mut actions = Vec::new();
                position.legal_actions(&mut actions);
                out.push(Evaluated {
                    value: GeneralSum([0.; 4]),
                    priors: vec![1.; actions.len()],
                    actions,
                });
            }
        }
    }
    let root = Fork {
        first: None,
        done: false,
        path,
        old: GeneralSum(old),
        new: GeneralSum(new),
    };
    let mut search = Search::new(
        root,
        Config {
            search_single_action: true,
            variance,
            ..Config::default()
        },
    );
    // Visit the intermediate node, then its path terminal.
    search
        .begin(Spec {
            exclude: vec![1],
            noise: Noise::Zero,
            ..Spec::halving(first + 1)
        })
        .unwrap();
    run(&mut search, 1, &mut Predict);
    search.advance(1).unwrap();
    // The same edge now sees more path terminals or visits to a child. Both histories must contribute to the mean.
    [1, 2].map(|packet| {
        let mut shared = search.clone();
        shared
            .begin(Spec {
                statistics: Statistics::Keep,
                ..Spec::halving(next)
            })
            .unwrap();
        run(&mut shared, packet, &mut Predict);
        let mut edges = shared.outcome().actions();
        assert_eq!(edges.len(), 1);
        let edge = edges.pop().unwrap();
        assert_eq!(edge.visits, first + next);
        edge
    })
}

#[test]
fn identical_path_and_child_returns_have_zero_scatter() {
    // Three path visits followed by one visit to a shared child. Rounding the first group's mean by one step makes the squared distance overflow.
    let x = f64::from_bits(0x6575_5555_5555_555a);
    assert_eq!(3. * x / 3., x.next_up());
    for x in [x, -x] {
        let row = [0., x, 1., 0.];
        for edge in shared_returns(row, row, false, 3, 1, true) {
            let spread = edge.spread.unwrap();
            assert_eq!(spread.noise, 0.);
            assert_eq!(spread.error, Some(0.));
            assert_eq!(edge.value.unwrap().0, row);
        }
        // A genuinely distinct child one step away must still contribute to the variance.
        let mut different = row;
        different[1] = 3. * x / 3.;
        for edge in shared_returns(row, different, false, 3, 1, true) {
            assert_eq!(edge.spread.unwrap().noise, f64::INFINITY);
        }
    }
}

#[test]
fn a_shared_edge_keeps_the_other_players_sums_across_histories() {
    use crate::game::GeneralSum;
    for sign in [-1., 1.] {
        let tiny = sign * f64::from_bits(1);
        let large = sign * 2_f64.powi(100);
        let m = sign * f64::MAX;
        let mixed = |other| {
            (
                1,
                [other, 0., -2. * large, 1.],
                [other, tiny, large, -0.25],
                [other, tiny, 0., 1. / 6.],
            )
        };
        for (first, old, new, expected) in [
            mixed(0.),
            mixed(m),
            // Splitting the second pair across two packets must preserve the tie. A rounded intermediate mean once left a residual near `5e291`.
            (2, [m, -m, 1., 0.], [-m, m, -1., 0.], [0.; 4]),
        ] {
            for path in [false, true] {
                for edge in shared_returns(old, new, path, first, 2, false) {
                    assert_eq!(edge.value, Some(GeneralSum(expected)));
                }
            }
        }
    }
}
