//! Weighted lotteries test visit allocation, expectation bounds, and rounding at chance nodes.

use crate::_testing::Uniform;
use crate::game::{Game, GeneralSum, Utility, ZeroSum};
use crate::search::_tests::run;
use crate::search::{Config, Evaluation, Proof, Search, Spec, Status, StopReason};

#[derive(Clone, Copy)]
enum Stage {
    Chance,
    Choice,
    Paid(usize),
}

#[derive(Clone)]
struct Draw<U> {
    weights: [f64; 2],
    values: [U; 2],
    range: (U, U),
    // The second outcome can let player zero choose either payout.
    offer_choice: bool,
    stage: Stage,
}

impl<U: Utility> Game for Draw<U> {
    type Action = usize;
    type Utility = U;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<usize>) {
        if self.outcome().is_none() {
            out.extend([0, 1]);
        }
    }

    fn chance_outcomes(&self, out: &mut Vec<(usize, f64)>) -> bool {
        if !matches!(self.stage, Stage::Chance) {
            return false;
        }
        out.extend(self.weights.into_iter().enumerate());
        true
    }

    fn play(&mut self, action: usize) {
        self.stage = match self.stage {
            Stage::Chance if self.offer_choice && action == 1 => Stage::Choice,
            _ => Stage::Paid(action),
        };
    }

    fn outcome(&self) -> Option<U> {
        match self.stage {
            Stage::Paid(i) => Some(self.values[i]),
            _ => None,
        }
    }

    fn utility_range(&self) -> Option<(U, U)> {
        Some(self.range)
    }
}

#[test]
fn an_afterstate_proof_applies_only_to_its_distribution() {
    let mut search = Search::new(
        Draw {
            weights: [1., 1.],
            values: [ZeroSum(-1.), ZeroSum(1.)],
            range: (ZeroSum(-1.), ZeroSum(1.)),
            offer_choice: false,
            stage: Stage::Chance,
        },
        Config {
            afterstates: true,
            ..Config::default()
        },
    );
    let masked = |action| Spec {
        exclude: vec![action],
        ..Spec::halving(4)
    };
    search.begin(masked(0)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    search
        .resolve_exact(
            requests[0].token,
            Evaluation {
                value: ZeroSum(0.),
                actions: &[],
                priors: &[],
            },
            &Proof::chance(1),
        )
        .unwrap();
    assert_eq!(search.outcome().stop_reason(), None);
    assert_eq!(search.outcome().policy_value(), None);
    for (spec, value, visits) in [
        (masked(0), 1., 1),
        (Spec::halving(4), 0., 0),
        (masked(0), 1., 0),
        (masked(1), -1., 1),
    ] {
        search.begin(spec).unwrap();
        run(&mut search, 1, &mut Uniform);
        let outcome = search.outcome();
        assert_eq!(outcome.stop_reason(), Some(StopReason::Solved));
        assert_eq!(outcome.value(), ZeroSum(0.));
        assert_eq!(outcome.proof(), Some(1));
        assert_eq!(outcome.visits().1, visits);
        assert_eq!(outcome.policy_value(), Some(ZeroSum(value)));
        assert_eq!(outcome.training_targets().value, Some(ZeroSum(value)));
    }
}

#[test]
fn conditional_targets_need_evidence_but_zero_weight_exclusions_do_not() {
    for (weights, expected) in [([1., 1.], None), ([1., 0.], Some(ZeroSum(0.25)))] {
        let mut search = Search::new(
            Draw {
                weights,
                values: [ZeroSum(1.), ZeroSum(-1.)],
                range: (ZeroSum(-1.), ZeroSum(1.)),
                offer_choice: false,
                stage: Stage::Chance,
            },
            Config {
                afterstates: true,
                ..Config::default()
            },
        );
        search
            .begin(Spec {
                exclude: vec![1],
                ..Spec::halving(0)
            })
            .unwrap();
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        search
            .resolve(
                requests[0].token,
                Evaluation {
                    value: ZeroSum(0.25),
                    actions: &[],
                    priors: &[],
                },
            )
            .unwrap();
        assert_eq!(search.outcome().training_targets().value, expected);
    }
}

#[test]
fn a_zero_mass_outcome_never_receives_the_excluded_outcomes_visits() {
    let root = Draw {
        weights: [1., 0.],
        values: [ZeroSum(1.), ZeroSum(-1.)],
        range: (ZeroSum(-1.), ZeroSum(1.)),
        offer_choice: false,
        stage: Stage::Chance,
    };
    let mut search = Search::new(root, Config::default());
    search
        .begin(Spec {
            exclude: vec![0],
            ..Spec::halving(8)
        })
        .unwrap();
    let mut requests = Vec::new();
    let report = search.step(4, &mut requests);
    assert_eq!(report.status, Status::Finished(StopReason::Stuck));
    assert!(requests.is_empty());
    assert_eq!(search.outcome().visits(), (0, 0));
    assert_eq!(search.outcome().played_action(), None);
    assert_eq!(search.outcome().policy_value(), None);
}

#[test]
fn a_rare_outcome_still_contributes_to_the_proof_and_variance() {
    let root = Draw {
        weights: [1., 1e-20],
        values: [ZeroSum(1.), ZeroSum(-1.)],
        range: (ZeroSum(-1.), ZeroSum(1.)),
        offer_choice: false,
        stage: Stage::Chance,
    };
    let mut search = Search::new(
        root,
        Config {
            variance: true,
            ..Config::default()
        },
    );
    search.begin(Spec::halving(2)).unwrap();
    let mut requests = Vec::new();
    assert_eq!(search.step(1, &mut requests).status, Status::Running);
    let (lo, hi) = search.outcome().bounds().unwrap();
    assert!(lo < hi);
    assert_eq!(search.outcome().proof(), None);
    assert_eq!(
        search.step(1, &mut requests).status,
        Status::Finished(StopReason::Solved)
    );
    let result = search.outcome();
    assert_eq!(result.action_visits(1), Some((1, 1)));
    assert_eq!(result.proof(), Some(1));
    assert_eq!(result.spread(0).unwrap().luck, 4e-20);
}

#[test]
fn visiting_the_rare_outcome_first_preserves_its_variance_on_reuse() {
    let mut search = Search::new(
        Draw {
            weights: [1., 1e-20],
            values: [ZeroSum(1.), ZeroSum(-1.)],
            range: (ZeroSum(-1.), ZeroSum(1.)),
            offer_choice: false,
            stage: Stage::Chance,
        },
        Config {
            variance: true,
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            exclude: vec![0],
            ..Spec::halving(1)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.outcome().action_visits(1), Some((1, 1)));

    search
        .begin(Spec {
            statistics: crate::search::Statistics::Keep,
            ..Spec::halving(1)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    let result = search.outcome();
    assert_eq!(result.proof(), Some(1));
    assert_eq!(result.spread(0).unwrap().luck, 4e-20);
}

#[test]
fn each_player_needs_their_own_proof_after_the_rare_child_is_expanded() {
    let high = GeneralSum([1., 1.]);
    let low = GeneralSum([0., 0.]);
    let root = Draw {
        weights: [1., 1e-20],
        values: [high, low],
        range: (low, high),
        offer_choice: true,
        stage: Stage::Chance,
    };
    let mut search = Search::new(root, Config::default());
    search.begin(Spec::halving(4)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    search.step(1, &mut requests);
    search
        .resolve(
            requests.pop().unwrap().token,
            Evaluation {
                value: low,
                actions: &[0, 1],
                priors: &[1., 1.],
            },
        )
        .unwrap();
    assert_eq!(search.outcome().proof(), None);
    // The mover can earn one. An unseen reply could tie and pay the other player less.
    search.step(1, &mut requests);
    let result = search.outcome();
    assert_eq!(result.bounds_for(0), Some((1., 1.)));
    let (lo, hi) = result.bounds_for(1).unwrap();
    assert!(lo < hi);
    assert_eq!(result.proof(), None);
    search.step(1, &mut requests);
    assert_eq!(search.outcome().bounds_for(1), Some((1., 1.)));
    assert_eq!(search.outcome().proof(), Some(2));
}

#[test]
fn an_expectation_at_either_endpoint_stays_in_the_declared_box() {
    // In binary64, 0.8 * 0.1 + 0.2 * 0.1 rounds above 0.1.
    for value in [-0.1, 0.1] {
        let root = Draw {
            weights: [4., 1.],
            values: [ZeroSum(value); 2],
            range: (ZeroSum(-0.1), ZeroSum(0.1)),
            offer_choice: false,
            stage: Stage::Chance,
        };
        let mut search = Search::new(root, Config::default());
        search.begin(Spec::halving(2)).unwrap();
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        search.step(1, &mut requests);
        let result = search.outcome();
        assert_eq!(result.bounds(), Some((value, value)));
        assert_eq!(result.bounds_for(1), Some((-value, -value)));
        assert_eq!(result.value(), ZeroSum(value));
        assert_eq!(result.proof(), Some(1));
    }
}

/// Exact integer deficits avoid using the production floating-point allocator as its own reference. Weights sum to 128 and include a zero and ties.
#[test]
fn weighted_lotteries_match_integer_packets_and_expectations() {
    #[derive(Clone)]
    struct Lottery {
        weights: [u32; 9],
        result: Option<u8>,
    }
    impl Game for Lottery {
        type Action = u8;
        type Utility = ZeroSum;
        fn to_move(&self) -> u8 {
            0
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            if self.result.is_none() {
                out.extend(0..9);
            }
        }
        fn play(&mut self, a: u8) {
            self.result = Some(a);
        }
        fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
            if self.result.is_some() {
                return false;
            }
            out.extend(
                self.weights
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| (i as u8, f64::from(w))),
            );
            true
        }
        fn outcome(&self) -> Option<ZeroSum> {
            self.result.map(|a| ZeroSum(f64::from(a) - 4.))
        }
    }
    let mut rng = crate::rng::Rng::new(34051);
    let mut cases = 0;
    for _ in 0..64 {
        let mut weights = [0u32; 9];
        weights[1..].fill(1);
        for _ in 0..120 {
            let i = if rng.next_u64().is_multiple_of(3) {
                1
            } else {
                1 + rng.next_u64() as usize % 8
            };
            weights[i] += 1;
        }
        for budget in [1, 3, 16, 128] {
            for k in [1, 3, 8, 128] {
                let mut want = [0u32; 9];
                let mut placed = 0;
                while placed < budget {
                    let end = (placed + k).min(budget);
                    while placed < end {
                        let i = (1..9)
                            .max_by_key(|&i| {
                                (
                                    i64::from(weights[i] * end) - 128 * i64::from(want[i]),
                                    weights[i],
                                    std::cmp::Reverse(i),
                                )
                            })
                            .unwrap();
                        want[i] += 1;
                        placed += 1;
                    }
                }
                let mut s = Search::new(
                    Lottery {
                        weights,
                        result: None,
                    },
                    Config::default(),
                );
                s.begin(Spec::halving(budget)).unwrap();
                run(&mut s, k, &mut Uniform);
                let out = s.outcome();
                let mut mass = 0.;
                let mut sum = 0.;
                for (i, &n) in want.iter().enumerate() {
                    assert_eq!(out.action_visits(i as u8).unwrap().0, u64::from(n));
                    if n > 0 {
                        mass += f64::from(weights[i]);
                        sum += f64::from(weights[i]) * (i as f64 - 4.);
                    }
                }
                if budget == 128 {
                    assert_eq!(weights, want);
                }
                assert!((out.value().0 - sum / mass).abs() < 1e-12);
                cases += 1;
            }
        }
    }
    println!("chance packets and expectations={cases}");
}
