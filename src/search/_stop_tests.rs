//! Tests of the stop when the remaining budget can no longer change the played action (`docs/design/root.md`, stopping).

mod _capacity;
mod _lower_bound;

use super::_tests::run;
use super::*;
use crate::_testing::othello::Othello;
use crate::_testing::tictactoe::TicTacToe;
use crate::_testing::{Bounded, Hashed, legal};
use crate::driver::{Evaluated, Evaluator};
use crate::game::ZeroSum;

/// The positions after `plies` pseudo-random moves from the start of Othello.
fn othello_after(plies: usize, seed: u64) -> Othello {
    let mut p = Othello::new();
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    for _ in 0..plies {
        let moves = legal(&p);
        if moves.is_empty() {
            break;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let pick = moves[(x % moves.len() as u64) as usize];
        p.play(pick);
    }
    p
}

#[test]
fn stopping_when_decided_never_changes_the_played_action() {
    check_decided(Interior::Puct {
        c: 1.25,
        fpu: 0.2,
        loss: None,
    });
    check_decided(Interior::Uct { c: 1.4 });
}

fn check_decided(interior: Interior) {
    let mut stopped = 0;
    for seed in 0..12 {
        for budget in [30, 120, 400] {
            for k in [1, 4] {
                let play = |stop: bool| {
                    let config = Config {
                        seed,
                        interior,
                        stop_when_decided: stop,
                        ..Config::default()
                    };
                    let mut search =
                        Search::new(othello_after(10 + seed as usize % 7, seed), config);
                    search
                        .begin(Spec {
                            root: RootPolicy::Interior,
                            noise: Noise::Zero,
                            ..Spec::halving(budget)
                        })
                        .unwrap();
                    run(&mut search, k, &mut Hashed);
                    let o = search.outcome();
                    let new: u32 = o.actions().iter().map(|a| a.new_visits).sum();
                    (o.played_action(), o.stop_reason(), new)
                };
                let (full, full_reason, full_visits) = play(false);
                let (early, reason, visits) = play(true);
                assert_eq!(full, early, "seed {seed}, budget {budget}, k {k}");
                assert!(visits <= full_visits);
                if reason == Some(StopReason::Decided) {
                    stopped += 1;
                    assert!(visits < budget, "seed {seed}, budget {budget}, k {k}");
                } else {
                    assert_eq!(reason, full_reason);
                }
            }
        }
    }
    assert!(stopped > 0, "no search stopped early");
}

/// Priors that send the first visits into the losing move 0 of the position of [`stopping_when_decided_waits_while_bounds_may_still_prune`], and in its child to the move of O that does not win at once; values of zero.
struct FavorTheLoss {
    root: TicTacToe,
}

impl Evaluator<Bounded<TicTacToe>> for FavorTheLoss {
    fn evaluate(&mut self, batch: &[&Bounded<TicTacToe>], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        let mut after_loss = self.root;
        after_loss.play(0);
        for state in batch {
            let actions = legal(*state);
            let prior = |a: u8| -> f32 {
                if state.0 == self.root {
                    match a {
                        0 => 0.85,
                        1 => 0.10,
                        _ => 0.05,
                    }
                } else if state.0 == after_loss {
                    if a == 1 { 0.55 } else { 0.45 }
                } else {
                    1.0 / actions.len() as f32
                }
            };
            out.push(Evaluated {
                value: ZeroSum(0.0),
                priors: actions.iter().map(|&a| prior(a)).collect(),
                actions,
            });
        }
    }
}

#[test]
fn stopping_matches_every_rivals_best_finish_with_masks_and_pending_visits() {
    let mut search = Search::new(
        Othello::new(),
        Config {
            interior: Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                loss: None,
            },
            stop_when_decided: true,
            ..Config::default()
        },
    );
    search.begin(Spec::halving(0)).unwrap();
    run(&mut search, 1, &mut crate::_testing::Uniform);
    let root = search.root;
    search.spec.root = RootPolicy::Interior;
    // Each edge has zero, one, or two completed visits. Leave zeroes untouched and store the others in reverse order.
    for code in 0_u32..81 {
        let mut position = search.clone();
        let counts = [0, 1, 2, 3].map(|e| (code / 3_u32.pow(e)) % 3);
        for e in (0..4).rev().filter(|&e| counts[e] > 0) {
            let i = position.store.touch(root, e as u32).unwrap();
            position.store.stats.visits[i] = u64::from(counts[e]);
        }
        position.store.node_mut(root).unwrap().count += u64::from(counts.iter().sum::<u32>());
        for pending in [None, Some(0), Some(2)] {
            let mut s = position.clone();
            if let Some(edge) = pending {
                // Only one of these visits was placed. The others are held until the same request returns.
                let i = s.store.touch(root, edge).unwrap();
                let child = s.store.push(Kind::Awaiting, 1, ZeroSum(0.0), &[]);
                s.store.stats.child[i] = child;
                let steps = [(root, edge)];
                s.open_path(&steps, child);
                s.store.stats.flight[i] = 1;
                s.hold_on(child, &steps, 6);
                s.root_new[edge as usize] = 1;
                s.in_flight = 1;
                s.total_new = 1;
            }
            for mask in 0..16 {
                let allowed: Vec<_> = (0..4).filter(|&e| mask & (1 << e) == 0).collect();
                if pending.is_some_and(|e| !allowed.contains(&e)) {
                    continue;
                }
                s.root_mask = (0..4).map(|e| !allowed.contains(&e)).collect();
                s.root_support = allowed.len();
                let visits = |e| counts[e as usize] + u32::from(pending == Some(e));
                for left in 0..=4 {
                    s.spec.budget = Some(left + s.in_flight);
                    let settled = allowed.iter().any(|&e| {
                        visits(e) > 0
                            && allowed.iter().all(|&r| {
                                e == r
                                    || visits(e) > visits(r) + left
                                    || (visits(e) == visits(r) + left && e < r)
                            })
                    });
                    assert_eq!(
                        s.decided(),
                        settled,
                        "{counts:?}, pending {pending:?}, allowed {allowed:?}, left {left}"
                    );
                }
            }
        }
    }
}

#[test]
fn stopping_when_decided_waits_while_bounds_may_still_prune() {
    // X holds 4, 6, and 7 and wins at 1 or 8, while 0 loses to O at 8. After two visits into 0, the counts alone would call 0 decided with one visit left, but that visit proves 0 lost and bounds prune it.
    let mut t = TicTacToe::default();
    for cell in [4, 2, 6, 3, 7, 5] {
        t.play(cell);
    }
    let play = |stop: bool| {
        let config = Config {
            interior: Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                loss: None,
            },
            stop_when_decided: stop,
            ..Config::default()
        };
        let mut search = Search::new(Bounded(t), config);
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                noise: Noise::Zero,
                ..Spec::halving(3)
            })
            .unwrap();
        run(&mut search, 1, &mut FavorTheLoss { root: t });
        let o = search.outcome();
        (o.played_action(), o.stop_reason())
    };
    let (full, _) = play(false);
    let (early, reason) = play(true);
    assert_ne!(full, Some(0), "the full search must find the loss");
    assert_eq!(full, early);
    assert_ne!(reason, Some(StopReason::Decided));
}

#[test]
fn stopping_when_decided_counts_kept_visits_without_overflow() {
    let config = Config {
        interior: Interior::Puct {
            c: 1.25,
            fpu: 0.2,
            loss: None,
        },
        stop_when_decided: true,
        ..Config::default()
    };
    let mut search = Search::new(Othello::new(), config);
    let spec = Spec {
        root: RootPolicy::Interior,
        noise: Noise::Zero,
        ..Spec::halving(15)
    };
    search.begin(spec.clone()).unwrap();
    run(&mut search, 1, &mut Hashed);
    search
        .begin(Spec {
            budget: Some(u32::MAX),
            statistics: Statistics::Keep,
            ..spec
        })
        .unwrap();
    assert!(!search.decided());
}

#[test]
fn unresolved_halving_continues_to_budget() {
    let config = Config {
        seed: 4,
        stop_when_decided: true,
        ..Config::default()
    };
    let mut search = Search::new(Othello::new(), config);
    search.begin(Spec::halving(200)).unwrap();
    run(&mut search, 1, &mut Hashed);
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
}

// Even exact utilities cannot certify the current winner under a frozen Gumbel scale.
// The preferred action wins the first tie on visits, but loses the final one.
#[test]
fn halving_can_reverse_a_decision_without_changing_either_value() {
    #[derive(Clone)]
    struct Fixed(Option<u8>);
    impl Game for Fixed {
        type Action = u8;
        type Utility = ZeroSum;

        fn to_move(&self) -> u8 {
            0
        }
        fn legal_actions(&self, actions: &mut Vec<u8>) {
            if self.0.is_none() {
                actions.extend([0, 1]);
            }
        }
        fn play(&mut self, a: u8) {
            self.0 = Some(a);
        }
        fn outcome(&self) -> Option<ZeroSum> {
            self.0.map(|a| ZeroSum(f64::from(a)))
        }
    }
    let mut search = Search::new(
        Fixed(None),
        Config {
            transform: Transform::Gumbel,
            stop_when_decided: true,
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(64)
        })
        .unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    search
        .resolve(
            requests.pop().unwrap().token,
            Evaluation {
                actions: &[0, 1],
                priors: &[6.0_f32.exp(), 1.0],
                value: ZeroSum(0.0),
            },
        )
        .unwrap();
    let mut values = None;
    for i in 1..=32 {
        assert_eq!(search.step(2, &mut requests).placed, 2);
        let outcome = search.outcome();
        let scores: Vec<_> = outcome
            .actions()
            .into_iter()
            .map(|a| {
                assert_eq!(a.new_visits, i);
                a.value.unwrap()
            })
            .collect();
        assert_eq!(values.get_or_insert_with(|| scores.clone()), &scores);
        // Log prior advantage 6 versus a value bonus increasing from 5.1 to 8.2.
        if i == 1 || i == 32 {
            assert_eq!(outcome.played_action(), Some(u8::from(i == 32)));
        }
        // The certificate must reject the early leader. Once it succeeds, continue the same position with stopping disabled as a control.
        if outcome.stop_reason() == Some(StopReason::Decided) {
            assert!(i > 1);
            assert_eq!(outcome.played_action(), Some(1));
            search.config.stop_when_decided = false;
            search.finished = None;
        }
    }
    assert!(!search.config.stop_when_decided);
}

/// The preferred action has a two-ply tree, rivals have unknown deeper evaluations. Try adverse returns, retained counts, and incomplete packets.
#[test]
fn gumbel_separation_covers_unresolved_rivals() {
    #[derive(Clone)]
    struct Fork {
        depth: u8,
        arm: u8,
        value: f64,
    }
    impl Game for Fork {
        type Action = u8;
        type Utility = ZeroSum;
        fn to_move(&self) -> u8 {
            self.depth % 2
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            if self.outcome().is_none() {
                out.extend(0..if self.depth == 0 { 6 } else { 2 });
            }
        }
        fn play(&mut self, a: u8) {
            if self.depth == 0 {
                self.arm = a;
            }
            self.depth += 1;
        }
        fn outcome(&self) -> Option<ZeroSum> {
            if self.arm == 0 && self.depth == 2 {
                Some(ZeroSum(self.value))
            } else if self.depth == 5 {
                Some(ZeroSum(-self.value))
            } else {
                None
            }
        }
    }
    struct Eval(f32, usize);
    impl Evaluator<Fork> for Eval {
        fn evaluate(&mut self, batch: &[&Fork], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
            for &s in batch {
                self.1 += 1;
                let actions = legal(s);
                let mut priors = vec![1.; actions.len()];
                if s.depth == 0 {
                    priors[0] = self.0;
                }
                out.push(Evaluated {
                    actions,
                    priors,
                    value: ZeroSum(if s.arm == 0 { s.value } else { -s.value }),
                });
            }
        }
    }
    let (mut cases, mut stopped, mut saved) = (0, 0, 0);
    for seed in 0..16 {
        for budget in [13, 32, 65, 127] {
            for packet in [1, 4, 9] {
                for strength in [1., 6., 24.] {
                    let play = |stop| {
                        let mut s = Search::new(
                            Fork {
                                depth: 0,
                                arm: 0,
                                value: if seed % 2 == 0 { -1. } else { 1. },
                            },
                            Config {
                                seed,
                                transform: Transform::Gumbel,
                                ..Config::default()
                            },
                        );
                        let mut eval = Eval(f32::exp(strength), 0);
                        if seed % 3 == 1 {
                            s.begin(Spec::halving(9)).unwrap();
                            run(&mut s, packet, &mut eval);
                        }
                        eval.1 = 0;
                        s.config.stop_when_decided = stop;
                        s.begin(Spec {
                            noise: if seed % 4 < 2 {
                                Noise::Zero
                            } else {
                                Noise::Drawn
                            },
                            statistics: Statistics::Keep,
                            exclude: if seed % 5 == 0 { vec![2] } else { vec![] },
                            ..Spec::halving(budget)
                        })
                        .unwrap();
                        run(&mut s, packet, &mut eval);
                        (
                            s.outcome().played_action().unwrap(),
                            eval.1,
                            s.outcome().stop_reason(),
                        )
                    };
                    let (a, cost, _) = play(false);
                    let (b, used, reason) = play(true);
                    assert_eq!(a, b, "{seed} {budget} {packet} {strength}");
                    cases += 1;
                    if reason == Some(StopReason::Decided) {
                        stopped += 1;
                    }
                    saved += cost - used;
                }
            }
        }
    }
    println!("unresolved cases={cases} early={stopped} saved evaluations={saved}");
    assert!(stopped > 0 && saved > 0);
}
