//! Paired endgame measurements with the sharp static evaluator and with random playouts.

use crate::othello::{Move, Othello};
use crate::positions::Position;
use arbolearn::driver::{Evaluated, Evaluator, single};
use arbolearn::game::{Game, ZeroSum};
use arbolearn::search::{Config, Interior, Noise, RootPolicy, Search, Spec, Transform};

// The static evaluator of the endgame experiments, copied from the tests of the library (`src/_testing/endgame.rs`): sharp priors from a softmax over the scores of the children, the stand-in for a network.
/// A static score for the player to move: mobility, corners, and discs.
fn score(p: &Othello) -> f64 {
    const CORNERS: u64 = 0x8100_0000_0000_0081;
    let mobility =
        f64::from(p.move_mask().count_ones()) - f64::from(p.opponent_moves().count_ones());
    let corners =
        f64::from((p.own() & CORNERS).count_ones()) - f64::from((p.opp() & CORNERS).count_ones());
    let discs = f64::from(p.own().count_ones()) - f64::from(p.opp().count_ones());
    0.1 * mobility + 0.5 * corners + 0.02 * discs
}

/// Values a state by a squashed static score, with priors from a softmax over the scores of its children, sharp by design.
pub struct Heuristic;

impl Evaluator<Othello> for Heuristic {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        let mut moves = Vec::new();
        for &state in batch {
            moves.clear();
            state.legal_actions(&mut moves);
            let logits: Vec<f64> = moves
                .iter()
                .map(|&m| {
                    let mut child = *state;
                    child.play(m);
                    -3.0 * score(&child)
                })
                .collect();
            let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = logits.iter().map(|l| (l - top).exp()).collect();
            let z: f64 = weights.iter().sum();
            out.push(Evaluated {
                value: ZeroSum(if state.to_move() == 0 {
                    score(state).tanh()
                } else {
                    -score(state).tanh()
                }),
                actions: moves.clone(),
                priors: weights.iter().map(|w| (w / z) as f32).collect(),
            });
        }
    }
}

/// One result per position in the same order, regardless of thread count.
fn hits<E: Evaluator<Othello>>(
    games: &[Position],
    budget: u32,
    config: Config,
    evaluator: impl Fn(u64) -> E + Send + Copy,
) -> Vec<bool> {
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .saturating_sub(4)
        .max(1);
    let mut all: Vec<(usize, bool)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    games
                        .iter()
                        .enumerate()
                        .skip(t)
                        .step_by(threads)
                        .map(|(i, e)| {
                            let seed = i as u64;
                            let mut s = Search::new(e.state(), Config { seed, ..config });
                            let mut spec = Spec {
                                noise: Noise::Zero,
                                ..Spec::halving(budget)
                            };
                            if config.interior != Interior::Tracking {
                                spec.root = RootPolicy::Interior;
                            }
                            s.begin(spec).expect("a fresh search");
                            single(&mut s, &mut evaluator(seed), 1, || false).expect("protocol");
                            (
                                i,
                                e.optimal(s.outcome().played_action().expect("a played action")),
                            )
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a probe thread panicked"))
            .collect()
    });
    all.sort_by_key(|&(i, _)| i);
    all.into_iter().map(|(_, h)| h).collect()
}

fn paired_hits(games: &[Position], budget: u32, config: Config, sharp: bool) -> Vec<bool> {
    if sharp {
        hits(games, budget, config, |_| Heuristic)
    } else {
        hits(games, budget, config, |seed| super::Playouts {
            playouts: 1,
            rng: super::Rng::new(0x5eed ^ seed),
            moves: Vec::new(),
        })
    }
}

fn sharp_hits(games: &[Position], budget: u32, sigma: arbolearn::alloc::Sigma) -> Vec<bool> {
    let config = Config {
        sigma,
        transform: Transform::Gumbel,
        ..Config::default()
    };
    hits(games, budget, config, |_| Heuristic)
}

/// Positions solved by just one setting and the two-sided sign test on those positions.
fn paired(a: &[bool], b: &[bool]) -> (usize, usize, f64) {
    assert_eq!(a.len(), b.len());
    let (mut left, mut right) = (0_usize, 0_usize);
    for (&x, &y) in a.iter().zip(b) {
        left += usize::from(x && !y);
        right += usize::from(y && !x);
    }
    // Sum the smaller binomial tail. Updating the log mass avoids overflowing binomial coefficients.
    let n = left + right;
    let mut log_mass = -(n as f64) * std::f64::consts::LN_2;
    let mut tail = log_mass.exp();
    for i in 1..=left.min(right) {
        log_mass += ((n - i + 1) as f64 / i as f64).ln();
        tail += log_mass.exp();
    }
    (left, right, (2.0 * tail).min(1.0))
}

#[test]
fn the_sign_test_counts_only_disagreements_in_move_quality() {
    let a = [true, true, true, true, true, true, true, false, false];
    let b = [true, false, false, false, false, false, false, true, false];
    let (left, right, p) = paired(&a, &b);
    assert_eq!((left, right), (6, 1));
    assert!((p - 0.125).abs() < 1e-12);
    assert_eq!(paired(&b, &a), (right, left, p));
    assert_eq!(paired(&a, &a), (0, 0, 1.0));
    let even: Vec<_> = (0..1000).map(|i| i % 2 == 0).collect();
    let odd: Vec<_> = even.iter().map(|v| !v).collect();
    assert_eq!(paired(&even, &odd), (500, 500, 1.0));
}

/// Replay the held-out comparison in `archives/research/experiments-noise.md`.
/// Keep the original spill rule even if the library defaults change.
#[test]
#[ignore = "paired transform and budget comparisons on 1000 solved Othello positions"]
fn pre_registered_rule() {
    compare_transforms(3, true);
}

/// Independent seeds are diagnostic. Report losses as well as gains without fitting the original acceptance criteria to these positions.
#[test]
#[ignore = "independent transform and budget checks on 2000 solved Othello positions"]
fn tracking_on_additional_positions() {
    for seed in [31_309, 31_327] {
        compare_transforms(seed, false);
    }
}

fn compare_transforms(seed: u64, check_original_rule: bool) {
    use arbolearn::search::Spill;

    let games = super::endgames(1000, 14, seed);
    eprintln!("endgame seed {seed}");
    for sharp in [false, true] {
        let evaluate = |transform| {
            let config = Config {
                transform,
                spill: Spill::Lateral,
                ..Config::default()
            };
            [256, 1024].map(|budget| paired_hits(&games, budget, config, sharp))
        };
        let gumbel = evaluate(Transform::Gumbel);
        let standardized = evaluate(Transform::Standardized);
        for (i, budget) in [256, 1024].into_iter().enumerate() {
            let count = |a: &[bool]| a.iter().filter(|&&hit| hit).count();
            let (left, right, p) = paired(&gumbel[i], &standardized[i]);
            eprintln!(
                "sharp={sharp} {budget} Gumbel {} Standardized {} only {left}/{right} p={p:.5e}",
                count(&gumbel[i]),
                count(&standardized[i]),
            );
            if check_original_rule && sharp {
                // Allow up to two percentage points lost on 1000 positions.
                assert!(left <= right + 20);
            }
            if check_original_rule && !sharp && budget == 1024 {
                assert!(right > left && p < 0.05);
            }
        }
        for (name, [low, high]) in [("Gumbel", &gumbel), ("Standardized", &standardized)] {
            let (left, right, p) = paired(low, high);
            eprintln!("sharp={sharp} {name} only at 256/1024 {left}/{right} p={p:.5e}");
        }
        if check_original_rule && !sharp {
            let (lost, gained, _) = paired(&standardized[0], &standardized[1]);
            assert!(gained >= lost);
        }
    }
}

/// Pair each rule with and without widening, then compare the rules at full width on the same positions.
#[test]
#[ignore = "paired measurement on 1000 solved Othello positions"]
fn widening_on_endgames() {
    use crate::adapters::Library;

    let games = super::endgames(1000, 14, crate::SEED);
    for budget in [64, 256, 1024] {
        for sharp in [false, true] {
            let kind = if sharp { "sharp" } else { "rollout" };
            let mut previous: Vec<(&str, Vec<bool>)> = Vec::new();
            for &rule in Library::ALL {
                let Library::Ours { id, interior } = rule else {
                    continue;
                };
                let play = |progressive_widening| {
                    let config = Config {
                        interior,
                        progressive_widening,
                        ..Config::default()
                    };
                    paired_hits(&games, budget, config, sharp)
                };
                let (full, wide) = (play(false), play(true));
                let count = |v: &[bool]| v.iter().filter(|&&hit| hit).count();
                let (a, b) = (count(&full), count(&wide));
                let (left, right, p) = paired(&full, &wide);
                eprintln!(
                    "{id} {kind} {budget}, optimal moves out of {} with widening off {a}, on {b}, only off {left}, only on {right}, p = {p:.5e}",
                    games.len()
                );
                for (other, results) in &previous {
                    let (x, y, p) = paired(results, &full);
                    eprintln!(
                        "full width {kind} {budget}, only {other} {x}, only {id} {y}, p = {p:.5e}"
                    );
                }
                previous.push((id, full));
            }
        }
    }
}

/// Use the comparison's saved positions when available, or solve the same games locally.
fn probe_games() -> Vec<Position> {
    match std::env::var_os("PROBE_DIR") {
        Some(dir) => {
            crate::read(std::path::Path::new(&dir), crate::ENDGAME_FILE).expect("saved endgames")
        }
        None => super::endgames(1000, 14, crate::SEED),
    }
}

/// Can the budget and the known payoff range replace empirical index constants?
/// The uncertainty penalty is a heuristic. Tree returns need not be independent.
#[test]
#[ignore = "paired measurement on solved Othello positions"]
fn confidence_on_endgames() {
    use crate::adapters::Library;
    use arbolearn::search::LowerBound;

    let games = probe_games();
    for &rule in Library::ALL {
        let Library::Ours { id, interior } = rule else {
            continue;
        };
        if interior == Interior::Tracking {
            continue;
        }
        for budget in [64, 256, 1024] {
            for sharp in [false, true] {
                let play = |interior, lower_bound| {
                    let config = Config {
                        interior,
                        lower_bound,
                        ..Config::default()
                    };
                    paired_hits(&games, budget, config, sharp)
                };
                let baseline = play(interior, None);
                let compare = |name: &str, variant: Vec<bool>| {
                    let count = |v: &[bool]| v.iter().filter(|&&hit| hit).count();
                    let (lost, gained, p) = paired(&baseline, &variant);
                    eprintln!(
                        "{id} sharp={sharp} budget={budget} {name} {}/{} vs {}/{} -{lost} +{gained} p={p:.5e}",
                        count(&baseline),
                        games.len(),
                        count(&variant),
                        games.len()
                    );
                };
                compare("fixed", play(interior, Some(LowerBound::default())));
                compare(
                    "adaptive",
                    play(interior, Some(LowerBound::adaptive(budget))),
                );
                if let Interior::Puct { .. } = interior {
                    // Half the width of the WDL return interval [-1, 1].
                    let plain = Interior::Puct {
                        c: 1.0,
                        fpu: 0.0,
                        loss: None,
                    };
                    compare("half-range", play(plain, None));
                }
            }
        }
    }
}

/// Whether a softer transform costs anything under sharp priors: the defaults at `c_scale` 0.1 and 0.03, paired per position.
#[test]
#[ignore]
fn sharp_sweep() {
    let games = probe_games();
    for budget in [256, 1024] {
        let base = sharp_hits(
            &games,
            budget,
            arbolearn::alloc::Sigma {
                c_visit: 50.0,
                c_scale: 0.1,
            },
        );
        let soft = sharp_hits(
            &games,
            budget,
            arbolearn::alloc::Sigma {
                c_visit: 50.0,
                c_scale: 0.03,
            },
        );
        let rate = |h: &[bool]| 100.0 * h.iter().filter(|&&x| x).count() as f64 / h.len() as f64;
        let (only_base, only_soft, _) = paired(&base, &soft);
        eprintln!(
            "sharp {budget}: c_scale 0.1 {:.1} %, 0.03 {:.1} %; hit only by 0.1 {only_base}, only by 0.03 {only_soft}",
            rate(&base),
            rate(&soft)
        );
    }
}
