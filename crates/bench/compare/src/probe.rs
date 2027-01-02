//! Checks of the setting of this library in the comparison, not part of it: whether the Gumbel noise in the played action or the bounds explain its endgame rate, and whether the snapshot still reproduces the endgame experiments of the second stage.

mod board;
mod sharp;

use crate::othello::{Move, Othello};
use crate::positions::{Position, endgames};
use arbolearn::driver::{Evaluated, Evaluator, single};
use arbolearn::game::{Game, Player, ZeroSum};
use arbolearn::rng::Rng;
use arbolearn::search::{Config, Interior, Noise, RootPolicy, Search, Spec, Transform};

/// Othello without a declared utility range, so without bounds.
#[derive(Clone, Copy)]
struct NoBounds(Othello);

impl Game for NoBounds {
    type Action = Move;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.0.to_move()
    }

    fn legal_actions(&self, out: &mut Vec<Move>) {
        self.0.legal_moves(out);
    }

    fn play(&mut self, action: Move) {
        self.0.play(action);
    }

    fn key(&self) -> Option<u128> {
        Game::key(&self.0)
    }

    fn outcome(&self) -> Option<ZeroSum> {
        Game::outcome(&self.0)
    }
}

struct Playouts {
    playouts: u32,
    rng: Rng,
    moves: Vec<Move>,
}

impl Playouts {
    fn value(&mut self, state: &Othello) -> (f64, Vec<f32>) {
        let mut total = 0.0;
        for _ in 0..self.playouts {
            total += f64::from(state.rollout(&mut self.rng));
        }
        self.moves.clear();
        state.legal_moves(&mut self.moves);
        let n = self.moves.len().max(1) as f32;
        (
            total / f64::from(self.playouts),
            vec![1.0 / n; self.moves.len()],
        )
    }
}

impl Evaluator<Othello> for Playouts {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        for &s in batch {
            let (v, priors) = self.value(s);
            out.push(Evaluated {
                value: ZeroSum(v),
                actions: self.moves.clone(),
                priors,
            });
        }
    }
}

impl Evaluator<NoBounds> for Playouts {
    fn evaluate(&mut self, batch: &[&NoBounds], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        for &s in batch {
            let (v, priors) = self.value(&s.0);
            out.push(Evaluated {
                value: ZeroSum(v),
                actions: self.moves.clone(),
                priors,
            });
        }
    }
}

/// The rate of optimal moves, in percent, of sequential halving with the given noise, bounds, and playouts per leaf.
fn rate(games: &[Position], budget: u32, noise: Noise, bounds: bool, playouts: u32) -> f64 {
    rate_with(games, budget, noise, bounds, playouts, false)
}

/// The rate of optimal moves, in percent, of the defaults or of the PUCT baseline, on every core but four; each search takes the index of its position as its seed, so the rate does not depend on the threads.
fn rate_with(
    games: &[Position],
    budget: u32,
    noise: Noise,
    bounds: bool,
    playouts: u32,
    puct: bool,
) -> f64 {
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .saturating_sub(4)
        .max(1);
    let hits: usize = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    games
                        .iter()
                        .enumerate()
                        .skip(t)
                        .step_by(threads)
                        .filter(|(i, e)| {
                            e.optimal(search(e, *i as u64, budget, noise, bounds, playouts, puct))
                        })
                        .count()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a probe thread panicked"))
            .sum()
    });
    100.0 * hits as f64 / games.len() as f64
}

/// The move that one search plays in `e`.
fn search(
    e: &Position,
    seed: u64,
    budget: u32,
    noise: Noise,
    bounds: bool,
    playouts: u32,
    puct: bool,
) -> Move {
    let interior = if puct {
        Interior::Puct {
            c: 1.25,
            fpu: 0.2,
            loss: None,
        }
    } else {
        Interior::Tracking
    };
    let config = Config {
        seed,
        interior,
        transform: Transform::Gumbel,
        ..Config::default()
    };
    let mut spec = Spec {
        noise,
        ..Spec::halving(budget)
    };
    if puct {
        spec.root = RootPolicy::Interior;
    }
    let mut ev = Playouts {
        playouts,
        rng: Rng::new(0x5eed ^ seed),
        moves: Vec::new(),
    };
    let played = if bounds {
        let mut s = Search::new(e.state(), config);
        s.begin(spec).expect("a fresh search");
        single(&mut s, &mut ev, 1, || false).expect("protocol");
        s.outcome().played_action()
    } else {
        let mut s = Search::new(NoBounds(e.state()), config);
        s.begin(spec).expect("a fresh search");
        single(&mut s, &mut ev, 1, || false).expect("protocol");
        s.outcome().played_action()
    };
    played.expect("a played action")
}

/// The endgame experiment of the second stage at one visit per step: its 400 positions of seed 1, four playouts, Gumbel draws, no bounds. It measured 67.2, 71.2, and 77.0 %.
#[test]
#[ignore]
fn stage_two_reproduces() {
    let games = endgames(400, 14, 1);
    for budget in [64, 256, 1024] {
        eprintln!(
            "stage 2 at {budget}: {:.1} %",
            rate(&games, budget, Noise::Drawn, false, 4)
        );
    }
}

/// The comparison setting with each of noise and bounds switched, on the positions of the comparison.
#[test]
#[ignore]
fn noise_and_bounds() {
    let dir = std::path::PathBuf::from(std::env::var("PROBE_DIR").expect("PROBE_DIR"));
    let games: Vec<Position> = serde_json::from_str(
        &std::fs::read_to_string(dir.join("endgames-14.json")).expect("positions"),
    )
    .expect("json");
    for budget in [256, 1024] {
        for (noise, bounds) in [
            (Noise::Drawn, true),
            (Noise::Zero, true),
            (Noise::Drawn, false),
            (Noise::Zero, false),
        ] {
            eprintln!(
                "{budget} {noise:?} bounds {bounds}: {:.1} %",
                rate(&games, budget, noise, bounds, 1)
            );
        }
    }
}

/// The comparison setting with four playouts per leaf instead of one, which shows how much the noise of the values costs.
#[test]
#[ignore]
fn four_playouts() {
    let dir = std::path::PathBuf::from(std::env::var("PROBE_DIR").expect("PROBE_DIR"));
    let games: Vec<Position> = serde_json::from_str(
        &std::fs::read_to_string(dir.join("endgames-14.json")).expect("positions"),
    )
    .expect("json");
    for budget in [256, 1024] {
        for noise in [Noise::Drawn, Noise::Zero] {
            eprintln!(
                "{budget} {noise:?} four playouts: {:.1} %",
                rate(&games, budget, noise, true, 4)
            );
        }
    }
}

/// The PUCT baseline with one and with four playouts per leaf, to compare with the defaults under the same change.
#[test]
#[ignore]
fn puct_playouts() {
    let dir = std::path::PathBuf::from(std::env::var("PROBE_DIR").expect("PROBE_DIR"));
    let games: Vec<Position> = serde_json::from_str(
        &std::fs::read_to_string(dir.join("endgames-14.json")).expect("positions"),
    )
    .expect("json");
    for budget in [256, 1024] {
        for playouts in [1, 4] {
            eprintln!(
                "{budget} PUCT {playouts} playouts: {:.1} %",
                rate_with(&games, budget, Noise::Zero, true, playouts, true)
            );
        }
    }
}

/// One search of the defaults with a given transform, and what it shows of the mechanism: whether it plays an optimal move, the plies of its playouts, the number of playouts, and the entropy of the improved policy at the root.
fn diagnose(
    e: &Position,
    seed: u64,
    budget: u32,
    sigma: arbolearn::alloc::Sigma,
) -> (bool, u64, u64, f64) {
    let config = Config {
        seed,
        sigma,
        transform: Transform::Gumbel,
        ..Config::default()
    };
    let spec = Spec {
        noise: Noise::Zero,
        ..Spec::halving(budget)
    };
    let mut ev = Counting {
        rng: Rng::new(0x5eed ^ seed),
        moves: Vec::new(),
        plies: 0,
        playouts: 0,
    };
    let mut s = Search::new(e.state(), config);
    s.begin(spec).expect("a fresh search");
    single(&mut s, &mut ev, 1, || false).expect("protocol");
    let o = s.outcome();
    let entropy: f64 = o
        .improved_policy()
        .iter()
        .map(|&(_, p)| if p > 0.0 { -p * p.ln() } else { 0.0 })
        .sum();
    (
        e.optimal(o.played_action().expect("a played action")),
        ev.plies,
        ev.playouts,
        entropy,
    )
}

/// Single playouts that count their plies.
struct Counting {
    rng: Rng,
    moves: Vec<Move>,
    plies: u64,
    playouts: u64,
}

impl Evaluator<Othello> for Counting {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        for &s in batch {
            let mut p = *s;
            while !p.is_over() {
                p.play(p.pick(self.rng.next_u64()).unwrap());
                self.plies += 1;
            }
            self.playouts += 1;
            self.moves.clear();
            s.legal_moves(&mut self.moves);
            let n = self.moves.len().max(1) as f32;
            out.push(Evaluated {
                value: ZeroSum(f64::from(p.black_lead().signum())),
                actions: self.moves.clone(),
                priors: vec![1.0 / n; self.moves.len()],
            });
        }
    }
}

/// Hits per position for one transform and budget, on every core but four.
fn sweep_one(
    games: &[Position],
    budget: u32,
    sigma: arbolearn::alloc::Sigma,
) -> Vec<(bool, u64, u64, f64)> {
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .saturating_sub(4)
        .max(1);
    let mut all: Vec<(usize, (bool, u64, u64, f64))> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    games
                        .iter()
                        .enumerate()
                        .skip(t)
                        .step_by(threads)
                        .map(|(i, e)| (i, diagnose(e, i as u64, budget, sigma)))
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
    all.into_iter().map(|(_, r)| r).collect()
}

/// The mechanism behind the plateau of the defaults: paired hits at 256 and 1024 visits, and how the rate, the depth of the leaves, and the entropy of the root policy move with the strength of the transform. A diagnosis, not a tuning: the constants stay.
#[test]
#[ignore]
fn sigma_sweep() {
    let dir = std::path::PathBuf::from(std::env::var("PROBE_DIR").expect("PROBE_DIR"));
    let games: Vec<Position> = serde_json::from_str(
        &std::fs::read_to_string(dir.join("endgames-14.json")).expect("positions"),
    )
    .expect("json");
    for c_scale in [0.1, 0.03, 0.01, 0.003] {
        let sigma = arbolearn::alloc::Sigma {
            c_visit: 50.0,
            c_scale,
        };
        let low = sweep_one(&games, 256, sigma);
        let high = sweep_one(&games, 1024, sigma);
        let (only_low, only_high) = low.iter().zip(&high).fold((0, 0), |(a, b), (l, h)| {
            (a + usize::from(l.0 && !h.0), b + usize::from(h.0 && !l.0))
        });
        for (budget, r) in [(256, &low), (1024, &high)] {
            let n = r.len() as f64;
            let rate = 100.0 * r.iter().filter(|x| x.0).count() as f64 / n;
            let plies = r.iter().map(|x| x.1).sum::<u64>() as f64
                / r.iter().map(|x| x.2).sum::<u64>().max(1) as f64;
            let entropy = r.iter().map(|x| x.3).sum::<f64>() / n;
            eprintln!(
                "c_scale {c_scale} budget {budget}: {rate:.1} %, {plies:.1} plies per playout, root entropy {entropy:.2}"
            );
        }
        eprintln!("c_scale {c_scale}: hit only at 256 {only_low}, only at 1024 {only_high}");
    }
}
