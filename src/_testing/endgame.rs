//! Othello endgames for the accuracy experiments of the second stage: an exact solver, positions whose moves it separates, and two evaluators with real signal. See `docs/verification.md`, endgame accuracy.

use super::othello::{Move, Othello, PASS};
use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, ZeroSum};
use crate::rng::Rng;

/// The exact value of `p` for the player to move: 1 for a win, 0 for a draw, -1 for a loss, by alpha-beta search within `(alpha, beta)`.
pub fn solve(p: &Othello, alpha: i32, beta: i32) -> i32 {
    solve_for::<false>(p, alpha, beta)
}

fn solve_for<const SCORE: bool>(p: &Othello, alpha: i32, beta: i32) -> i32 {
    if p.is_over() {
        let margin = p.own.count_ones() as i32 - p.opp.count_ones() as i32;
        return if SCORE { margin } else { margin.signum() };
    }
    let mut mask = p.move_mask();
    if mask == 0 {
        let mut child = *p;
        child.play(PASS);
        return -solve_for::<SCORE>(&child, -beta, -alpha);
    }
    let children = std::iter::from_fn(|| {
        if mask == 0 {
            return None;
        }
        let mut child = *p;
        child.play(mask.trailing_zeros() as Move);
        mask &= mask - 1;
        Some(child)
    });
    // Try the children with fewest replies first. Near the end, visit only as many children as the window requires.
    if (p.own | p.opp).count_ones() < 56 {
        let mut ordered: Vec<_> = children.map(|c| (c.move_mask().count_ones(), c)).collect();
        ordered.sort_by_key(|&(n, _)| n);
        return best_child::<SCORE>(ordered.into_iter().map(|(_, child)| child), alpha, beta);
    }
    best_child::<SCORE>(children, alpha, beta)
}

fn best_child<const SCORE: bool>(
    children: impl Iterator<Item = Othello>,
    mut alpha: i32,
    beta: i32,
) -> i32 {
    let mut best = if SCORE { -64 } else { -1 };
    for child in children {
        let value = -solve_for::<SCORE>(&child, -beta, -alpha);
        if value > best {
            best = value;
            alpha = alpha.max(value);
            if alpha >= beta {
                break;
            }
        }
    }
    best
}

/// A position with the exact value of each of its moves, for the player to move.
#[derive(Clone, Debug)]
pub struct Endgame {
    pub position: Othello,
    pub moves: Vec<(Move, i32)>,
}

impl Endgame {
    /// Whether `mv` is one of the optimal moves.
    pub fn optimal(&self, mv: Move) -> bool {
        let best = self.moves.iter().map(|&(_, v)| v).max();
        self.moves.iter().any(|&(m, v)| m == mv && Some(v) == best)
    }
}

/// The candidate of index `index`: random play from the start down to `empties` empty squares, kept when its moves differ in exact value.
fn candidate<const SCORE: bool>(index: u64, empties: u32, seed: u64) -> Option<Endgame> {
    labelled::<SCORE>(sampled_position(index, empties, seed)?)
}

/// Sample a decision from uniform play without consulting the solver.
pub(crate) fn sampled_position(index: u64, empties: u32, seed: u64) -> Option<Othello> {
    let mut rng = Rng::new(seed.wrapping_mul(0x9e37_79b9).wrapping_add(index));
    let mut moves = Vec::new();
    let mut p = Othello::new();
    while !p.is_over() && 64 - (p.own | p.opp).count_ones() > empties {
        moves.clear();
        p.legal_moves(&mut moves);
        let pick = (rng.next_u64() % moves.len() as u64) as usize;
        p.play(moves[pick]);
    }
    (!p.is_over() && p.move_mask().count_ones() >= 2).then_some(p)
}

/// Label every legal move, keeping decisions whose moves the solver separates.
pub(crate) fn labelled<const SCORE: bool>(p: Othello) -> Option<Endgame> {
    if p.is_over() || p.move_mask().count_ones() < 2 {
        return None;
    }
    let mut moves = Vec::new();
    p.legal_moves(&mut moves);
    let values: Vec<(Move, i32)> = moves
        .iter()
        .map(|&m| {
            let mut child = p;
            child.play(m);
            let bound = if SCORE { 64 } else { 1 };
            (m, -solve_for::<SCORE>(&child, -bound, bound))
        })
        .collect();
    let best = values.iter().map(|&(_, v)| v).max();
    (!values.iter().all(|&(_, v)| Some(v) == best)).then_some(Endgame {
        position: p,
        moves: values,
    })
}

/// Generates `count` positions with `empties` empty squares, the first candidates in index order that qualify, solving them on every core.
pub fn positions(count: usize, empties: u32, seed: u64) -> Vec<Endgame> {
    positions_for::<false>(count, empties, seed)
}

pub fn positions_for<const SCORE: bool>(count: usize, empties: u32, seed: u64) -> Vec<Endgame> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
    let mut out = Vec::new();
    let mut next = 0_u64;
    while out.len() < count {
        let batch = threads * 8;
        let found: Vec<Option<Endgame>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    scope.spawn(move || {
                        (0..batch)
                            .filter(|i| i % threads == t)
                            .map(|i| (i, candidate::<SCORE>(next + i, empties, seed)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            let mut all: Vec<(u64, Option<Endgame>)> = handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect();
            all.sort_by_key(|&(i, _)| i);
            all.into_iter().map(|(_, e)| e).collect()
        });
        out.extend(found.into_iter().flatten());
        next += batch;
    }
    out.truncate(count);
    out
}

/// The utility for Black of a value for the player to move in `p`.
fn for_black(p: &Othello, value: f64) -> f64 {
    if p.to_move == 0 { value } else { -value }
}

/// Values a state by the mean outcome of random playouts, with uniform priors.
pub struct Rollouts {
    pub rng: Rng,
    pub playouts: u32,
}

impl Evaluator<Othello> for Rollouts {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        let mut moves = Vec::new();
        for &state in batch {
            let mut total = 0.0;
            for _ in 0..self.playouts {
                let mut p = *state;
                while !p.is_over() {
                    moves.clear();
                    p.legal_moves(&mut moves);
                    let pick = (self.rng.next_u64() % moves.len() as u64) as usize;
                    p.play(moves[pick]);
                }
                total += f64::from(p.black_lead().signum());
            }
            moves.clear();
            state.legal_actions(&mut moves);
            let n = moves.len().max(1) as f32;
            out.push(Evaluated {
                value: ZeroSum(total / f64::from(self.playouts.max(1))),
                actions: moves.clone(),
                priors: vec![1.0 / n; moves.len()],
            });
        }
    }
}

/// A static score for the player to move: mobility, corners, and discs.
fn score(p: &Othello) -> f64 {
    const CORNERS: u64 = 0x8100_0000_0000_0081;
    let mut swapped = *p;
    std::mem::swap(&mut swapped.own, &mut swapped.opp);
    let mobility =
        f64::from(p.move_mask().count_ones()) - f64::from(swapped.move_mask().count_ones());
    let corners =
        f64::from((p.own & CORNERS).count_ones()) - f64::from((p.opp & CORNERS).count_ones());
    let discs = f64::from(p.own.count_ones()) - f64::from(p.opp.count_ones());
    0.1 * mobility + 0.5 * corners + 0.02 * discs
}

/// Values a state by a squashed static score, with priors from a softmax over the scores of its children, sharp by design.
pub struct Heuristic;

impl Evaluator<Othello> for Heuristic {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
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
                value: ZeroSum(for_black(state, score(state).tanh())),
                actions: moves.clone(),
                priors: weights.iter().map(|w| (w / z) as f32).collect(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_solver_agrees_with_full_minimax_on_small_endgames() {
        fn minimax<const SCORE: bool>(p: &Othello) -> i32 {
            if p.is_over() {
                let d = p.own.count_ones() as i32 - p.opp.count_ones() as i32;
                return if SCORE { d } else { d.signum() };
            }
            let mut moves = Vec::new();
            p.legal_moves(&mut moves);
            moves
                .iter()
                .map(|&m| {
                    let mut c = *p;
                    c.play(m);
                    -minimax::<SCORE>(&c)
                })
                .max()
                .unwrap_or(0)
        }
        // An all-losing subtree may still have several distinct negative margins.
        let mut deep_loss = false;
        for e in positions(20, 8, 3) {
            assert_eq!(solve(&e.position, -1, 1), minimax::<false>(&e.position));
            for &(m, v) in &e.moves {
                let mut c = e.position;
                c.play(m);
                assert_eq!(v, -minimax::<false>(&c));
                let margin = minimax::<true>(&c);
                deep_loss |= margin < -1;
                assert_eq!(solve_for::<true>(&c, -64, 64), margin);
            }
        }
        assert!(deep_loss);
    }
}
