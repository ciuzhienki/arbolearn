//! Othello as one recurrent model for CPU and CUDA. Keep the two bitboards relative to the mover, and all values relative to Black and White.

use super::board::Othello;
use arbolearn_device::{
    Prediction, Request, TypedDynamics,
    rollout::{self, stream},
};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

pub(super) struct Model;

#[path = "../../../bench/compare/src/othello/bitboard.rs"]
mod bitboard;
use bitboard::{moves, play};

#[cfg_attr(feature = "cuda", cube)]
fn select_square(mask: u64, seed: u32) -> (u64, u32) {
    let (rank, state) = rollout::index(seed, mask.count_ones());
    (square(mask, rank as u64), state)
}

// Compact slots enumerate legal placements in ascending order. Zero represents a pass on a board with no placement.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn square(mask: u64, rank: u64) -> u64 {
    let mut remaining = rank;
    let mut bits = mask;
    while remaining != 0 && bits != 0 {
        bits &= bits - 1u64;
        remaining -= 1u64;
    }
    if bits == 0 {
        0u64
    } else {
        bits & !(bits - 1u64)
    }
}

// Pgx also ends the game immediately on a full board or elimination.
#[cfg_attr(feature = "cuda", cube)]
fn terminal(own: u64, opp: u64, passes: usize, pgx: bool) -> bool {
    passes >= 2 || (pgx && (own == 0 || opp == 0 || (own | opp) == u64::MAX))
}

#[cfg_attr(feature = "cuda", cube)]
fn evaluate(
    own: u64,
    opp: u64,
    mover: usize,
    passes: usize,
    rollout: bool,
    seed: u32,
    pgx: bool,
) -> f64 {
    let mut us = own;
    let mut them = opp;
    let mut player = mover;
    let mut skips = passes;
    let mut stream = seed;
    let mut done = terminal(us, them, skips, pgx);
    if rollout {
        while !done {
            let mask = moves(us, them);
            let mut stone = 0u64;
            if mask == 0 {
                skips += 1;
            } else {
                let (chosen, next) = select_square(mask, stream);
                stream = next;
                stone = chosen;
                skips = 0;
            }
            let (a, b) = play(stone, us, them);
            us = a;
            them = b;
            player = 1usize - player;
            done = terminal(us, them, skips, pgx);
        }
    }
    let mut score = 0.0_f64;
    if done {
        let a = us.count_ones();
        let b = them.count_ones();
        if a != b {
            score = if (a > b) == (player == 0) { 1.0 } else { -1.0 };
        }
    }
    score
}

// Carry both bitboards directly. The low tag bit is the mover and the remaining bits are the number of consecutive passes.
#[allow(clippy::indexing_slicing)]
#[cfg_attr(feature = "cuda", cube)]
fn store(board: &mut [u64], own: u64, opp: u64, player: usize, passes: usize) {
    board[0] = own;
    board[1] = opp;
    board[2] = (2 * passes + player) as u64;
}

#[cfg_attr(feature = "cuda", cube)]
impl TypedDynamics<u64> for Model {
    #[allow(clippy::indexing_slicing)]
    fn predict(
        request: Request,
        parameters: &[u64],
        parent: &[u64],
        child: &mut [u64],
        _reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        let own = parent[0];
        let opp = parent[1];
        let tag = parent[2] as usize;
        let player = 1usize - tag % 2;
        let compact = priors.len() < 65;
        let stone = if compact {
            square(moves(own, opp), request.action as u64)
        } else if request.action == 64 {
            0u64
        } else {
            1u64 << (request.action as u64)
        };
        let passes = if stone == 0 { tag / 2 + 1 } else { 0usize };
        let (us, them) = play(stone, own, opp);
        store(child, us, them, player, passes);
        let pgx = parameters[1] != 0u64;
        if !terminal(us, them, passes, pgx) {
            let mask = moves(us, them);
            if compact {
                let mut slots = (mask.count_ones() as usize).max(1usize);
                while slots != 0 {
                    slots -= 1;
                    priors[slots] = 1.0;
                }
            } else if mask == 0 {
                priors[64] = 1.0;
            } else {
                let mut bits = mask;
                while bits != 0 {
                    priors[bits.trailing_zeros() as usize] = 1.0;
                    bits &= bits - 1u64;
                }
            }
        }
        let seed = stream(request.rollout_seed, request.row, request.visit);
        let v = evaluate(us, them, player, passes, parameters[0] != 0u64, seed, pgx);
        value[0] = v;
        value[1] = -v;
        (player, 1.0)
    }
}

pub(super) fn predict(
    board: Othello,
    row: usize,
    seed: u32,
    rollout: bool,
    pgx: bool,
    width: usize,
) -> Prediction<Vec<u64>> {
    let (own, opp) = (board.own(), board.opp());
    let (to_move, passes) = (board.to_move(), board.passes());
    let player = usize::from(to_move);
    let mut state = vec![0; 3];
    store(&mut state, own, opp, player, passes.into());
    let v = evaluate(
        own,
        opp,
        player,
        passes.into(),
        rollout,
        stream(seed, row, u32::MAX),
        pgx,
    );
    let mask = moves(own, opp);
    let done = terminal(own, opp, passes.into(), pgx);
    let legal = (mask.count_ones() as usize).max(1);
    let priors = (0..width)
        .map(|i| {
            let on = if width < 65 {
                i < legal
            } else if i == 64 {
                mask == 0
            } else {
                mask & (1u64 << i) != 0
            };
            (on && !done).then_some(1.)
        })
        .collect();
    Prediction {
        state,
        player,
        chance: false,
        value: vec![v, -v],
        priors,
    }
}

#[cfg(test)]
#[path = "checks.rs"]
mod checks;
