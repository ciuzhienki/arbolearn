//! The positions of the comparison, as move sequences from the start so that every library replays the same ones: endgames whose moves an exact solver separates, as in the endgame experiments of the library (`src/_testing/endgame.rs`), and midgames for speed and memory.

use crate::othello::{Move, Othello, solver};
use arbolearn::rng::Rng;
use serde::{Deserialize, Serialize};

/// A position by its moves from the start, with the exact value of each legal move for the player to move when it is an endgame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Position {
    pub moves: Vec<Move>,
    pub values: Vec<(Move, i32)>,
}

impl Position {
    pub fn state(&self) -> Othello {
        Othello::after(&self.moves)
    }

    /// Whether `mv` is one of the optimal moves.
    pub fn optimal(&self, mv: Move) -> bool {
        let best = self.values.iter().map(|&(_, v)| v).max();
        self.values.iter().any(|&(m, v)| m == mv && Some(v) == best)
    }
}

/// Random play from the start down to `empties` empty squares, with the moves played; `None` when the game ends first or the position has fewer than two moves.
pub(crate) fn random_line(index: u64, empties: u32, seed: u64) -> Option<(Othello, Vec<Move>)> {
    let mut rng = Rng::new(seed.wrapping_mul(0x9e37_79b9).wrapping_add(index));
    let mut line = Vec::with_capacity(64_u32.saturating_sub(empties) as usize);
    let mut p = Othello::new();
    while !p.is_over() && 64 - (p.own() | p.opp()).count_ones() > empties {
        let pick = p.pick(rng.next_u64())?;
        p.play(pick);
        line.push(pick);
    }
    (!p.is_over() && p.move_mask().count_ones() >= 2).then_some((p, line))
}

fn endgame(index: u64, empties: u32, seed: u64, distinct: bool) -> Option<Position> {
    let (p, moves) = random_line(index, empties, seed)?;
    let values = solver::Solver::new().values(&p);
    let best = values.iter().map(|&(_, v)| v).max();
    (!distinct || !values.iter().all(|&(_, v)| Some(v) == best))
        .then_some(Position { moves, values })
}

/// The first `count` positions whose legal actions differ in exact value.
pub fn endgames(count: usize, empties: u32, seed: u64) -> Vec<Position> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    endgames_with_threads(count, empties, seed, threads)
}

/// Claim consecutive indices dynamically. Once enough solutions exist, finish every claimed candidate so slow, early positions keep their place in the sample.
pub fn endgames_with_threads(
    count: usize,
    empties: u32,
    seed: u64,
    threads: usize,
) -> Vec<Position> {
    solved(count, empties, seed, threads, true)
}

/// Preserve forced wins, draws, and losses. Filtering on the difference between actions would make a losing label impossible at a training root.
pub fn value_roots(count: usize, empties: u32, seed: u64) -> Vec<Position> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    solved(count, empties, seed, threads, false)
}

fn solved(count: usize, empties: u32, seed: u64, threads: usize, distinct: bool) -> Vec<Position> {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

    let workers = threads.min(count);
    if workers <= 1 {
        return (0..)
            .filter_map(|i| endgame(i, empties, seed, distinct))
            .take(count)
            .collect();
    }

    let next = AtomicU64::new(0);
    let found = AtomicUsize::new(0);
    let work = || {
        let mut local = Vec::new();
        while found.load(Relaxed) < count {
            let i = next.fetch_add(1, Relaxed);
            if let Some(position) = endgame(i, empties, seed, distinct) {
                local.push((i, position));
                found.fetch_add(1, Relaxed);
            }
        }
        local
    };
    let mut solutions = std::thread::scope(|scope| {
        // The calling thread participates. Joining publishes each worker's private results.
        let handles: Vec<_> = (1..workers).map(|_| scope.spawn(work)).collect();
        let mut solutions = work();
        for handle in handles {
            solutions.extend(handle.join().expect("a solver thread panicked"));
        }
        solutions
    });
    solutions.sort_unstable_by_key(|(i, _)| *i);
    solutions
        .into_iter()
        .take(count)
        .map(|(_, position)| position)
        .collect()
}

/// `count` positions of random play with `empties` empty squares, without values.
pub fn midgames(count: usize, empties: u32, seed: u64) -> Vec<Position> {
    (0..)
        .filter_map(|i| random_line(i, empties, seed))
        .take(count)
        .map(|(_, moves)| Position {
            moves,
            values: Vec::new(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_sampling_keeps_the_same_first_successful_indices() {
        for seed in [0, 2026, u64::MAX] {
            for count in [0, 1, 17, 64] {
                let expected = endgames_with_threads(count, 6, seed, 1);
                for workers in [2, 3, 8] {
                    assert_eq!(endgames_with_threads(count, 6, seed, workers), expected);
                }
            }
        }
    }

    #[test]
    fn value_roots_keep_the_original_order_before_filtering_on_the_solution() {
        let all = value_roots(64, 6, 113);
        let filtered = endgames(64, 6, 113);
        let discriminating: Vec<_> = all
            .iter()
            .filter(|p| p.values.iter().any(|&(a, _)| !p.optimal(a)))
            .collect();
        assert!(all.iter().any(|p| p.values.iter().all(|&(_, v)| v < 0)));
        assert!(!discriminating.is_empty());
        assert!(
            discriminating
                .into_iter()
                .zip(&filtered)
                .all(|(a, b)| a == b)
        );
        assert_eq!(all, solved(64, 6, 113, 1, false));
    }

    #[test]
    fn endgames_replay_and_separate_their_moves() {
        for e in endgames(10, 10, 7) {
            let p = e.state();
            assert_eq!(64 - (p.own() | p.opp()).count_ones(), 10);
            assert_eq!(
                solver::Solver::new().value(&p),
                e.values.iter().map(|&(_, v)| v).max().unwrap_or(-2)
            );
            assert!(e.values.iter().any(|&(m, _)| !e.optimal(m)));
        }
    }
}
