//! Exact win, draw, or loss for each move in a small endgame, from the current player's perspective.

use super::{Move, Othello, PASS};

// A hash collision can evict an entry but cannot supply a bound for a different position.
#[derive(Clone, Copy, Default)]
struct Entry {
    own: u64,
    opp: u64,
    lo: i32,
    hi: i32,
}

/// Reuse the same bounded table of verified positions across many endgame queries. No history or absolute player identity affects the mover's minimax value.
#[derive(Default)]
pub struct Solver(Vec<Entry>);

impl Solver {
    fn prepare(&mut self, board: &Othello) {
        let empty = (board.own | board.opp).count_zeros();
        if empty >= 8 {
            // Up to 8,192 entries (192 KiB). Growing the table changes the index bits.
            let needed = 1 << (empty - 1).min(13);
            if self.0.len() < needed {
                self.0 = vec![Entry::default(); needed];
            }
        }
    }

    pub fn value(&mut self, board: &Othello) -> i32 {
        self.prepare(board);
        evaluate(&mut self.0, board)
    }

    pub fn values(&mut self, board: &Othello) -> Vec<(Move, i32)> {
        self.prepare(board);
        let mut actions = Vec::new();
        board.legal_moves(&mut actions);
        actions
            .into_iter()
            .map(|mv| {
                let mut child = *board;
                child.play(mv);
                (mv, -self.value(&child))
            })
            .collect()
    }
}

pub fn values(board: &Othello) -> Vec<(Move, i32)> {
    Solver::default().values(board)
}

#[cfg(test)]
pub fn value(board: &Othello) -> i32 {
    Solver::default().value(board)
}

fn evaluate(table: &mut [Entry], board: &Othello) -> i32 {
    let empty = (board.own | board.opp).count_zeros();
    if board.is_over() || empty == 0 {
        return score(board);
    }
    if empty == 1 {
        return last(board);
    }
    solve(table, board, board.move_mask(), empty, -1, 1)
}

fn score(board: &Othello) -> i32 {
    (board.own.count_ones() as i32 - board.opp.count_ones() as i32).signum()
}

// The last empty square can go to either side or stay empty after two passes.
#[inline]
fn last(p: &Othello) -> i32 {
    let square = (!(p.own | p.opp)).trailing_zeros() as Move;
    let margin = p.own.count_ones() as i32 - 32;
    let flips = p.flips(square);
    if flips != 0 {
        return (margin + 1 + flips.count_ones() as i32).signum();
    }
    if margin < 0 {
        return -1;
    }
    if p.passes != 0 {
        return 1;
    }
    let mut other = *p;
    other.play(PASS);
    let lost = other.flips(square);
    if lost == 0 {
        1
    } else {
        (margin - lost.count_ones() as i32).signum()
    }
}

fn solve(table: &mut [Entry], p: &Othello, moves: u64, empty: u32, alpha: i32, beta: i32) -> i32 {
    if moves == 0 {
        if p.passes != 0 {
            return score(p);
        }
        let mut next = *p;
        next.play(PASS);
        return -solve(table, &next, next.move_mask(), empty, -beta, -alpha);
    }
    if empty < 4 || table.is_empty() {
        return visit(table, p, moves, empty, alpha, beta);
    }

    // A legal placement clears any previous pass. Both planes are relative to the mover, so neither the pass count nor the absolute color affects this value.
    let hash =
        p.own.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ p.opp.wrapping_mul(0xd1b5_4a32_d192_ed03);
    let at = (hash >> (64 - table.len().trailing_zeros())) as usize;
    let entry = table[at];
    let (lo, hi) = if (entry.own, entry.opp) == (p.own, p.opp) {
        (entry.lo, entry.hi)
    } else {
        (-1, 1)
    };
    if lo == hi || lo >= beta {
        return lo;
    }
    if hi <= alpha {
        return hi;
    }
    let alpha = alpha.max(lo);
    let beta = beta.min(hi);
    let v = visit(table, p, moves, empty, alpha, beta);
    // A cutoff proves only one side. Keep the opposite bound from the lookup even if a deeper visit replaced this slot.
    table[at] = Entry {
        own: p.own,
        opp: p.opp,
        lo: if v > alpha { v } else { lo },
        hi: if v < beta { v } else { hi },
    };
    v
}

#[inline]
fn visit(
    table: &mut [Entry],
    p: &Othello,
    mut moves: u64,
    empty: u32,
    mut alpha: i32,
    beta: i32,
) -> i32 {
    if (6..=16).contains(&empty) && !moves.is_power_of_two() {
        return ordered(table, p, moves, empty, alpha, beta);
    }
    let mut best = -1;
    while moves != 0 {
        let mut child = *p;
        child.play(moves.trailing_zeros() as Move);
        moves &= moves - 1;
        let v = if empty == 2 {
            -last(&child)
        } else {
            -solve(table, &child, child.move_mask(), empty - 1, -beta, -alpha)
        };
        best = best.max(v);
        if best >= beta {
            break;
        }
        alpha = alpha.max(best);
    }
    best
}

#[derive(Clone, Copy)]
struct Child {
    board: Othello,
    replies: u64,
    count: u32,
}

// The caller limits this optimization to at most sixteen empty squares. Other depths iterate the entire legal mask directly.
fn ordered(
    table: &mut [Entry],
    p: &Othello,
    mut moves: u64,
    empty: u32,
    mut alpha: i32,
    beta: i32,
) -> i32 {
    let mut children = [Child {
        board: *p,
        replies: 0,
        count: 0,
    }; 16];
    let mut n = 0;
    while moves != 0 {
        let mut board = *p;
        board.play(moves.trailing_zeros() as Move);
        moves &= moves - 1;
        let replies = board.move_mask();
        // Prefer fewer replies, counting a corner twice.
        const CORNERS: u64 = 0x8100_0000_0000_0081;
        let count = replies.count_ones() + (replies & CORNERS).count_ones();
        let mut i = n;
        while i > 0 && children[i - 1].count > count {
            children[i] = children[i - 1];
            i -= 1;
        }
        children[i] = Child {
            board,
            replies,
            count,
        };
        n += 1;
    }
    let mut best = -1;
    for c in &children[..n] {
        best = best.max(-solve(table, &c.board, c.replies, empty - 1, -beta, -alpha));
        if best >= beta {
            break;
        }
        alpha = alpha.max(best);
    }
    best
}

#[cfg(test)]
#[path = "solver_tests.rs"]
mod tests;
