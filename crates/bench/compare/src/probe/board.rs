//! Repeatable costs of the board operations and the searches that use them.

use crate::adapters::{Eval, Library};
use crate::othello::{Move, Othello};
use arbolearn::game::Game;
use arbolearn::rng::Rng;
use arbolearn::search::Interior;
use std::{hint::black_box, time::Instant};

const COUNT: usize = 8192;

struct Sample {
    states: Vec<(Othello, Move)>,
    early: Vec<Othello>,
    late: Vec<Othello>,
}

fn sample(rng: &mut Rng) -> Sample {
    let mut states = Vec::with_capacity(COUNT + 128);
    let mut moves = Vec::new();
    let mut early = Vec::new();
    let mut late = Vec::new();
    // Finish the last game to fix the starting random stream for the rollout check.
    while states.len() < COUNT {
        let mut p = Othello::new();
        while !p.is_over() {
            moves.clear();
            p.legal_moves(&mut moves);
            let action = moves[(rng.next_u64() % moves.len() as u64) as usize];
            if moves.len() > 1 {
                match (p.own() | p.opp()).count_zeros() {
                    44 => early.push(p),
                    11 => late.push(p),
                    _ => {}
                }
            }
            states.push((p, action));
            p.play(action);
        }
    }
    assert!(early.len() >= 64 && late.len() >= 64);
    Sample {
        states,
        early,
        late,
    }
}

fn measure(name: &str, n: usize, mut f: impl FnMut(usize) -> u64) {
    let start = Instant::now();
    let mut signature = 17_u64;
    for i in 0..n {
        signature = signature.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(9) ^ f(i);
    }
    let ns = start.elapsed().as_nanos();
    println!("{name:<20} {n:>8} {ns:>12} {signature:>20}");
}

#[test]
#[ignore = "run on one idle core with --release --nocapture"]
fn cost_of_board_and_search() {
    let mut rng = Rng::new(2031);
    let Sample {
        states,
        early,
        late,
    } = sample(&mut rng);
    let n = COUNT * 63;
    let mut moves = Vec::new();
    println!(
        "{:<20} {:>8} {:>12} {:>20}",
        "case", "calls", "total ns", "signature"
    );
    measure("mask", n, |i| black_box(&states[i % COUNT].0).move_mask());
    measure("list", n, |i| {
        moves.clear();
        black_box(&states[i % COUNT].0).legal_moves(&mut moves);
        black_box(&moves)
            .iter()
            .fold(0_u64, |v, &m| v.rotate_left(6) ^ u64::from(m))
    });
    measure("play", n, |i| {
        let (mut p, mv) = black_box(states[i % COUNT]);
        p.play(mv);
        black_box(p).own()
            ^ p.opp().rotate_left(17)
            ^ u64::from(p.to_move())
            ^ u64::from(p.passes())
    });
    measure("key", 3 * n, |i| {
        // Key encodings can change. Consume each result without including it in a cross-version signature.
        black_box(black_box(&states[i % COUNT].0).key());
        0
    });
    let engine = Library::Ours {
        id: "mcts",
        interior: Interior::Tracking,
    };
    for (empty, boards, rollouts) in [(44, early, 2048), (11, late, 8192)] {
        measure(&format!("rollout-{empty}"), rollouts, |i| {
            boards[i % boards.len()].rollout(&mut rng) as u64
        });
        for (budget, positions) in [(64, 64), (512, 16)] {
            measure(&format!("search-{empty}-{budget}"), positions, |i| {
                u64::from(engine.best_move(&boards[i], budget, 167 + i as u64, Eval::Rollout))
            });
        }
    }
}

#[test]
#[ignore = "full win, draw, and loss search on one idle core"]
fn cost_of_exact_solving() {
    use crate::othello::solver;
    use crate::positions::random_line;

    for (empty, n) in [(7, 2048), (9, 1024), (11, 640), (13, 128), (14, 64)] {
        let cases: Vec<_> = (0..)
            .filter_map(|i| random_line(i, empty, 1903).map(|(board, _)| board))
            .take(n)
            .collect();
        let mut signature = 0_u64;
        let start = Instant::now();
        for board in &cases {
            for (mv, value) in solver::Solver::new().values(black_box(board)) {
                signature = signature.rotate_left(9).wrapping_mul(127)
                    ^ ((u64::from(mv) << 3) | (value + 1) as u64);
            }
        }
        let ns = start.elapsed().as_nanos();
        println!("solve {empty:>2} {n:>5} {ns:>12} {signature:>20}");
    }
}
