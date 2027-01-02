//! Full minimax on small positions. No alpha-beta bounds, move ordering, or special cases near the end.

use super::*;
use arbolearn::rng::Rng;

fn reference(board: Othello) -> i32 {
    let mut legal = Vec::new();
    board.legal_moves(&mut legal);
    if legal.is_empty() {
        let black = board.black_lead().signum();
        return if board.to_move == 0 { black } else { -black };
    }
    legal
        .into_iter()
        .map(|m| {
            let mut child = board;
            child.play(m);
            -reference(child)
        })
        .max()
        .unwrap()
}

fn check(board: Othello) {
    let expected = reference(board);
    assert_eq!(value(&board), expected, "{board:?}");
    let mut legal = Vec::new();
    board.legal_moves(&mut legal);
    let scores = values(&board);
    assert!(scores.iter().map(|&(m, _)| m).eq(legal));
    for &(mv, score) in &scores {
        let mut child = board;
        child.play(mv);
        assert_eq!(score, -reference(child), "{board:?} {mv}");
    }
    if !board.is_over() {
        assert_eq!(scores.iter().map(|&(_, v)| v).max(), Some(expected));
    }
}

#[test]
fn exact_values_match_plain_minimax_for_each_legal_action() {
    let mut rng = Rng::new(0xcafe);
    let mut seen = [0; 3];
    for i in 0..128 {
        let mut p = Othello::new();
        let empties = if i < 2 { 9 } else { i % 7 };
        while !p.is_over() && (p.own | p.opp).count_zeros() > empties {
            p.play(p.pick(rng.next_u64()));
        }
        check(p);
        seen[(value(&p) + 1) as usize] += 1;
    }
    assert!(seen.into_iter().all(|n| n > 0));
}

#[test]
fn forced_passes_and_early_finishes_keep_the_current_players_perspective() {
    for to_move in [0, 1] {
        for (own, opp) in [
            (1, 0),
            (0, 1),
            (1, 1 << 63),
            (2, 1),
            (1, 2),
            (0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555),
            (0xffff_ffff, 0x7fff_fffe_0000_0000),
        ] {
            let mut p = Othello {
                own,
                opp,
                passes: 0,
                to_move,
            };
            loop {
                check(p);
                if p.is_over() || p.move_mask() != 0 {
                    break;
                }
                p.play(PASS);
            }
        }
    }
}

#[test]
fn every_last_square_including_edges_can_win_draw_or_lose() {
    let mut rng = Rng::new(47);
    for i in 0..64 {
        let occupied = !(1_u64 << i);
        let mut outcomes = [false; 3];
        for _ in 0..1024 {
            let own = rng.next_u64() & occupied;
            let p = Othello {
                own,
                opp: occupied ^ own,
                passes: 0,
                to_move: 0,
            };
            check(p);
            outcomes[(value(&p) + 1) as usize] = true;
            if outcomes == [true; 3] {
                break;
            }
        }
        assert_eq!(outcomes, [true; 3], "last square {i}");
    }
}

#[test]
fn narrow_windows_and_two_contested_slots_preserve_every_exact_result() {
    let mut rng = Rng::new(912);
    let mut table = [Entry::default(); 2];
    let mut tested = 0;
    for i in 0..96 {
        let mut p = Othello::new();
        let empty = 4 + i % 4;
        while !p.is_over() && (p.own | p.opp).count_zeros() > empty {
            p.play(p.pick(rng.next_u64()));
        }
        let mask = p.move_mask();
        if mask == 0 || p.is_over() {
            continue;
        }
        tested += 1;
        let expected = reference(p);
        let windows = [(-1, 0), (0, 1)];
        for order in [0, 1] {
            for j in 0..2 {
                let (alpha, beta) = windows[order ^ j];
                let v = solve(&mut table, &p, mask, empty, alpha, beta);
                assert_eq!(v >= beta, expected >= beta);
                assert_eq!(v <= alpha, expected <= alpha);
            }
            assert_eq!(evaluate(&mut table, &p), expected);
            // Both planes match when switching colors or reaching this board after a forced pass.
            let other = Othello {
                to_move: p.to_move ^ 1,
                passes: 1,
                ..p
            };
            assert_eq!(evaluate(&mut table, &other), expected);
            table.fill(Entry {
                own: !p.own,
                opp: !p.opp,
                lo: -expected,
                hi: -expected,
            });
        }
    }
    assert!(tested > 60);
}

#[test]
fn search_table_is_bounded_and_absent_for_short_endings() {
    let cache = |board: &Othello| {
        let mut solver = Solver::default();
        solver.prepare(board);
        solver.0
    };
    assert!(
        cache(&Othello {
            own: u64::MAX >> 7,
            opp: 0,
            passes: 0,
            to_move: 0
        })
        .is_empty()
    );
    assert_eq!(cache(&Othello::new()).len(), 8192);
    for empty in 8..=14 {
        let board = Othello {
            own: u64::MAX >> empty,
            opp: 0,
            passes: 0,
            to_move: 0,
        };
        assert_eq!(cache(&board).len(), 1 << (empty - 1));
    }
}

#[test]
fn sharing_bounds_across_roots_growing_tables_and_changing_colors_is_exact() {
    let mut solver = Solver::default();
    let mut rng = Rng::new(0x4567);
    let mut roots = Vec::new();
    for empty in [7, 8, 9, 6, 10, 8, 7, 5] {
        let mut board = Othello::new();
        while !board.is_over() && (board.own | board.opp).count_zeros() > empty {
            board.play(board.pick(rng.next_u64()));
        }
        roots.push(board);
    }
    for &board in roots.iter().chain(roots.iter().rev()) {
        let mut other = board;
        other.to_move ^= 1;
        let first = solver.value(&board);
        assert_eq!(first, value(&board));
        assert_eq!(first, solver.value(&other));
        assert_eq!(solver.values(&other), values(&board));
    }
}
