//! An independent coordinate walk checks the eight bitboard directions.

use super::*;
use arbolearn::rng::Rng;

fn captures(p: Othello, mv: Move) -> u64 {
    if (p.own | p.opp) & (1 << mv) != 0 {
        return 0;
    }
    let mut out = 0;
    for dy in -1..=1 {
        for dx in -1..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let (mut x, mut y) = (i32::from(mv % 8), i32::from(mv / 8));
            let mut line = 0;
            loop {
                x += dx;
                y += dy;
                if !(0..8).contains(&x) || !(0..8).contains(&y) {
                    break;
                }
                let bit = 1_u64 << (8 * y + x);
                if p.opp & bit != 0 {
                    line |= bit;
                } else {
                    if p.own & bit != 0 {
                        out |= line;
                    }
                    break;
                }
            }
        }
    }
    out
}

fn check(p: Othello) -> Vec<Move> {
    let mut expected = Vec::new();
    let mut mask = 0;
    assert_eq!(p.flips(PASS), 0);
    assert_eq!(p.flips(u8::MAX), 0);
    for mv in 0..64 {
        let taken = captures(p, mv);
        assert_eq!(p.flips(mv), taken);
        if taken != 0 {
            expected.push(mv);
            mask |= 1_u64 << mv;
            let mut child = p;
            child.play(mv);
            assert_eq!(
                child,
                Othello {
                    own: p.opp & !taken,
                    opp: p.own | taken | (1_u64 << mv),
                    passes: 0,
                    to_move: p.to_move ^ 1,
                },
                "{p:?} {mv}"
            );
        }
    }
    assert_eq!(p.move_mask(), mask, "{p:?}");
    if expected.is_empty() && !p.is_over() {
        expected.push(PASS);
        let mut child = p;
        child.play(PASS);
        assert_eq!(
            child,
            Othello {
                own: p.opp,
                opp: p.own,
                passes: p.passes + 1,
                to_move: p.to_move ^ 1,
            }
        );
    }
    let mut got = vec![99];
    p.legal_moves(&mut got);
    assert_eq!(&got[1..], expected);
    expected
}

#[test]
fn boundary_squares_and_complete_seeded_games() {
    let mut rng = Rng::new(1783);
    let mut passed = false;
    for _ in 0..48 {
        let mut p = Othello::new();
        while !p.is_over() {
            let legal = check(p);
            let mv = legal[rng.next_u64() as usize % legal.len()];
            passed |= mv == PASS && p.passes == 0 && p.opp | p.own != u64::MAX;
            p.play(mv);
        }
        assert!(check(p).is_empty());
    }
    assert!(passed);
    for _ in 0..2048 {
        let own = rng.next_u64();
        let opp = rng.next_u64() & !own;
        check(Othello {
            own,
            opp,
            to_move: 0,
            passes: 0,
        });
    }
}

#[test]
fn every_rank_file_and_full_diagonal_pattern() {
    for (start, step) in [(0, 1), (0, 8), (0, 9), (7, 7)] {
        for mut id in 0..3_u32.pow(8) {
            let mut p = Othello {
                own: 0,
                opp: 0,
                passes: 0,
                to_move: 0,
            };
            for i in 0..8 {
                let bit = 1 << (start + step * i);
                match id % 3 {
                    1 => p.own |= bit,
                    2 => p.opp |= bit,
                    _ => {}
                }
                id /= 3;
            }
            let mut expected = 0;
            for i in 0..8 {
                let mv = start + i * step;
                let taken = captures(p, mv);
                if taken != 0 {
                    expected |= 1 << mv;
                    let mut child = p;
                    child.play(mv);
                    assert_eq!(child.opp, p.own | taken | (1 << mv));
                    assert_eq!(child.own, p.opp & !taken);
                }
            }
            assert_eq!(p.move_mask(), expected);
        }
    }
}
