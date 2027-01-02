//! Five by five Hex roots and perfect play labels in the mover's coordinates.

#[path = "../../../../../../src/_testing/hex.rs"]
mod rules;

use arbolearn::{game::Game, rng::Rng};
pub use rules::Hex;
use std::collections::HashMap;

const SIDE: u8 = 5;
const AREA: u8 = SIDE * SIDE;
const EMPTY: u8 = 9;

pub fn pick(g: &Hex, word: u64) -> u8 {
    let mut legal = [0; AREA as usize];
    let mut count = 0;
    for square in 0..AREA {
        if g.cells[usize::from(square)] == 0 {
            legal[count] = square;
            count += 1;
        }
    }
    legal[(word % count as u64) as usize]
}

pub fn draw(seed: u64) -> (Hex, Vec<u8>) {
    let mut rng = Rng::new(seed);
    loop {
        let mut board = Hex::new(SIDE);
        let mut path = Vec::with_capacity((AREA - EMPTY) as usize);
        for _ in 0..AREA - EMPTY {
            let square = pick(&board, rng.next_u64());
            board.play(square);
            path.push(square);
            if board.winner != 0 {
                break;
            }
        }
        if board.winner == 0 {
            return (board, path);
        }
    }
}

pub fn masks(g: &Hex) -> (u64, u64) {
    let mut stones = [0, 0];
    for square in 0..AREA {
        let owner = g.cells[usize::from(square)];
        if owner != 0 {
            stones[usize::from(owner - 1)] |= 1 << square;
        }
    }
    (
        stones[usize::from(g.to_move)],
        stones[usize::from(g.to_move ^ 1)],
    )
}

pub fn values(g: &Hex) -> Vec<(u8, i32)> {
    let mut memo = HashMap::new();
    let mut actions = Vec::new();
    g.legal_actions(&mut actions);
    let sign = if g.to_move == 0 { 1 } else { -1 };
    actions
        .into_iter()
        .map(|square| {
            let mut after = *g;
            after.play(square);
            (square, sign * i32::from(after.solve(&mut memo)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_follow_the_rules_and_pick_in_board_order() {
        for seed in 0..32 {
            let (board, path) = draw(seed);
            assert_eq!(path.len(), 16);
            let mut replay = Hex::new(5);
            let mut legal = Vec::new();
            for square in path {
                legal.clear();
                replay.legal_actions(&mut legal);
                assert!(legal.contains(&square));
                replay.play(square);
            }
            assert_eq!(replay, board);
            legal.clear();
            board.legal_actions(&mut legal);
            assert_eq!(legal.len(), 9);
            for word in (0..18).chain([u64::MAX]) {
                assert_eq!(pick(&board, word), legal[(word % 9) as usize]);
            }
        }
    }

    #[test]
    fn masks_and_values_follow_the_mover() {
        let (mut board, _) = draw(7_011_029);
        assert_eq!(masks(&board), (0x4f800a, 0x905234));
        board.play(7);
        assert_eq!(masks(&board), (0x905234, 0x4f808a));
        let labels = values(&board);
        assert_eq!(labels.len(), 8);
        assert_eq!(labels.iter().find(|p| p.1 == 1), Some(&(11, 1)));
        assert!(
            labels
                .iter()
                .all(|&(sq, v)| v == if sq == 11 { 1 } else { -1 })
        );
    }
}
