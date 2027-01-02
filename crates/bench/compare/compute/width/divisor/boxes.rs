//! Two-player Dots and Boxes with all sixteen remaining edges available at the root.

#[allow(dead_code, reason = "The shared rules also provide test evaluators.")]
#[path = "../../../../../../src/_testing/dots.rs"]
mod dots;

use crate::Play;
use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, GeneralSum},
    rng::Rng,
    search::{Search, StopReason},
};
use dots::Dots;
use std::sync::OnceLock;

type Board = Dots<2>;
type Row = Evaluated<u8, GeneralSum<2>>;
const ALL: u32 = (1 << 24) - 1;

fn sides(i: usize) -> u32 {
    let left = 12 + 4 * (i / 3) + i % 3;
    (1 << i) | (1 << (i + 3)) | (3 << left)
}

// Compute the future score difference from the next mover's perspective on each subset.
// An empty box mask means the box was already scored in the original position.
fn scores(board: Board) -> Vec<(u8, u8)> {
    let mut edges = vec![];
    board.legal_actions(&mut edges);
    assert!((1..=16).contains(&edges.len()));
    let boxes = std::array::from_fn::<_, 9, _>(|i| {
        let mut mask = 0u16;
        for (j, &edge) in edges.iter().enumerate() {
            if sides(i) & (1 << edge) != 0 {
                mask |= 1 << j;
            }
        }
        mask
    });
    let left = boxes.iter().filter(|&&m| m != 0).count() as i8;
    let full = ((1u32 << edges.len()) - 1) as u16;
    let mut value = vec![0i8; usize::from(full) + 1];
    let mut labels = Vec::with_capacity(edges.len());
    for mask in 1..=full {
        let (mut single, mut double) = (0, 0);
        for b in boxes {
            let free = b & mask;
            if free.is_power_of_two() {
                double |= single & free;
                single |= free;
            }
        }
        let mut best = i8::MIN;
        let mut todo = mask;
        while todo != 0 {
            let i = todo.trailing_zeros();
            let bit = 1 << i;
            todo ^= bit;
            let next = value[usize::from(mask ^ bit)];
            let gain = i8::from(single & bit != 0) + i8::from(double & bit != 0);
            let diff = if gain > 0 { gain + next } else { -next };
            best = best.max(diff);
            if mask == full {
                assert!(diff.abs() <= left && (left + diff) % 2 == 0);
                let won = board.scores[usize::from(board.mover)] + ((left + diff) / 2) as u8;
                labels.push((edges[i as usize], won));
            }
        }
        value[usize::from(mask)] = best;
    }
    labels
}

fn weight(mut board: Board, edge: u8) -> f32 {
    let actor = usize::from(board.mover);
    let before = board.scores[actor];
    board.play(edge);
    let gain = board.scores[actor] - before;
    if gain != 0 {
        return f32::from(1 + gain);
    }
    let gifts = (0..9)
        .map(sides)
        .filter(|s| s & (1 << edge) != 0 && (s & board.edges).count_ones() == 3)
        .count();
    1. / (1 + gifts) as f32
}

struct Leaves {
    seed: u64,
    informed: bool,
    copies: u64,
    rows: u64,
    moves: u64,
}

impl Leaves {
    fn menu(&mut self, board: Board) -> Row {
        let mut row = Uniform::predict(&board);
        Rng::new(!self.seed ^ board.key().unwrap() as u64).shuffle(&mut row.actions);
        if self.informed {
            for (&a, w) in row.actions.iter().zip(&mut row.priors) {
                *w = weight(board, a);
                self.moves += 1;
            }
        }
        self.rows += 1;
        row
    }
}

impl Evaluator<Board> for Leaves {
    fn evaluate(&mut self, batch: &[&Board], out: &mut Vec<Row>) {
        assert_eq!(batch.len(), 1);
        let board = *batch[0];
        let mut row = self.menu(board);
        let mut total = [0u32; 2];
        for i in 0..self.copies {
            let mut rest = row.actions.clone();
            let key = board.key().unwrap() as u64;
            let seed = self.seed ^ key ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            Rng::new(seed).shuffle(&mut rest);
            let mut state = board;
            for edge in rest {
                state.play(edge);
                self.moves += 1;
            }
            for (v, x) in total.iter_mut().zip(state.scores) {
                *v += u32::from(x);
            }
        }
        row.value = GeneralSum(total.map(|x| f64::from(x) / self.copies as f64));
        out.push(row);
    }
}

pub struct Panel {
    seed: u64,
    board: Board,
    labels: OnceLock<Vec<(u8, u8)>>,
}

impl Panel {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            board: Board::random_position(3, 3, 16, seed),
            labels: OnceLock::new(),
        }
    }

    pub fn solve(&self) -> u64 {
        self.labels.get_or_init(|| scores(self.board)).len() as u64
    }

    pub fn describe(&self, slot: u8) -> String {
        assert_eq!(slot, 0);
        let row = self
            .labels
            .get_or_init(|| scores(self.board))
            .iter()
            .map(|(a, q)| format!("{a}:{q}"))
            .collect::<Vec<_>>()
            .join(",");
        let b = self.board;
        format!(
            "D|{}|{}|{}|{},{}|{row}",
            self.seed, b.edges, b.mover, b.scores[0], b.scores[1]
        )
    }

    pub fn play(
        &self,
        slot: u8,
        seed: u64,
        informed: bool,
        rich: bool,
        visits: u32,
        root: &str,
    ) -> Play {
        assert_eq!(slot, 0);
        let mut leaves = Leaves {
            seed,
            informed,
            copies: if rich { 4 } else { 1 },
            rows: 0,
            moves: 0,
        };
        if root == "Z" {
            let row = leaves.menu(self.board);
            let i = (1..row.actions.len())
                .fold(0, |i, j| if row.priors[j] > row.priors[i] { j } else { i });
            return Play {
                action: row.actions[i],
                visits: 0,
                rows: leaves.rows,
                moves: leaves.moves,
                admitted: 0,
                tried: 0,
                peak: 0,
            };
        }
        let (config, spec) = crate::plan(root, visits, seed);
        let mut tree = Search::new(self.board, config);
        tree.begin(spec).unwrap();
        driver::single_until(&mut tree, &mut leaves, 1, |s| s.visits().1 >= visits.into()).unwrap();
        assert_eq!(tree.in_flight(), 0);
        let out = tree.outcome();
        let (done, new) = out.visits();
        assert_eq!(done, new);
        assert!(
            matches!(out.stop_reason(), Some(StopReason::Budget) if done == visits.into())
                || matches!(out.stop_reason(), Some(StopReason::Solved) if done <= visits.into())
        );
        let admitted = out
            .halving()
            .map_or(u64::from(ALL ^ self.board.edges), |h| {
                h.candidates().fold(0, |m, a| m | (1 << a))
            });
        let (mut tried, mut peak) = (0, 0);
        for (edge, n, added) in out.visit_counts() {
            assert_eq!(n, added);
            if n != 0 {
                tried |= 1 << edge;
                peak = peak.max(n);
            }
        }
        Play {
            action: out.played_action().unwrap(),
            visits: done,
            rows: leaves.rows,
            moves: leaves.moves,
            admitted,
            tried,
            peak,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_scores_match_full_game_recursion() {
        for seed in 1..=8 {
            let root = Board::random_position(3, 3, 6, seed);
            let mut memo = std::collections::HashMap::new();
            for (a, score) in scores(root) {
                let mut child = root;
                child.play(a);
                let reference = dots::maxn_values(&child, &mut memo);
                assert_eq!(reference.len(), 1);
                assert_eq!(reference[0][usize::from(root.mover)], f64::from(score));
            }
        }
    }

    #[test]
    fn moves_and_coverage() {
        let p = Panel::new(77);
        let legal = u64::from(ALL ^ p.board.edges);
        assert_eq!(legal.count_ones(), 16);
        for informed in [false, true] {
            let z = p.play(0, 32, informed, false, 64, "Z");
            assert_eq!(z.action, if informed { 5 } else { 14 });
            assert_eq!((z.rows, z.moves, z.peak), (1, 16 * u64::from(informed), 0));
            let s = p.play(0, 8, informed, true, 64, "T16");
            assert_eq!((s.admitted, s.tried), (legal, legal));
            assert_eq!(s.visits, 64);
            assert!(s.peak * 16 >= 64);
            assert_eq!(s.moves % (4 + u64::from(informed)), 0);
        }
        assert!(p.labels.get().is_none());
    }
}
