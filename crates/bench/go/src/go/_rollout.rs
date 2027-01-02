//! An evaluator of random playouts with uniform priors: weak, but it needs no training, and both sides of a comparison can use it.

use arbolearn::driver::{Evaluated, Evaluator};
use arbolearn::game::{Game, ZeroSum};
use arbolearn::rng::Rng;

use super::{Board, Go, PASS};

/// Values a state by the mean result of random playouts that never fill an own eye; priors are uniform over the legal actions.
pub struct Rollouts {
    pub rng: Rng,
    pub playouts: u32,
    /// Multiplies each prior by a random factor in `[1, 1.01)`, so that edges without visits are tried in a random order rather than the order of the board.
    pub jitter: bool,
}

impl Rollouts {
    pub fn new(seed: u64, playouts: u32) -> Self {
        Self {
            rng: Rng::new(seed),
            playouts: playouts.max(1),
            jitter: false,
        }
    }

    /// One playout from `state` with simple ko only, which is cheaper than superko and close enough for an evaluation; the result for Black.
    fn playout(&mut self, state: &Go) -> f64 {
        let mut board: Board = *state.board();
        let mut color = state.color_to_move();
        let mut passes = 0;
        let len = board.point_count();
        // Captures can make a playout long; the limit keeps it finite.
        for _ in 0..3 * u32::from(len) {
            let start = (self.rng.next_u64() % u64::from(len.max(1))) as u16;
            let mv = (start..len).chain(0..start).find(|&p| {
                board.stone(p).is_none()
                    && board.ko() != Some(p)
                    && !board.is_eye(color, p)
                    && board.self_capture_count(color, p) == Some(0)
            });
            let action = mv.unwrap_or(PASS);
            let played = board.play_simple(color, action);
            debug_assert!(played.is_ok());
            if action == PASS {
                passes += 1;
                if passes >= 2 {
                    break;
                }
            } else {
                passes = 0;
            }
            color = !color;
        }
        let score = f32::from(board.black_lead()) - state.komi();
        if score > 0.0 {
            1.0
        } else if score < 0.0 {
            -1.0
        } else {
            0.0
        }
    }
}

impl Evaluator<Go> for Rollouts {
    fn evaluate(&mut self, batch: &[&Go], out: &mut Vec<Evaluated<<Go as Game>::Action, ZeroSum>>) {
        let mut moves = Vec::new();
        for &state in batch {
            let total: f64 = (0..self.playouts).map(|_| self.playout(state)).sum();
            moves.clear();
            state.legal_actions(&mut moves);
            let n = moves.len().max(1) as f32;
            let priors = if self.jitter {
                (0..moves.len())
                    .map(|_| (1.0 + 0.01 * self.rng.open01()) as f32 / n)
                    .collect()
            } else {
                vec![1.0 / n; moves.len()]
            };
            out.push(Evaluated {
                value: ZeroSum(total / f64::from(self.playouts)),
                actions: moves.clone(),
                priors,
            });
        }
    }
}

/// Values every state at zero with uniform priors, for profiles that leave out the cost of evaluation.
pub struct Free;

impl Evaluator<Go> for Free {
    fn evaluate(&mut self, batch: &[&Go], out: &mut Vec<Evaluated<<Go as Game>::Action, ZeroSum>>) {
        let mut moves = Vec::new();
        for &state in batch {
            moves.clear();
            state.legal_actions(&mut moves);
            let n = moves.len().max(1) as f32;
            out.push(Evaluated {
                value: ZeroSum(0.0),
                actions: moves.clone(),
                priors: vec![1.0 / n; moves.len()],
            });
        }
    }
}
