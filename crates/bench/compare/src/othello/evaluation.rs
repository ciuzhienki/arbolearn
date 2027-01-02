//! Current driver protocol. The original benchmark revision generated actions in the driver itself.

use super::{Move, Othello, policy::Leaves};
use arbolearn::driver::{Evaluated, Evaluator};
use arbolearn::game::ZeroSum;

impl Evaluator<Othello> for Leaves {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        for &state in batch {
            let value = self.value(state);
            let mut actions = Vec::new();
            state.legal_moves(&mut actions);
            let n = actions.len();
            out.push(Evaluated {
                value,
                actions,
                priors: vec![1.0 / n.max(1) as f32; n],
            });
        }
    }
}
