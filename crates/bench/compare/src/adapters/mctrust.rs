//! Use the defaults of `mctrust` 0.4.3, including UCT with a square-root-of-two constant and RAVE.
//! Its random playouts request a vector of legal actions at each step. Supplying a custom evaluator would bypass that rollout and its record of played moves.

use super::Eval;
use crate::othello::{Move, Othello};
use mctrust::{Environment, Outcome, Reward, SearchConfig, TreeSearch};
use std::sync::Arc;

impl Environment for Othello {
    type Action = Move;

    fn legal_actions(&self) -> Vec<Move> {
        let mut out = Vec::new();
        self.legal_moves(&mut out);
        out
    }

    fn apply(&mut self, action: &Move) {
        self.play(*action);
    }

    /// The result for the player to move, whose view the search takes at a terminal.
    fn evaluate(&self) -> Outcome {
        if self.is_over() {
            Outcome::Terminal(Reward::new(f64::from(self.result_for(self.to_move()))))
        } else {
            Outcome::Ongoing
        }
    }

    fn current_player(&self) -> usize {
        usize::from(self.to_move())
    }

    fn num_players(&self) -> usize {
        2
    }
}

struct Constant;

impl mctrust::Evaluator<Othello> for Constant {
    fn evaluate(&self, _: &Othello) -> Reward {
        Reward::DRAW
    }
}

pub fn best_move(root: &Othello, budget: u32, seed: u64, eval: Eval) -> Move {
    let config = SearchConfig::builder().iterations(budget as usize).build();
    let mut search = TreeSearch::with_seed(*root, config, seed);
    if eval == Eval::Constant {
        search.with_evaluator(Arc::new(Constant));
    }
    search.run().expect("a position with moves has a best move")
}
