//! The crate `mcts` 0.3.0 from crates.io: UCT with the exploration constant of its example, 0.5, one thread, no transposition table.

use super::Eval;
use crate::othello::{Move, Othello};
use arbolearn::rng::Rng;
use std::cell::RefCell;
use zxqfl_mcts::tree_policy::UCTPolicy;
use zxqfl_mcts::{Evaluator, GameState, MCTS, MCTSManager, MoveList, SearchHandle};

thread_local! {
    static RNG: RefCell<Rng> = RefCell::new(Rng::new(0));
}

impl GameState for Othello {
    type Move = Move;
    type Player = u8;
    type MoveList = Vec<Move>;

    fn current_player(&self) -> u8 {
        self.to_move()
    }

    fn available_moves(&self) -> Vec<Move> {
        let mut out = Vec::new();
        self.legal_moves(&mut out);
        out
    }

    fn make_move(&mut self, mv: &Move) {
        self.play(*mv);
    }
}

struct Leaves(Eval);

impl Evaluator<Spec> for Leaves {
    /// The result for Black.
    type StateEvaluation = i64;

    fn evaluate_new_state(
        &self,
        state: &Othello,
        moves: &MoveList<Spec>,
        _: Option<SearchHandle<Spec>>,
    ) -> (Vec<()>, i64) {
        let value = match self.0 {
            Eval::Rollout => RNG.with(|rng| state.rollout(&mut rng.borrow_mut())),
            Eval::Constant => 0,
        };
        (vec![(); moves.len()], i64::from(value))
    }

    fn evaluate_existing_state(&self, _: &Othello, evaluation: &i64, _: SearchHandle<Spec>) -> i64 {
        *evaluation
    }

    fn interpret_evaluation_for_player(&self, evaluation: &i64, player: &u8) -> i64 {
        if *player == 0 {
            *evaluation
        } else {
            -*evaluation
        }
    }
}

#[derive(Default)]
struct Spec;

impl MCTS for Spec {
    type State = Othello;
    type Eval = Leaves;
    type TreePolicy = UCTPolicy;
    type NodeData = ();
    type TranspositionTable = ();
    type ExtraThreadData = ();
}

pub fn best_move(root: &Othello, budget: u32, seed: u64, eval: Eval) -> Move {
    RNG.with(|rng| *rng.borrow_mut() = Rng::new(seed ^ 0x5eed));
    let mut manager = MCTSManager::new(*root, Spec, Leaves(eval), UCTPolicy::new(0.5), ());
    manager.playout_n(u64::from(budget));
    manager
        .best_move()
        .expect("a position with moves has a best move")
}
