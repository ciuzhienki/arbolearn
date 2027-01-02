//! One prediction per requested position. Scores use Black's coordinate.

use crate::board::{Move, Othello};

#[derive(Clone, Debug)]
pub struct Leaf {
    pub board: Othello,
    pub value: f64,
    // Increasing action slots with strictly positive priors. Empty only at an exact terminal.
    pub legal: Vec<(Move, f32)>,
}

impl Leaf {
    pub fn play(&self, action: Move) -> Othello {
        assert!(self.legal.iter().any(|&(a, _)| a == action));
        let mut child = self.board;
        child.play(action);
        child
    }
}

pub trait Predict {
    // All actual transitions, including arrival at a terminal. Never submit an empty batch.
    // The provider checks terminal boards. It counts and reports physical, terminal, and padded rows.
    fn batch(&mut self, boards: &[Othello]) -> Vec<Leaf>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub action: Move,
    pub value: f64,
    // Both arrays use physical slots. A pass occupies slot 64.
    pub policy: [f64; 65],
    pub counts: [u32; 65],
    // Actual calls to Leaf::play, including a transition into a terminal.
    pub transitions: u32,
    pub depth: u32,
}

pub fn terminal(board: Othello) -> bool {
    board.is_over() || board.own == 0 || board.opp == 0 || (board.own | board.opp) == u64::MAX
}

pub fn value(board: Othello) -> f64 {
    assert!(terminal(board));
    f64::from(board.black_lead().signum())
}
