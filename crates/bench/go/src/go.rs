//! Go for search. The external rules library owns the board, captures, positional superko, and scoring.
//!
//! Search expands a history-independent superset at a shared node and checks superko along each path. A random simulation uses simple ko only.

mod _board;
mod _rollout;
mod _vertex;

pub use _board::mix;
pub use _rollout::{Free, Rollouts};
pub use _vertex::parse_color;
pub use go_game::{Board, Color, MAX_SIZE, NewError, PASS, from_gtp, to_gtp};

/// A game with the shared-node and reward conventions used in the benchmarks.
#[derive(Clone, Debug)]
pub struct Go(pub(crate) go_game::Go);

impl Go {
    /// Create an empty game. The rules validate the board size and komi.
    pub fn new(size: u8, komi: f32) -> Result<Self, NewError> {
        go_game::Go::new(size, komi).map(Self)
    }

    pub fn board(&self) -> &Board {
        self.0.board()
    }

    pub fn color_to_move(&self) -> Color {
        self.0.color_to_move()
    }

    pub fn ply(&self) -> u32 {
        self.0.ply()
    }

    pub fn komi(&self) -> f32 {
        self.0.komi()
    }

    pub fn is_over(&self) -> bool {
        self.0.is_over()
    }

    pub fn is_legal(&self, mv: u16) -> bool {
        self.0.is_legal(mv)
    }

    pub fn score(&self) -> f32 {
        self.0.score()
    }
}
