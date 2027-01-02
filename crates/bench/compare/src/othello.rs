//! Shared rules and search settings. The benchmark also reconstructs games from move lists.

mod adapter;
#[cfg(not(arbolearn_legacy))]
mod evaluation;
pub mod policy;
pub use ::othello as solver;
pub use adapter::{Move, Othello};

impl Othello {
    /// The position after playing `moves` from the start.
    pub fn after(moves: &[Move]) -> Self {
        let mut p = Self::new();
        for &m in moves {
            p.play(m);
        }
        p
    }

    /// The result for `player`, 0 for Black: 1, 0, or -1, once the game is over.
    pub fn result_for(&self, player: u8) -> i32 {
        let lead = self.black_lead().signum();
        if player == 0 { lead } else { -lead }
    }
}
