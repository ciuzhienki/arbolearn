//! One call per library with its default search and a common evaluation rule.
//! Random rollout implementations and the cost of listing legal moves can differ.

mod mctrust;
mod ours;
mod zxqfl;

pub use ours::Session;

use crate::othello::{Move, Othello};
use arbolearn::search::Interior;

pub use crate::othello::policy::Eval;

/// Keep library IDs stable across revisions so earlier records remain comparable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Library {
    Ours {
        id: &'static str,
        interior: Interior,
    },
    Zxqfl,
    Mctrust,
}

impl Library {
    pub const ALL: &[Self] = &[
        Self::Ours {
            id: "mcts",
            interior: Interior::Tracking,
        },
        Self::Ours {
            id: "mcts-puct",
            interior: Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                #[cfg(not(arbolearn_legacy))]
                loss: None,
            },
        },
        #[cfg(not(arbolearn_no_uct))]
        Self::Ours {
            id: "mcts-uct",
            interior: Interior::Uct { c: 2.0 },
        },
        Self::Zxqfl,
        Self::Mctrust,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Ours { id, .. } => id,
            Self::Zxqfl => "mcts-zxqfl",
            Self::Mctrust => "mctrust",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|l| l.id() == id)
    }

    /// The version, and the commit when it is not a crates.io release.
    pub fn version(self) -> &'static str {
        match self {
            Self::Zxqfl => "0.3.0",
            Self::Mctrust => "0.4.3",
            Self::Ours { .. } => "0.1.0",
        }
    }

    /// Searches `root` with `budget` visits and returns the move to play.
    pub fn best_move(self, root: &Othello, budget: u32, seed: u64, eval: Eval) -> Move {
        match self {
            Self::Ours { interior, .. } => ours::best_move(root, budget, seed, eval, interior),
            Self::Zxqfl => zxqfl::best_move(root, budget, seed, eval),
            Self::Mctrust => mctrust::best_move(root, budget, seed, eval),
        }
    }

    /// Searches every root at once, `budget` visits each, when the library batches across trees.
    pub fn batch(self, roots: &[Othello], budget: u32, seed: u64, eval: Eval) -> Option<Vec<Move>> {
        match self {
            Self::Ours { interior, .. } => Some(ours::batch(roots, budget, seed, eval, interior)),
            Self::Zxqfl | Self::Mctrust => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SEED;

    #[test]
    fn local_rules_play_legal_moves_with_both_evaluators() {
        let root = Othello::new();
        let mut legal = Vec::new();
        root.legal_moves(&mut legal);
        for &library in Library::ALL {
            assert_eq!(Library::from_id(library.id()), Some(library));
            if matches!(library, Library::Zxqfl | Library::Mctrust) {
                continue;
            }
            for eval in [Eval::Constant, Eval::Rollout] {
                let played = library.best_move(&root, 32, SEED, eval);
                assert!(legal.contains(&played));
                assert_eq!(library.batch(&[root], 32, SEED, eval), Some(vec![played]));
            }
        }
    }
}
