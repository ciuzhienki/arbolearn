//! The variance statistics of the store: two numbers per player and node, kept only while the search asks for them.

use super::Store;
use crate::game::{Player, Utility};

/// The variance of one visit to a node around the value of the node, in two parts (`docs/design/estimation.md`, variance and uncertainty).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Parts {
    /// The part that more visits average away.
    pub noise: f64,
    /// The part that nature adds, which no search removes.
    pub luck: f64,
}

impl<A: Copy, U: Utility> Store<A, U> {
    /// The position of the parts of node `n` for player `p`.
    fn spread_index(n: u32, p: Player) -> usize {
        n as usize * usize::from(U::PLAYERS) + usize::from(p)
    }

    /// The parts of the variance of node `n` for player `p`: none for a terminal, for a node with its evaluation alone, and while the statistics are off.
    pub fn spread(&self, n: u32, p: Player) -> Parts {
        if n == super::NONE || p >= U::PLAYERS {
            return Parts::default();
        }
        self.spreads
            .get(Self::spread_index(n, p))
            .copied()
            .unwrap_or_default()
    }

    /// Records the parts of the variance of node `n` for player `p`.
    pub fn set_spread(&mut self, n: u32, p: Player, parts: Parts) {
        if let Some(slot) = self.spreads.get_mut(Self::spread_index(n, p)) {
            *slot = parts;
        }
    }

    /// Forgets the variance of every node whose value is not proven, as a reset of the statistics leaves those with their evaluation alone.
    pub fn reset_spreads(&mut self) {
        if !self.variance {
            return;
        }
        for n in 0..u32::try_from(self.nodes.len()).unwrap_or(0) {
            if !self.exact(n) {
                for p in 0..U::PLAYERS {
                    self.set_spread(n, p, Parts::default());
                }
            }
        }
    }
}
