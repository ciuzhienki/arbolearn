//! Keep the exact predictions for key checks while discovering finite
//! transitions. Store the much larger reward and discount plane only once.

use super::{Error, PackedTable, Snapshot, Table};
use std::sync::Arc;

pub(crate) struct Draft<F> {
    pub(crate) states: usize,
    pub(crate) actions: usize,
    pub(crate) players: usize,
    pub(crate) stochastic: bool,
    state_bytes: usize,
    pub(crate) index: Arc<Vec<u32>>,
    pub(crate) data: Arc<Vec<F>>,
    pub(crate) weights: Arc<Vec<f64>>,
    pub(crate) values: Arc<Vec<f64>>,
}

impl<F: Snapshot> Draft<F> {
    pub(crate) fn new(table: Table) -> Result<Self, Error> {
        Ok(Self {
            states: table.states,
            actions: table.actions,
            players: table.players,
            stochastic: table.stochastic,
            state_bytes: table.state_bytes,
            index: table.index,
            data: F::freeze(table.data, table.actions * (table.players + 1), false)?,
            weights: table.weights,
            values: table.values,
        })
    }

    // No more keys will be compared. Round each prediction plane and release
    // the original before converting the next. Rankings depend on precision.
    pub(crate) fn finish(self) -> Result<PackedTable<F>, Error> {
        Ok(PackedTable {
            states: self.states,
            actions: self.actions,
            players: self.players,
            stochastic: self.stochastic,
            compensated: false,
            state_bytes: self.state_bytes,
            order: Default::default(),
            index: self.index,
            data: self.data,
            weights: F::freeze(self.weights, self.actions, true)?,
            values: F::freeze(self.values, self.players, false)?,
        })
    }
}
