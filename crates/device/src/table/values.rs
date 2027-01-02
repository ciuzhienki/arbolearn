//! Replace actor and critic predictions on fixed dynamics.

#[cfg(test)]
use super::Table;
use super::{Error, PackedTable, pack, single};
use crate::plan::Precision;
use std::sync::Arc;

// Apply masks and normalize in the same arithmetic as the original table.
// Single precision uses one reusable row, even on a very large graph.
pub trait Snapshot: Precision + Default {
    fn values(src: &[f64], players: usize) -> Result<Vec<Self>, Error>;
    fn value(src: f64) -> Option<Self>;
    // Validated planes from a table or a finite callback traversal. Double
    // precision can reuse the existing allocation without scanning it again.
    fn freeze(src: Arc<Vec<f64>>, stride: usize, priors: bool) -> Result<Arc<Vec<Self>>, Error>;
    // Keep the inner slot loop in the caller. Calling through a per-state
    // closure costs a third of the throughput on small sparse models on Arm.
    fn priors<'a>(row: &'a mut [Self], scratch: &'a mut [f64]) -> &'a mut [f64];
    fn commit(row: &mut [Self], scratch: &[f64]) -> Option<()>;

    // Updating an existing policy also needs the old mask.
    fn edit(
        row: &mut [Self],
        scratch: &mut Vec<f64>,
        write: impl FnOnce(&mut [f64]) -> Option<()>,
    ) -> Option<()> {
        if Self::SINGLE {
            scratch.clear();
            scratch.extend(row.iter().map(|&w| w.into()));
        }
        write(Self::priors(row, scratch))?;
        Self::commit(row, scratch)
    }
}

impl Snapshot for f64 {
    fn freeze(src: Arc<Vec<f64>>, _: usize, _: bool) -> Result<Arc<Vec<Self>>, Error> {
        Ok(src)
    }

    fn values(src: &[f64], players: usize) -> Result<Vec<Self>, Error> {
        if let Some(i) = src.iter().position(|v| !v.is_finite()) {
            return Err(Error::Model { state: i / players });
        }
        Ok(src.to_vec())
    }

    fn value(src: f64) -> Option<Self> {
        src.is_finite().then_some(src)
    }

    fn priors<'a>(row: &'a mut [Self], _: &'a mut [f64]) -> &'a mut [f64] {
        row
    }

    fn commit(_: &mut [Self], _: &[f64]) -> Option<()> {
        Some(())
    }
}

impl Snapshot for f32 {
    fn freeze(src: Arc<Vec<f64>>, stride: usize, priors: bool) -> Result<Arc<Vec<Self>>, Error> {
        Ok(single::narrow(&src, stride, priors)?.into())
    }

    fn values(src: &[f64], players: usize) -> Result<Vec<Self>, Error> {
        single::narrow(src, players, false)
    }

    fn value(src: f64) -> Option<Self> {
        single::convert(src, false)
    }

    fn priors<'a>(row: &'a mut [Self], scratch: &'a mut [f64]) -> &'a mut [f64] {
        debug_assert_eq!(row.len(), scratch.len());
        scratch
    }

    fn commit(row: &mut [Self], scratch: &[f64]) -> Option<()> {
        for (dst, &w) in row.iter_mut().zip(scratch.iter()) {
            *dst = single::convert(w, true)?;
        }
        Some(())
    }
}

impl<F: Snapshot> PackedTable<F> {
    /// Read the row-major predictions for all states and players, including afterstates and terminals.
    pub fn values(&self) -> &[F] {
        &self.values
    }

    /// Make an independent snapshot with new state values. Share the action masks, priors, transitions, payoffs, and cached candidate order. The cost is proportional to the number of values.
    ///
    /// Supply the final values in row-major order, shaped `[states, players]`. Include afterstates and terminals. The update does not rerun a network, recompute chance expectations or change any previous reward or prior transformations.
    ///
    /// ```
    /// use arbolearn_device::{Config, Edge, Root, State, Table};
    /// let table = Table::new(&[State {
    ///     player: 0, chance: false, value: vec![2.],
    ///     actions: vec![Some(Edge { prior: 1., child: 0, reward: vec![0.], discount: 0.5 })],
    /// }])?;
    /// let updated = table.with_values(&[6.])?;
    /// let cfg = Config { budget: 0, ..Config::default() };
    /// let rows = updated.search(&[Root::new(0)], cfg)?;
    /// assert_eq!(rows[0].value, [6.]);
    /// assert_eq!(table.values(), &[2.]);
    /// # Ok::<(), arbolearn_device::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::Dimensions`] for a mismatched length or [`Error::Model`] for the first non-finite row.
    /// Single-precision snapshots also reject values that overflow during conversion.
    pub fn with_values(&self, values: &[f64]) -> Result<Self, Error> {
        if values.len() != self.values.len() {
            return Err(Error::Dimensions);
        }
        Ok(Self {
            states: self.states,
            actions: self.actions,
            players: self.players,
            stochastic: self.stochastic,
            compensated: self.compensated,
            state_bytes: self.state_bytes,
            order: self.order.shared(),
            index: self.index.clone(),
            data: self.data.clone(),
            weights: self.weights.clone(),
            values: F::values(values, self.players)?.into(),
        })
    }

    /// Update the actor and critic together, keeping dynamics, legal moves, chance probabilities, and previous snapshots intact.
    ///
    /// Supply final values for **all** states as in [`Self::with_values`], and row-major weights `[states, actions]`. Only legal **decision** slots read weights. These must be finite and nonnegative. A row of zeros gives a uniform distribution. Zero prior never makes an action illegal.
    ///
    /// This starts a new candidate index. Future searches recompute the shortlist and allocate fresh visits. To supply logits, use [`Self::with_logits`].
    ///
    /// # Errors
    ///
    /// As [`Self::with_values`]. Also rejects the wrong number of weights and invalid decision weights.
    /// Single-precision tables normalize before rounding and reject loss of support as in [`super::Table::to_f32`].
    pub fn with_predictions(&self, values: &[f64], priors: &[f64]) -> Result<Self, Error> {
        self.update_actor(values, priors, |row, input| {
            let mut mass = pack::Mass::default();
            for (w, &p) in row.iter_mut().zip(input) {
                if *w >= 0. {
                    if !mass.add(p) {
                        return None;
                    }
                    *w = p;
                }
            }
            mass.normalize(row);
            Some(())
        })
    }

    /// Like [`Self::with_predictions`] for unnormalized logits. Mask before subtracting the maximum legal logit. Negative infinity gives a legal action zero weight. If every legal logit is negative infinity, use uniform priors.
    ///
    /// # Errors
    ///
    /// Checks the same dimensions and values. Legal decision logits cannot be NaN or positive infinity.
    pub fn with_logits(&self, values: &[f64], logits: &[f64]) -> Result<Self, Error> {
        let mut scratch = vec![0.; self.actions];
        self.update_actor(values, logits, |row, input| {
            scratch.copy_from_slice(input);
            pack::install_logits(row, &mut scratch)
        })
    }

    /// Read the sparse actor and critic from a [`arbolearn::rl::planning::FiniteModel`], for example after [`arbolearn::rl::planning::FiniteModel::update_targets`].
    /// This only copies predictions. The caller must use matching state and action numbering, including chance afterstates. The table keeps its own transition law, discounts, and rewards.
    ///
    /// # Errors
    ///
    /// Rejects a non-scalar table, mismatched dimensions, differing legal actions, or a different decision/chance layout.
    pub fn with_finite_predictions(
        &self,
        model: &arbolearn::rl::planning::FiniteModel,
    ) -> Result<Self, Error> {
        if self.players != 1 || model.nodes().len() != self.states || self.actions != model.width()
        {
            return Err(Error::Dimensions);
        }
        let mut next = self.clone();
        let mut values = Vec::with_capacity(self.states);
        let mut scratch = Vec::new();
        let weights = Arc::make_mut(&mut next.weights);
        let rows = weights
            .chunks_exact_mut(self.actions)
            .zip(self.index.chunks_exact(self.actions + 2))
            .zip(model.nodes());
        for (state, ((row, header), node)) in rows.enumerate() {
            let invalid = || Error::Model { state };
            if header.get(1) != Some(&u32::from(node.chance)) {
                return Err(invalid());
            }
            values.push(F::value(node.value).ok_or_else(invalid)?);
            let mut edges = node.edges.iter();
            // Chance probabilities stay bitwise unchanged. Check their legal slots too.
            if node.chance {
                if !row
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| (**w).into() >= 0.)
                    .map(|(a, _)| a)
                    .eq(edges.map(|edge| edge.action))
                {
                    return Err(invalid());
                }
                continue;
            }
            F::edit(row, &mut scratch, |row| {
                let mut mass = pack::Mass::default();
                for (action, w) in row.iter_mut().enumerate() {
                    if *w >= 0. {
                        *w = edges.next().filter(|e| e.action == action)?.prior;
                        if !mass.add(*w) {
                            return None;
                        }
                    }
                }
                mass.normalize(row);
                edges.next().is_none().then_some(())
            })
            .ok_or_else(invalid)?;
        }
        next.values = values.into();
        Ok(next)
    }

    fn update_actor(
        &self,
        values: &[f64],
        head: &[f64],
        mut install: impl FnMut(&mut [f64], &[f64]) -> Option<()>,
    ) -> Result<Self, Error> {
        if head.len() != self.weights.len() {
            return Err(Error::Dimensions);
        }
        let mut next = self.with_values(values)?;
        next.order = Default::default();
        let mut scratch = Vec::new();
        let weights = Arc::make_mut(&mut next.weights);
        let rows = weights
            .chunks_exact_mut(self.actions)
            .zip(head.chunks_exact(self.actions))
            .zip(self.index.chunks_exact(self.actions + 2));
        for (state, ((row, input), metadata)) in rows.enumerate() {
            if metadata.get(1) == Some(&0) {
                F::edit(row, &mut scratch, |dst| install(dst, input))
                    .ok_or(Error::Model { state })?;
            }
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests;
