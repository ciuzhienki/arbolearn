//! Keep search values when the critic also learns from separate observations.
//! Both sets use the same player count and a common normalization.

use super::{_batch::RootValues, Encoded, Error, Network, PolicyValue, PreparedBatch, Target};

fn weight(w: f32) -> Result<(), Error> {
    if w > 0. && w < 1. {
        Ok(())
    } else {
        Err(Error::ValueWeight)
    }
}

impl<M: Network, C> PolicyValue<M, C> {
    pub(super) fn mixed_indexed(
        &self,
        rows: &[&Target<'_>],
        values: &[(&[f32], &[f64])],
        root_weight: f32,
    ) -> Result<Encoded, Error> {
        weight(root_weight)?;
        let features: Vec<_> = values.iter().map(|&(x, _)| x).collect();
        let players = self.network.outputs() - self.actions;
        let mut batch = super::_indexed::encode(
            rows,
            Some(&features),
            self.network.inputs(),
            self.actions,
            players,
        )?;
        let mut extra = Vec::with_capacity(batch.values.len());
        for &(_, v) in values {
            if v.len() != players || v.iter().any(|&x| !(x as f32).is_finite()) {
                return Err(Error::ValueTarget);
            }
            extra.extend(v.iter().map(|&x| x as f32));
        }
        batch.root_values = Some(RootValues {
            labels: std::mem::replace(&mut batch.values, extra),
            weight: root_weight,
        });
        Ok(batch)
    }

    /// Train the policy at each root and the critic at both roots and
    /// additional states. Supply one (features, values) pair per root.
    /// Each value target uses the coordinates of its own input.
    /// The combined loss is policy cross entropy plus `root_weight`
    /// times the root MSE plus `1 - root_weight` times the additional MSE.
    /// Both means include all rows and players. One forward pass and
    /// one optimizer step cover both groups.
    ///
    /// # Errors
    ///
    /// The checks of [`Self::prepare_indexed`] apply to both groups.
    /// Requires a finite weight strictly between zero and one.
    pub fn prepare_mixed_indexed(
        &self,
        rows: &[&Target<'_>],
        values: &[(&[f32], &[f64])],
        root_weight: f32,
    ) -> Result<PreparedBatch, Error> {
        if rows.len() != values.len() {
            return Err(Error::Dimensions);
        }
        self.prepare(rows.len(), |range, device| {
            let rows = rows.get(range.clone()).ok_or(Error::Dimensions)?;
            let values = values.get(range).ok_or(Error::Dimensions)?;
            Ok(self
                .mixed_indexed(rows, values, root_weight)?
                .tensors(device))
        })
    }
}

#[cfg(feature = "search")]
impl<M: Network, C: super::Encoding> PolicyValue<M, C> {
    pub(super) fn mixed_targets(
        &self,
        rows: &[super::PolicySample<'_, C::State>],
        values: &[super::ValueSample<'_, C::State>],
        root_weight: f32,
    ) -> Result<Encoded, Error> {
        weight(root_weight)?;
        let mut batch = self.encode_targets(rows, Some(values))?;
        let mut labels = Vec::with_capacity(batch.values.len());
        for &(position, target) in rows {
            super::_game::append_value(
                &mut labels,
                &position.state,
                target.value.ok_or(Error::ValueTarget)?,
                self.mover,
            )?;
        }
        batch.root_values = Some(RootValues {
            labels,
            weight: root_weight,
        });
        Ok(batch)
    }

    /// Train on each search policy, its root value, and one separate value
    /// example. Use fixed player coordinates for both labels. A mover head
    /// converts each label using the player to move at that observation.
    /// See [`Self::prepare_mixed_indexed`] for the loss.
    ///
    /// # Errors
    ///
    /// As [`Self::prepare_targets`]. Requires valid root values as well
    /// as the separate labels and a weight strictly between zero and one.
    pub fn prepare_mixed_targets(
        &self,
        rows: &[super::PolicySample<'_, C::State>],
        values: &[super::ValueSample<'_, C::State>],
        root_weight: f32,
    ) -> Result<PreparedBatch, Error> {
        if rows.len() != values.len() {
            return Err(Error::Dimensions);
        }
        self.prepare(rows.len(), |range, device| {
            let rows = rows.get(range.clone()).ok_or(Error::Dimensions)?;
            let values = values.get(range).ok_or(Error::Dimensions)?;
            Ok(self
                .mixed_targets(rows, values, root_weight)?
                .tensors(device))
        })
    }
}

#[cfg(test)]
mod tests;
