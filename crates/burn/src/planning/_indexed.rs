//! Search targets from environments with numeric action slots.
use super::{Device, Encoded, Error, Learner, Network, PolicyValue, Prediction};
use crate::_network::{append, check_rate, row_buffer};
use arbolearn::rl::control::Error as DataError;

#[cfg(test)]
mod _tests;

/// One decision with encoded features and a nonempty list of available slots.
/// Slot numbers refer to output columns even when the list is reordered.
#[derive(Debug, Clone, Copy)]
pub struct Position<'a> {
    pub features: &'a [f32],
    pub legal: &'a [usize],
}

/// A borrowed dense distribution and value in fixed player order. Illegal slots must have zero probability. Both arrays may borrow directly from a search result.
#[derive(Debug, Clone, Copy)]
pub struct Target<'a> {
    pub position: Position<'a>,
    pub policy: &'a [f64],
    pub value: &'a [f64],
}

/// Model probabilities in slot order and raw values in player order.
#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    pub policy: Vec<f64>,
    pub value: Vec<f64>,
}

pub(super) fn mask(legal: &[usize], illegal: &mut [bool]) -> Result<(), Error> {
    if legal.is_empty() {
        return Err(DataError::NoActions.into());
    }
    illegal.fill(true);
    for &slot in legal {
        let absent = illegal.get_mut(slot).ok_or(Error::ActionSlot)?;
        if !std::mem::replace(absent, false) {
            return Err(Error::DuplicateSlot);
        }
    }
    Ok(())
}

pub(crate) fn append_policy(
    legal: &[usize],
    policy: &[f64],
    missing: &mut [bool],
    probabilities: &mut Vec<f32>,
) -> Result<(), Error> {
    mask(legal, missing)?;
    if policy.len() != missing.len() {
        return Err(Error::PolicyTarget);
    }
    arbolearn::root::decision_mass_with_tolerance(policy.iter().copied(), super::POLICY_TOLERANCE)
        .map_err(|_| Error::PolicyTarget)?;
    for (&p, &blocked) in policy.iter().zip(missing.iter()) {
        if blocked && p != 0.0 {
            return Err(Error::PolicyTarget);
        }
        probabilities.push(p as f32);
    }
    Ok(())
}

pub(super) fn encode(
    rows: &[&Target<'_>],
    separate: Option<&[&[f32]]>,
    inputs: usize,
    actions: usize,
    players: usize,
) -> Result<Encoded, Error> {
    let mut batch = Encoded::allocate(
        rows.len(),
        separate.map(<[_]>::len),
        inputs,
        actions,
        players,
    )?;
    for (row, missing) in rows.iter().zip(batch.illegal.chunks_exact_mut(actions)) {
        append(row.position.features, inputs, &mut batch.features)?;
        append_policy(
            row.position.legal,
            row.policy,
            missing,
            &mut batch.probabilities,
        )?;
        if row.value.len() != players || row.value.iter().any(|&x| !(x as f32).is_finite()) {
            return Err(Error::ValueTarget);
        }
        batch.values.extend(row.value.iter().map(|&x| x as f32));
    }
    if let Some(samples) = separate {
        for features_for_value in samples {
            append(features_for_value, inputs, &mut batch.features)?;
        }
    }
    Ok(batch)
}

impl<M: Network> PolicyValue<M> {
    /// Train on fixed slots without a game or an encoder. The last `players` columns are values. Use [`Self::update_indexed`] and [`Prediction::predict_indexed`].
    ///
    /// # Errors
    ///
    /// Requires a positive learning rate, at least one input feature, one action, and one player.
    pub fn indexed(
        network: M,
        players: usize,
        device: &Device,
        learning_rate: f64,
    ) -> Result<Self, Error> {
        Self::build(network, (), players, device, learning_rate)
    }
}

impl<M: Network, C> PolicyValue<M, C> {
    /// Validate and upload a fixed mini-batch for [`Self::update_prepared`]. Use `None` for a shared policy and value input or supply separate value features as in [`Self::update_indexed_pairs`].
    ///
    /// # Errors
    ///
    /// Same data checks as [`Self::update_indexed`]. The extra input count must match the number of targets.
    pub fn prepare_indexed(
        &self,
        rows: &[&Target<'_>],
        value_features: Option<&[&[f32]]>,
    ) -> Result<super::PreparedBatch, Error> {
        if value_features.is_some_and(|v| v.len() != rows.len()) {
            return Err(Error::Dimensions);
        }
        self.prepare(rows.len(), |range, device| {
            Ok(encode(
                rows.get(range.clone()).ok_or(Error::Dimensions)?,
                value_features
                    .map(|v| v.get(range).ok_or(Error::Dimensions))
                    .transpose()?,
                self.network.inputs(),
                self.actions,
                self.network.outputs() - self.actions,
            )?
            .tensors(device))
        })
    }

    /// Fit dense targets with the same optimizer, masking, and losses as game examples.
    pub fn update_indexed(&mut self, rows: &[&Target<'_>]) -> Result<f32, Error> {
        self.update_indexed_with_rate(rows, self.rate)
    }

    /// Override the learning rate for one update.
    ///
    /// # Errors
    ///
    /// Invalid features, action lists, probabilities, values, or rates reject the update.
    pub fn update_indexed_with_rate(
        &mut self,
        rows: &[&Target<'_>],
        rate: f64,
    ) -> Result<f32, Error> {
        self.fit_indexed(rows, None, rate)
    }

    /// Keep the policy and legal mask at each row's position. Pair its `value` label with the corresponding vector from `value_features` instead. The model sees both batches in one forward pass.
    ///
    /// # Errors
    ///
    /// Requires one value input per target and the same dimensions, finite values and valid probabilities as [`Self::update_indexed`].
    pub fn update_indexed_pairs(
        &mut self,
        rows: &[&Target<'_>],
        value_features: &[&[f32]],
    ) -> Result<f32, Error> {
        if rows.len() != value_features.len() {
            return Err(Error::Dimensions);
        }
        self.fit_indexed(rows, Some(value_features), self.rate)
    }

    fn fit_indexed(
        &mut self,
        rows: &[&Target<'_>],
        separate: Option<&[&[f32]]>,
        rate: f64,
    ) -> Result<f32, Error> {
        check_rate(rate)?;
        let inputs = self.network.inputs();
        let players = self.network.outputs() - self.actions;
        self.devices.optimize(
            &mut self.network,
            &mut self.optimizer,
            rate,
            rows.len(),
            |range, device| {
                let data = encode(
                    rows.get(range.clone()).ok_or(Error::Dimensions)?,
                    separate
                        .map(|v| v.get(range).ok_or(Error::Dimensions))
                        .transpose()?,
                    inputs,
                    self.actions,
                    players,
                )?
                .tensors(device);
                Ok(move |model: &M| data.loss(model))
            },
        )
    }
}

impl<M: Network, C> Learner<Target<'_>> for PolicyValue<M, C> {
    type Report = f32;
    type Error = Error;
    fn update(&mut self, rows: &[&Target<'_>]) -> Result<f32, Error> {
        self.update_indexed(rows)
    }
}

impl<M, C> Prediction<M, C> {
    /// Predict dense probabilities over the legal slots in each row. Values have no game-specific sum constraint.
    ///
    /// # Errors
    ///
    /// Rejects empty, duplicate or out-of-range slots and malformed features or network output.
    pub fn predict_indexed(&self, rows: &[Position<'_>]) -> Result<Vec<Estimate>, Error> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let inputs = self.head.inputs;
        let mut features = row_buffer(rows.len(), inputs)?;
        let mut illegal = vec![true; self.actions];
        for row in rows {
            append(row.features, inputs, &mut features)?;
            mask(row.legal, &mut illegal)?;
        }
        let output = self.head.scores(features)?;
        let mut weights = Vec::new();
        output
            .chunks_exact(self.head.outputs)
            .zip(rows)
            .map(|(scores, row)| {
                let (logits, value) = scores.split_at_checked(self.actions).ok_or(Error::Output)?;
                let mut policy = vec![0.0; self.actions];
                crate::_network::probabilities(logits, row.legal, &mut weights)?;
                for (&slot, &weight) in row.legal.iter().zip(&weights) {
                    *policy.get_mut(slot).ok_or(Error::ActionSlot)? = weight;
                }
                Ok(Estimate {
                    policy,
                    value: value.iter().copied().map(f64::from).collect(),
                })
            })
            .collect()
    }
}
