//! Compact model and tree storage. Model preparation and root scheduling are shared
//! with the double-precision search. Only the final result planes widen back to f64.

use super::{Draft, F32Table, Table};
use crate::Error;

pub(super) fn narrow(values: &[f64], stride: usize, priors: bool) -> Result<Vec<f32>, Error> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(values.len())
        .map_err(|_| Error::Dimensions)?;
    for (i, &x) in values.iter().enumerate() {
        buffer.push(convert(x, priors).ok_or(Error::Model { state: i / stride })?);
    }
    Ok(buffer)
}

pub(super) fn convert(x: f64, prior: bool) -> Option<f32> {
    let y = x as f32;
    (y.is_finite() && !(prior && x > 0. && y == 0.)).then_some(y)
}

impl Table {
    /// Retain the integer transition graph and round all real planes to `f32` once.
    /// A new shortlist cache ranks the rounded priors, including newly tied actions.
    /// The snapshot can outlive the original table.
    ///
    /// All visits use `f32` selection, expansion, backup, and policy improvement.
    /// Seeded noise uses the usual random stream before rounding. Counts, indices
    /// and budgets stay integral. Converting to [`crate::Columns`] widens results without
    /// renormalizing the policy, so allow single-precision error in the row mass.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite conversions or loss of support when a positive prior would
    /// become zero. Search can still overflow during arithmetic on finite inputs.
    pub fn to_f32(&self) -> Result<F32Table, Error> {
        Draft::new(self.clone())?.finish()
    }
}

impl F32Table {
    /// Carry the discarded part of each incoming edge mean to the next visit.
    ///
    /// For a deterministic multi-step search this adds one `f32` per node and
    /// player. Combine the previous total and a new `f32` return in `f64`, then
    /// keep the rounded mean and residual separately. This reduces false tie
    /// breaks from the order of incremental updates. Inputs, backed-up samples,
    /// selection and final estimates still use single precision.
    ///
    /// Chance nodes use a fresh expectation, and one-step searches reuse the
    /// same return on every visit. Both retain the original compact layout.
    #[must_use]
    pub fn with_compensated_backups(mut self) -> Self {
        self.compensated = true;
        self
    }
}
