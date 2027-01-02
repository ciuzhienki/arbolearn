//! Host primitives for finite dense and sparse fits. The caller chooses
//! the ordering of the head, including the transposed DQN action table.

use super::product;
use crate::{
    _adam,
    _network::{activation, all_finite},
    Error,
};

/// Read a row-major [inputs, outputs] matrix followed by its bias.
/// Remaining parameters can belong to a separate projection.
#[inline]
pub(crate) fn project<const RELU: bool>(
    weights: &[f32],
    input: &[f32],
    out: &mut [f32],
    inputs: usize,
    outputs: usize,
) {
    let (matrix, rest) = weights.split_at(inputs * outputs);
    let (bias, _) = rest.split_at(outputs);
    product::<false, false, false>(input, matrix, out, input.len() / inputs, inputs, outputs);
    activation::bias::<RELU>(out, bias);
}

/// The two moments, parameter values and clock always move together.
/// Only advance a private copy. A failed step can leave partial writes.
#[derive(Clone)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct State {
    pub weights: Vec<f32>,
    first: Vec<f32>,
    second: Vec<f32>,
    updates: usize,
}

impl State {
    pub fn new(weights: Vec<f32>) -> Self {
        Self {
            first: vec![0.; weights.len()],
            second: vec![0.; weights.len()],
            weights,
            updates: 0,
        }
    }

    pub fn copy_from(&mut self, other: &Self) {
        self.weights.copy_from_slice(&other.weights);
        self.first.copy_from_slice(&other.first);
        self.second.copy_from_slice(&other.second);
        self.updates = other.updates;
    }

    pub fn advance(&mut self, gradient: &[f32], rate: f64) -> Result<usize, Error> {
        let step = self.updates.checked_add(1).ok_or(Error::Dimensions)?;
        let (correction, eps) = _adam::correction(step)?;
        let adam = _adam::Step {
            rate: rate as f32,
            correction,
            eps,
            shrink: 0.,
        };
        // The fused step checks the updated second moments, including
        // any gradient whose square is outside the f32 range.
        if !adam.dense(
            &mut self.weights,
            &mut self.first,
            &mut self.second,
            gradient,
            0..0,
        ) || (_adam::parameters::needs_check(rate, false) && !all_finite(&self.weights))
        {
            return Err(Error::NonFiniteLoss);
        }
        self.updates = step;
        Ok(step)
    }
}
