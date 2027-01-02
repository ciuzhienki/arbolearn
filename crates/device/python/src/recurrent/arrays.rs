//! Exchange one immutable byte buffer per column. State bits are never converted to floats.

use super::{Expansion, Prediction, State, TransitionBatch};
use crate::{bytes, error, returns::column};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

pub(super) type PackedPredictions<'a> = (
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
    Option<&'a [u8]>,
);
type Reply<'a> = (PackedPredictions<'a>, &'a [u8], &'a [u8]);

pub(super) struct Decoded<'a> {
    state: State,
    player: usize,
    chance: bool,
    value: &'a [f64],
    weights: &'a [f64],
    legal: &'a [u8],
}

fn priors<'a>(weights: &'a [f64], legal: &'a [u8]) -> impl Iterator<Item = Option<f64>> + 'a {
    weights
        .iter()
        .zip(legal)
        .map(|(&w, &on)| (on != 0).then_some(w))
}

impl Decoded<'_> {
    pub(super) fn initial(self) -> Prediction<State> {
        Prediction {
            state: self.state,
            player: self.player,
            chance: self.chance,
            value: self.value.to_vec(),
            priors: priors(self.weights, self.legal).collect(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub stride: usize,
    pub players: usize,
    pub actions: usize,
}

fn invalid() -> PyErr {
    PyValueError::new_err("inconsistent batch dimensions from the predictor")
}

impl Shape {
    // Validate each buffer before reading any row, including when using the private native API directly.
    #[allow(clippy::indexing_slicing)]
    pub(super) fn decode(
        self,
        n: usize,
        inputs: PackedPredictions<'_>,
        mut append: impl FnMut(Decoded<'_>),
    ) -> PyResult<()> {
        let (states, player, value, legal, prior, chance) = inputs;
        let ids = column::<u32>(player).map_err(error)?;
        let values = column::<f64>(value).map_err(error)?;
        let weights = column::<f64>(prior).map_err(error)?;
        let Self {
            stride,
            players,
            actions,
        } = self;
        if n == 0
            || players == 0
            || actions == 0
            || stride == 0
            || ids.len() != n
            || chance.is_some_and(|c| c.len() != n)
            || n.checked_mul(stride) != Some(states.len())
            || n.checked_mul(players) != Some(values.len())
            || n.checked_mul(actions) != Some(legal.len())
            || weights.len() != legal.len()
        {
            return Err(invalid());
        }
        // Keep small states together. Cap each allocation so one surviving row cannot retain an entire batch of large images.
        let block_rows = if stride <= 1024 {
            64 * 1024 / stride
        } else {
            1
        };
        let mut block = bytes::Bytes::new();
        for (i, &id) in ids.iter().enumerate() {
            if block.is_empty() {
                let end = (i + block_rows).min(n);
                block = bytes::Bytes::copy_from_slice(&states[i * stride..end * stride]);
            }
            let slots = i * actions..(i + 1) * actions;
            append(Decoded {
                state: State::Array(block.split_to(stride)),
                player: id as usize,
                value: &values[i * players..(i + 1) * players],
                weights: &weights[slots.clone()],
                legal: &legal[slots],
                chance: chance.is_some_and(|c| c[i] != 0),
            });
        }
        Ok(())
    }

    pub(super) fn predict(
        self,
        callback: &Py<PyAny>,
        queries: &[Expansion<'_, State>],
        out: &mut TransitionBatch<State>,
    ) -> PyResult<()> {
        let n = queries.len();
        let mut meta = Vec::with_capacity(n.checked_mul(3).ok_or_else(invalid)?);
        meta.extend(queries.iter().map(|q| q.action as u32));
        meta.extend(queries.iter().map(|q| q.row as u32));
        meta.extend(queries.iter().map(|q| q.visit));
        Python::attach(|py| {
            let states =
                PyBytes::new_with(py, n.checked_mul(self.stride).ok_or_else(invalid)?, |buf| {
                    for (q, row) in queries.iter().zip(buf.chunks_exact_mut(self.stride)) {
                        let State::Array(state) = q.state else {
                            return Err(invalid());
                        };
                        row.copy_from_slice(state);
                    }
                    Ok(())
                })?;
            let result = callback.bind(py).call1((states, bytes(py, &meta)))?;
            let (inputs, reward, discount): Reply<'_> = result.extract()?;
            let rewards = column::<f64>(reward).map_err(error)?;
            let discounts = column::<f64>(discount).map_err(error)?;
            if n.checked_mul(self.players) != Some(rewards.len()) || discounts.len() != n {
                return Err(invalid());
            }
            let mut rows = rewards.chunks_exact(self.players).zip(discounts.iter());
            self.decode(n, inputs, |child| {
                if let Some((reward, &discount)) = rows.next() {
                    out.push_slices(
                        child.state,
                        child.player,
                        child.chance,
                        child.value,
                        priors(child.weights, child.legal),
                        reward,
                        discount,
                    );
                }
            })
        })
    }
}
