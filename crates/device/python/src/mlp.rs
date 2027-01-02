//! Own the network in Rust across all callback batches.

use crate::error;
use arbolearn_device::{Error, nn::Mlp};
use pyo3::prelude::*;

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(crate) struct NativeMlp(Mlp);

type Row = (usize, Vec<f64>, Vec<bool>);
type Heads = (Vec<f64>, Vec<Option<f64>>);

#[pymethods]
impl NativeMlp {
    #[new]
    fn new(inputs: usize, actions: usize, players: usize, weights: Vec<f64>) -> PyResult<Self> {
        Mlp::new(inputs, actions, players, weights)
            .map(Self)
            .map_err(error)
    }

    fn predict(&self, py: Python<'_>, rows: Vec<Row>) -> PyResult<Vec<Heads>> {
        py.detach(|| {
            rows.into_iter()
                .enumerate()
                .map(|(state, (player, features, legal))| {
                    self.0
                        .predict((), player, &features, &legal)
                        .map(|p| (p.value, p.priors))
                        .map_err(|e| match e {
                            Error::Model { .. } => Error::Model { state },
                            e => e,
                        })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(error)
    }
}
