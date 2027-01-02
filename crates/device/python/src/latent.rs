//! Keep model buffers separate from each batch of encoded states.

use crate::{NativeTable, backend, error, returns, validate_backend};
use arbolearn::rl::{
    Discrete,
    latent::{Frame, Shape, Weights},
};
use arbolearn_device::{
    TreePrecision,
    nn::{Latent, LatentNetwork},
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::num::NonZeroUsize;

type History = (Vec<f32>, Vec<(usize, f64, Vec<f32>)>, Vec<usize>);
type Snapshot<'a> = (
    usize,
    usize,
    usize,
    bool,
    Option<Vec<f32>>,
    Option<&'a [u8]>,
);
type Encoded = Discrete<arbolearn::rl::latent::State, usize>;
type Prediction = (Vec<f32>, f64, Vec<f32>);

type Update = (Vec<f32>, Option<(usize, f64)>, Vec<usize>);

fn invalid(e: arbolearn::rl::latent::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn weights(snapshot: Snapshot<'_>) -> PyResult<Weights> {
    let (features, hidden, width, gated, parameters, raw) = snapshot;
    let shape = if gated {
        Shape::gated(features, hidden, width)
    } else {
        Shape::new(features, hidden, width)
    }
    .map_err(invalid)?;
    match (parameters, raw) {
        (Some(data), None) => Weights::new(shape, data),
        (None, Some(bytes)) => {
            Weights::from_slice(shape, &returns::column::<f32>(bytes).map_err(error)?)
        }
        _ => {
            return Err(PyValueError::new_err(
                "expected one latent parameter buffer",
            ));
        }
    }
    .map_err(invalid)
}

fn worker_count(workers: usize) -> PyResult<NonZeroUsize> {
    NonZeroUsize::new(workers).ok_or_else(|| PyValueError::new_err("expected positive workers"))
}

fn encode(rows: Vec<History>, weights: &Weights, workers: NonZeroUsize) -> PyResult<Vec<Encoded>> {
    let histories = rows
        .iter()
        .map(|(initial, steps, _)| arbolearn_device::nn::History { initial, steps })
        .collect::<Vec<_>>();
    let states = arbolearn_device::nn::Latent::encode_histories(weights, &histories, workers)
        .map_err(invalid)?;
    Ok(states
        .into_iter()
        .zip(rows)
        .map(|(state, (_, _, legal))| Discrete::new(state, legal))
        .collect())
}

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(crate) struct NativeFrames(Vec<Encoded>);

#[pymethods]
impl NativeFrames {
    fn predictions(&self, py: Python<'_>) -> PyResult<Vec<Prediction>> {
        py.detach(|| predict(&self.0))
    }
}

fn predict(observations: &[Encoded]) -> PyResult<Vec<Prediction>> {
    observations
        .iter()
        .map(|obs| {
            let hidden = obs.state.hidden().to_vec();
            if obs.actions.is_empty() {
                return Ok((hidden, 0., Vec::new()));
            }
            let probabilities = obs
                .state
                .policy(&obs.actions)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((hidden, obs.state.value(), probabilities))
        })
        .collect()
}

enum Network {
    Cpu(LatentNetwork),
    #[cfg(feature = "cuda")]
    Cuda(arbolearn_device::cuda::CudaLatentNetwork),
}

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(crate) struct NativeLatent {
    network: Network,
    workers: NonZeroUsize,
    schedule: Option<String>,
    precision: TreePrecision,
}

impl NativeLatent {
    fn weights(&self) -> &Weights {
        match &self.network {
            Network::Cpu(model) => model.weights(),
            #[cfg(feature = "cuda")]
            Network::Cuda(model) => model.weights(),
        }
    }

    fn bind(&self, rows: Vec<Encoded>) -> PyResult<(NativeTable, NativeFrames)> {
        let backend: Box<dyn backend::Engine> = match &self.network {
            Network::Cpu(network) => {
                let model = network.prepare(&rows).map_err(error)?;
                let configured = match self.schedule.as_deref() {
                    None => model,
                    Some("tree") => model.with_grouped_projections(false),
                    Some("grouped") => model.with_grouped_projections(true),
                    _ => return Err(PyValueError::new_err("unknown CPU schedule")),
                };
                backend::host_model(configured, self.workers.get(), self.precision)
                    .map_err(error)?
            }
            #[cfg(feature = "cuda")]
            Network::Cuda(network) => {
                use arbolearn_device::cuda::LatentSchedule;
                let schedule = match self.schedule.as_deref() {
                    None => None,
                    Some("thread") => Some(LatentSchedule::Thread),
                    Some("warp") => Some(LatentSchedule::Warp),
                    _ => return Err(PyValueError::new_err("unknown CUDA schedule")),
                };
                if self.precision == TreePrecision::F64 {
                    let batch = network.prepare(&rows).map_err(error)?;
                    Box::new(match schedule {
                        Some(mode) => batch.with_schedule(mode).map_err(error)?,
                        None => batch,
                    })
                } else {
                    let mut batch = network.prepare_f32(&rows).map_err(error)?;
                    if self.precision == TreePrecision::F32Compensated {
                        batch = batch.with_compensated_backups();
                    }
                    Box::new(match schedule {
                        Some(mode) => batch.with_schedule(mode).map_err(error)?,
                        None => batch,
                    })
                }
            }
        };
        let table = NativeTable {
            backend,
            width: self.weights().shape().actions(),
            value_shape: None,
        };
        Ok((table, NativeFrames(rows)))
    }
}

#[pymethods]
impl NativeLatent {
    #[new]
    #[pyo3(signature = (snapshot, gamma, workers, cuda, schedule=None, projection_limit=None, tree_precision="f64"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        snapshot: Snapshot<'_>,
        gamma: f64,
        workers: usize,
        cuda: Option<usize>,
        schedule: Option<String>,
        projection_limit: Option<usize>,
        tree_precision: &str,
    ) -> PyResult<Self> {
        let precision = backend::precision(tree_precision)?;
        validate_backend(workers, cuda)?;
        py.detach(move || {
            let mut network = LatentNetwork::new(&weights(snapshot)?, gamma).map_err(error)?;
            if let Some(limit) = projection_limit {
                network = network.with_projection_limit(limit);
            }
            let network = match cuda {
                #[cfg(feature = "cuda")]
                Some(device) => Network::Cuda(network.into_cuda(device)),
                #[cfg(not(feature = "cuda"))]
                Some(_) => return Err(PyValueError::new_err("build with the cuda feature")),
                None => Network::Cpu(network),
            };
            Ok(Self {
                network,
                workers: worker_count(workers)?,
                schedule,
                precision,
            })
        })
    }

    #[staticmethod]
    fn predict(
        py: Python<'_>,
        rows: Vec<History>,
        snapshot: Snapshot<'_>,
        workers: usize,
    ) -> PyResult<Vec<Prediction>> {
        py.detach(move || predict(&encode(rows, &weights(snapshot)?, worker_count(workers)?)?))
    }

    fn prepare(&self, py: Python<'_>, rows: Vec<History>) -> PyResult<(NativeTable, NativeFrames)> {
        py.detach(move || self.bind(encode(rows, self.weights(), self.workers)?))
    }

    fn advance(
        &self,
        py: Python<'_>,
        current: &NativeFrames,
        updates: Vec<Update>,
    ) -> PyResult<(NativeTable, NativeFrames)> {
        py.detach(move || {
            if updates.len() != current.0.len() {
                return Err(PyValueError::new_err("expected one update per lane"));
            }
            let frames = current
                .0
                .iter()
                .zip(&updates)
                .enumerate()
                .map(|(i, (old, (features, step, _)))| {
                    let previous = match step {
                        None => None,
                        Some((action, reward)) if old.actions.contains(action) => {
                            Some((&old.state, *action, *reward))
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "illegal action in lane {i}"
                            )));
                        }
                    };
                    Ok(Frame { features, previous })
                })
                .collect::<PyResult<Vec<_>>>()?;
            let states =
                Latent::encode_frames(self.weights(), &frames, self.workers).map_err(invalid)?;
            let rows = states
                .into_iter()
                .zip(updates)
                .map(|(state, (_, _, legal))| Discrete::new(state, legal))
                .collect();
            self.bind(rows)
        })
    }
}
