//! A retained numeric workspace. Release the interpreter while waiting for another pass.

use super::{
    Packed, error, readback,
    returns::NativeTraces,
    targets::{Decisions, NativeRootBatch, Options, Recorded, rule, with_actions, with_decisions},
};
use arbolearn::root::{ChanceBackup, TreeRule};
use arbolearn_device::{DecisionBatch, Error, Forest, VectorTargets};
use pyo3::prelude::*;
use std::sync::Mutex;

#[cfg(feature = "cuda")]
pub(crate) mod dlpack;
mod recording;
#[cfg(feature = "cuda")]
mod upload;

enum Labels {
    Cpu(VectorTargets),
    #[cfg(feature = "cuda")]
    Cuda(VectorTargets<arbolearn_device::cuda::HostColumn>),
}

pub(super) type PackedLabels<'py> = (usize, Bound<'py, PyAny>, Bound<'py, PyAny>);

enum Backend {
    Cpu(Box<Forest>, usize),
    #[cfg(feature = "cuda")]
    Cuda(Box<arbolearn_device::cuda::CudaForest>),
}

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(crate) struct NativeForest {
    backend: Mutex<Backend>,
    #[pyo3(get)]
    tree_bytes: usize,
}

impl NativeForest {
    pub(super) fn cpu(forest: Forest, workers: usize) -> Self {
        Self {
            tree_bytes: forest.tree_bytes(),
            backend: Mutex::new(Backend::Cpu(Box::new(forest), workers)),
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn cuda(forest: arbolearn_device::cuda::CudaForest) -> Self {
        Self {
            tree_bytes: forest.tree_bytes(),
            backend: Mutex::new(Backend::Cuda(Box::new(forest))),
        }
    }

    fn with<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Backend) -> Result<T, Error> + Send,
    ) -> PyResult<T> {
        py.detach(|| {
            let mut backend = self
                .backend
                .lock()
                .map_err(|_| Error::Device("unavailable forest".into()))?;
            f(&mut backend)
        })
        .map_err(error)
    }
}

type Interior = (bool, Options, bool, bool, f64, bool, Option<u32>, bool);

fn tree_rule(
    (
        use_visits,
        options,
        complete_chance,
        keep_prediction,
        trace_decay,
        prior_coverage,
        horizon,
        empirical_backup,
    ): Interior,
) -> PyResult<TreeRule> {
    Ok(TreeRule {
        decision: rule(true, use_visits, options)?.into(),
        chance: if complete_chance {
            ChanceBackup::Predicted
        } else {
            ChanceBackup::Observed
        },
        keep_prediction,
        prior_coverage,
        trace_decay,
        empirical_backup,
        horizon: horizon
            .map(|n| std::num::NonZeroU32::new(n).ok_or_else(|| error(Error::Config)))
            .transpose()?,
    })
}

#[pymethods]
impl NativeForest {
    fn original<'py>(&self, py: Python<'py>) -> PyResult<Packed<'py>> {
        let result = self.with(py, |backend| match backend {
            Backend::Cpu(forest, _) => Ok(forest.shared_columns()),
            #[cfg(feature = "cuda")]
            Backend::Cuda(forest) => forest.columns().map(std::sync::Arc::new),
        })?;
        readback::shared(py, result)
    }

    fn targets<'py>(
        &self,
        py: Python<'py>,
        interior: Interior,
        root: (bool, Options),
    ) -> PyResult<PackedLabels<'py>> {
        let inner = tree_rule(interior)?;
        let outer = rule(true, root.0, root.1)?;
        let labels = self.with(py, |backend| match backend {
            Backend::Cpu(forest, workers) => forest
                .targets_parallel(inner, outer, *workers)
                .map(Labels::Cpu),
            #[cfg(feature = "cuda")]
            Backend::Cuda(forest) => forest.read_targets(inner, outer).map(Labels::Cuda),
        })?;
        Ok(match labels {
            Labels::Cpu(result) => (
                result.players,
                readback::reals(py, result.policy)?,
                readback::reals(py, result.value)?,
            ),
            #[cfg(feature = "cuda")]
            Labels::Cuda(result) => (
                result.players,
                readback::export(py, result.policy)?,
                readback::export(py, result.value)?,
            ),
        })
    }

    #[cfg(feature = "cuda")]
    #[pyo3(signature = (rules=None))]
    fn cuda_targets(
        &self,
        py: Python<'_>,
        rules: Option<(Interior, (bool, Options))>,
    ) -> PyResult<(dlpack::Tensor, dlpack::Tensor)> {
        let rules = rules
            .map(|(inner, (counted, options))| {
                Ok::<_, PyErr>((tree_rule(inner)?, rule(true, counted, options)?))
            })
            .transpose()?;
        let matrices = self.with(py, |backend| match backend {
            Backend::Cpu(..) => Ok(None),
            Backend::Cuda(forest) => match rules {
                Some((inner, outer)) => forest.target_matrices(inner, outer).map(Some),
                None => forest.improved_matrices().map(Some),
            },
        })?;
        dlpack::pair(matrices, false)
    }

    fn improved_decisions(&self, py: Python<'_>) -> PyResult<NativeDecisions> {
        self.with(py, |backend| match backend {
            Backend::Cpu(forest, workers) => forest
                .improved_decisions()
                .map(|batch| NativeDecisions::cpu(batch, *workers)),
            #[cfg(feature = "cuda")]
            Backend::Cuda(forest) => forest.improved_decisions().map(NativeDecisions::cuda),
        })
    }

    fn decisions(
        &self,
        py: Python<'_>,
        interior: Interior,
        root: (bool, Options),
    ) -> PyResult<NativeDecisions> {
        let inner = tree_rule(interior)?;
        let outer = rule(true, root.0, root.1)?;
        self.with(py, |backend| match backend {
            Backend::Cpu(forest, workers) => {
                let labels = forest.decisions_parallel(inner, outer, *workers)?;
                Ok(NativeDecisions::cpu(labels, *workers))
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda(forest) => {
                let labels = forest.decisions(inner, outer)?;
                Ok(NativeDecisions::cuda(labels))
            }
        })
    }

    fn revalue(
        &self,
        py: Python<'_>,
        player: usize,
        options: Interior,
    ) -> PyResult<NativeRootBatch> {
        let interior = tree_rule(options)?;
        self.with(py, |backend| match backend {
            Backend::Cpu(forest, workers) => forest
                .revalue_parallel(player, interior, *workers)
                .map(NativeRootBatch::from_scores),
            #[cfg(feature = "cuda")]
            Backend::Cuda(forest) => forest
                .revalue(player, interior)
                .map(|batch| NativeRootBatch::cuda(batch, true)),
        })
    }
}

enum DecisionsBackend {
    Cpu(Box<DecisionBatch<arbolearn_device::SharedColumn>>, usize),
    #[cfg(feature = "cuda")]
    Cuda(Box<arbolearn_device::cuda::CudaDecisionBatch>),
}

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(crate) struct NativeDecisions(DecisionsBackend);

impl NativeDecisions {
    pub(super) fn cpu(labels: DecisionBatch, workers: usize) -> Self {
        Self::shared(labels.into_shared(), workers)
    }

    fn shared(labels: DecisionBatch<arbolearn_device::SharedColumn>, workers: usize) -> Self {
        Self(DecisionsBackend::Cpu(Box::new(labels), workers))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn cuda(labels: arbolearn_device::cuda::CudaDecisionBatch) -> Self {
        Self(DecisionsBackend::Cuda(Box::new(labels)))
    }
}

#[pymethods]
impl NativeDecisions {
    fn with_critic(&self, py: Python<'_>, critic: &NativeRootBatch) -> PyResult<Self> {
        py.detach(|| match &self.0 {
            DecisionsBackend::Cpu(policy, workers) => critic
                .attach_cpu(policy, *workers)
                .map(|b| Self::shared(b, *workers)),
            #[cfg(feature = "cuda")]
            DecisionsBackend::Cuda(policy) => critic
                .apply_cuda(
                    policy,
                    arbolearn_device::cuda::CudaDecisionBatch::with_critic,
                )
                .map(Self::cuda),
        })
        .map_err(error)
    }

    fn critic_values<'py>(
        &self,
        py: Python<'py>,
        critic: &NativeRootBatch,
    ) -> PyResult<Bound<'py, PyAny>> {
        match &self.0 {
            DecisionsBackend::Cpu(policy, workers) => {
                let data = py
                    .detach(|| critic.evaluate_cpu(policy, *workers))
                    .map_err(error)?;
                readback::reals(py, data)
            }
            #[cfg(feature = "cuda")]
            DecisionsBackend::Cuda(policy) => {
                let data = py
                    .detach(|| {
                        // Release the workspace lock before waiting for the result.
                        critic
                            .apply_cuda(
                                policy,
                                arbolearn_device::cuda::CudaDecisionBatch::critic_values,
                            )?
                            .read()
                    })
                    .map_err(error)?;
                readback::export(py, data)
            }
        }
    }

    fn record_actions(
        &self,
        py: Python<'_>,
        lanes: usize,
        inputs: Recorded<'_>,
    ) -> PyResult<recording::ActionRecording> {
        recording::ActionRecording::copy_from(self, py, lanes, inputs)
    }

    fn action_returns<'py>(
        &self,
        py: Python<'py>,
        lanes: usize,
        inputs: Recorded<'_>,
        gamma: f64,
        decay: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        match &self.0 {
            DecisionsBackend::Cpu(batch, workers) => {
                let data = py
                    .detach(|| {
                        with_actions(lanes, inputs, |steps| {
                            batch.action_returns(steps, gamma, decay, *workers)
                        })
                    })
                    .map_err(error)?;
                readback::reals(py, data)
            }
            #[cfg(feature = "cuda")]
            DecisionsBackend::Cuda(batch) => {
                let data = py
                    .detach(|| {
                        with_actions(lanes, inputs, |steps| {
                            batch.read_action_returns(steps, gamma, decay)
                        })
                    })
                    .map_err(error)?;
                readback::export(py, data)
            }
        }
    }

    fn traces(&self, py: Python<'_>, lanes: usize, inputs: Recorded<'_>) -> PyResult<NativeTraces> {
        py.detach(|| {
            with_actions(lanes, inputs, |steps| match &self.0 {
                DecisionsBackend::Cpu(batch, workers) => {
                    batch.traces(steps, *workers).map(NativeTraces::cpu)
                }
                #[cfg(feature = "cuda")]
                DecisionsBackend::Cuda(batch) => batch.traces(steps).map(NativeTraces::cuda),
            })
        })
        .map_err(error)
    }

    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        match &self.0 {
            DecisionsBackend::Cpu(t, _) => t.shape(),
            #[cfg(feature = "cuda")]
            DecisionsBackend::Cuda(t) => t.shape(),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_targets(
        &self,
        py: Python<'_>,
        scalar: bool,
    ) -> PyResult<(dlpack::Tensor, dlpack::Tensor)> {
        let DecisionsBackend::Cuda(batch) = &self.0 else {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "expected CUDA decisions",
            ));
        };
        let matrices = py.detach(|| batch.copy_matrices()).map_err(error)?;
        dlpack::pair(Some(matrices), scalar)
    }

    fn targets<'py>(&self, py: Python<'py>) -> PyResult<PackedLabels<'py>> {
        match &self.0 {
            DecisionsBackend::Cpu(labels, _) => readback::labels(py, labels.labels()),
            #[cfg(feature = "cuda")]
            DecisionsBackend::Cuda(batch) => {
                let labels = py.detach(|| batch.read()).map_err(error)?;
                Ok((
                    labels.players,
                    readback::export(py, labels.policy)?,
                    readback::export(py, labels.value)?,
                ))
            }
        }
    }

    #[getter]
    fn on_device(&self) -> bool {
        match &self.0 {
            DecisionsBackend::Cpu(_, _) => false,
            #[cfg(feature = "cuda")]
            DecisionsBackend::Cuda(_) => true,
        }
    }

    fn record(
        &self,
        py: Python<'_>,
        lanes: usize,
        inputs: &Bound<'_, PyAny>,
    ) -> PyResult<recording::Recording> {
        recording::Recording::copy_from(self, py, lanes, inputs)
    }

    fn returns<'py>(
        &self,
        py: Python<'py>,
        lanes: usize,
        inputs: &Bound<'_, PyAny>,
        gamma: f64,
        decay: f64,
        centered: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        match &self.0 {
            DecisionsBackend::Cpu(batch, workers) => {
                let inputs: Decisions<'_> = inputs.extract()?;
                let data = py
                    .detach(|| {
                        with_decisions(lanes, inputs, |steps| {
                            if centered {
                                batch.advantage_returns(steps, gamma, decay, *workers)
                            } else {
                                batch.returns(steps, gamma, decay, *workers)
                            }
                        })
                    })
                    .map_err(error)?;
                readback::reals(py, data)
            }
            #[cfg(feature = "cuda")]
            DecisionsBackend::Cuda(batch) => {
                let steps = upload::pack(batch, lanes, inputs)?;
                let data = py
                    .detach(|| {
                        if centered {
                            batch.read_advantages(steps, gamma, decay)
                        } else {
                            batch.read_returns(steps, gamma, decay)
                        }
                    })
                    .map_err(error)?;
                readback::export(py, data)
            }
        }
    }

    #[pyo3(signature = (lanes, inputs, gamma=None))]
    fn vtrace(
        &self,
        py: Python<'_>,
        lanes: usize,
        inputs: &Bound<'_, PyAny>,
        gamma: Option<f64>,
    ) -> PyResult<NativeTraces> {
        match &self.0 {
            DecisionsBackend::Cpu(batch, workers) => {
                let inputs: Decisions<'_> = inputs.extract()?;
                py.detach(|| {
                    with_decisions(lanes, inputs, |steps| match gamma {
                        Some(g) => batch.advantages(steps, g, *workers),
                        None => batch.vtrace(steps, *workers),
                    })
                })
                .map(NativeTraces::cpu)
            }
            #[cfg(feature = "cuda")]
            DecisionsBackend::Cuda(batch) => {
                let steps = upload::pack(batch, lanes, inputs)?;
                py.detach(|| match gamma {
                    Some(g) => batch.advantages(steps, g),
                    None => batch.vtrace(steps),
                })
                .map(NativeTraces::cuda)
            }
        }
        .map_err(error)
    }
}
