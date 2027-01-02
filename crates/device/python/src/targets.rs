//! Contiguous scalar root targets without a Python object per action.

use super::{
    error, readback,
    returns::{NativeTraces, column},
    validate_backend,
};
use arbolearn::root::Rule;
use arbolearn_device::{DecisionBatch, Error, RootReadout, TargetColumns, TraceSteps, VTraceSteps};
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::Arc;

use super::forest::NativeDecisions;
#[cfg(feature = "cuda")]
use super::forest::dlpack;
mod critic;
mod input;
mod preparation;
#[cfg(feature = "cuda")]
pub(crate) mod staging;
mod stream;

mod recording;
pub(super) use recording::{Decisions, Recorded, with_actions, with_decisions};

enum Recording<'a> {
    Actions(TraceSteps<'a>),
    States(VTraceSteps<'a>, Option<f64>),
}

type Inputs = (
    usize,
    PyBuffer<f64>,
    Option<PyBuffer<u32>>,
    Option<PyBuffer<u8>>,
    Option<usize>,
    Option<PyBuffer<f64>>,
);

type Packed<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

pub(super) type Options = (Option<f64>, Option<f64>, Option<usize>, bool);

type Column = Arc<Vec<f64>>;

struct Cpu {
    actions: usize,
    scores: Column,
    critic: Option<Column>,
    selector_checked: bool,
    visits: Option<Vec<u32>>,
    mask: Option<Arc<Vec<bool>>>,
}

impl Cpu {
    // A reusable snapshot has already checked every live selector.
    // Visit counts and uniform exploration fix the policy independently
    // of that column. Keep the pair for all other rules, and for a
    // one-shot read that still owes the caller full validation.
    fn columns(&self, rule: Rule) -> (&Column, Option<&Column>) {
        if self.selector_checked
            && !input::uses_selector(Some(rule))
            && let Some(q) = &self.critic
        {
            (q, None)
        } else {
            (&self.scores, self.critic.as_ref())
        }
    }

    fn view(&self, rule: Rule, workers: usize) -> RootReadout<'_> {
        let (scores, critic) = self.columns(rule);
        RootReadout {
            actions: self.actions,
            scores,
            critic: critic.map(|column| column.as_slice()),
            visits: self.visits.as_deref(),
            eligible: self.mask.as_deref().map(Vec::as_slice),
            rule,
            workers,
        }
    }
}

enum Backend {
    Cpu(Cpu),
    #[cfg(feature = "cuda")]
    Cuda(Box<std::sync::Mutex<arbolearn_device::cuda::CudaRootBatch>>),
}

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(crate) struct NativeRootBatch {
    backend: Backend,
    counted: bool,
}

pub(super) fn rule(counted: bool, use_visits: bool, options: Options) -> PyResult<Rule> {
    let rule = match (use_visits, options) {
        (false, (epsilon, None, None, false)) => Rule::EpsilonGreedy(epsilon.unwrap_or_default()),
        (false, (None, Some(t), None, false)) => Rule::Boltzmann(t),
        (false, (None, None, Some(k), false)) => Rule::Elite(k),
        (false, (None, None, None, true)) => Rule::Argmax,
        (true, (None, None, None, false)) if counted => Rule::Visits,
        _ => return Err(error(Error::Config)),
    };
    Ok(rule)
}

impl NativeRootBatch {
    fn attach(
        &self,
        recording: Recording<'_>,
        rule: Rule,
        workers: usize,
    ) -> Result<NativeTraces, Error> {
        match &self.backend {
            Backend::Cpu(cpu) => {
                let view = cpu.view(rule, workers);
                match recording {
                    Recording::Actions(path) => path.from_roots(view),
                    Recording::States(path, Some(gamma)) => path.advantages_from_roots(view, gamma),
                    Recording::States(path, None) => path.from_roots(view),
                }
                .map(NativeTraces::cpu)
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda(device) => {
                if workers != 1 {
                    return Err(Error::Config);
                }
                let mut batch = device
                    .lock()
                    .map_err(|_| Error::Device("unavailable CUDA workspace".into()))?;
                match recording {
                    Recording::Actions(path) => batch.traces(path, rule),
                    Recording::States(path, None) => batch.vtrace(path, rule),
                    Recording::States(path, Some(gamma)) => batch.advantages(path, rule, gamma),
                }
                .map(NativeTraces::cuda)
            }
        }
    }

    pub(super) fn from_search(
        columns: arbolearn_device::Columns,
        player: usize,
    ) -> Result<Self, Error> {
        columns.into_root_scores(player).map(Self::from_scores)
    }

    pub(super) fn from_scores(data: arbolearn_device::RootScores) -> Self {
        Self {
            backend: Backend::Cpu(Cpu {
                actions: data.actions,
                scores: Arc::new(data.scores),
                selector_checked: false,
                visits: Some(data.visits),
                mask: Some(Arc::new(data.eligible)),
                critic: None,
            }),
            counted: true,
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn cuda(batch: arbolearn_device::cuda::CudaRootBatch, counted: bool) -> Self {
        Self {
            backend: Backend::Cuda(Box::new(std::sync::Mutex::new(batch))),
            counted,
        }
    }
}

#[pymethods]
impl NativeRootBatch {
    #[new]
    #[pyo3(signature = (actions, scores, visits, mask, cuda, critic=None))]
    fn new(
        py: Python<'_>,
        actions: usize,
        scores: PyBuffer<f64>,
        visits: Option<PyBuffer<u32>>,
        mask: Option<PyBuffer<u8>>,
        cuda: Option<usize>,
        critic: Option<PyBuffer<f64>>,
    ) -> PyResult<Self> {
        Self::snapshot(py, (actions, scores, visits, mask, cuda, critic), None)
    }

    // A single read can discard the selector after validation when visits
    // fix the policy. A reusable batch always retains both columns.
    #[staticmethod]
    fn once<'py>(
        py: Python<'py>,
        inputs: Inputs,
        options: Options,
        workers: usize,
        full: bool,
    ) -> PyResult<Packed<'py>> {
        let (actions, scores, visits, mask, cuda, critic) = inputs;
        let counted = visits.is_some();
        validate_backend(workers, cuda)?;
        // Dispatch with the scheduler's actual limit. A requested pool
        // on a pinned CPU still needs the borrowed serial reductions.
        let workers = arbolearn_device::cpu_worker_limit(workers);
        let requested = rule(counted, counted, options)?;
        if actions > 0 {
            requested
                .validate(actions)
                .map_err(|_| error(Error::Config))?;
        }
        let view = || {
            input::Source::view(
                py,
                actions,
                &scores,
                visits.as_ref(),
                mask.as_ref(),
                critic.as_ref(),
                input::uses_selector(Some(requested)),
            )
        };
        #[cfg(feature = "cuda")]
        if let Some(device) = cuda
            && staging::stream(&scores)
            && let Some(source) = view()?
        {
            if full {
                let result = source.targets(py, device, requested).map_err(error)?;
                return Ok((
                    readback::export(py, result.policy)?,
                    readback::export(py, result.value)?,
                ));
            }
            let result = source.values(py, device, requested).map_err(error)?;
            return Ok((py.None().into_bound(py), readback::export(py, result)?));
        }
        if cuda.is_none()
            && !full
            && stream::direct_maximum(
                workers,
                actions,
                scores.item_count(),
                requested,
                critic.is_some(),
            )
            && let Some(source) = view()?
            && let Some(mask) = source.flags
        {
            let values = source.maxima(mask).map_err(error)?;
            return Ok((py.None().into_bound(py), readback::reals(py, values)?));
        }
        // For wide single-table expectations on NEON, the snapshot
        // touches more bytes than the reduction itself. With only a few
        // workers, decode each borrowed row once on the caller. Dense
        // targets still benefit from parallel stores and division.
        let single_pass = cfg!(all(target_arch = "aarch64", target_feature = "neon"))
            && workers <= 4
            && critic.is_none()
            && !full
            && actions >= 32;
        let direct_visits =
            (workers == 1 || single_pass) && requested == Rule::Visits && actions >= 8;
        if cuda.is_none()
            && (direct_visits
                || stream::worthwhile(
                    workers,
                    actions,
                    scores.item_count(),
                    critic.is_some(),
                    full,
                    requested,
                ))
            && let Some(source) = view()?
        {
            let result = if direct_visits && let Some(ns) = source.counts {
                source.visits(ns, full)
            } else {
                source.cpu_targets(requested, workers, full)
            }
            .map_err(error)?;
            let policy = if full {
                readback::reals(py, result.policy)?
            } else {
                py.None().into_bound(py)
            };
            return Ok((policy, readback::reals(py, result.value)?));
        }
        let batch = Self::snapshot(
            py,
            (actions, scores, visits, mask, cuda, critic),
            Some(requested),
        )?;
        batch.run(py, counted, options, workers, full)
    }

    #[cfg(feature = "cuda")]
    fn cuda_targets(
        &self,
        py: Python<'_>,
        use_visits: bool,
        options: Options,
    ) -> PyResult<(dlpack::Tensor, dlpack::Tensor)> {
        let rule = rule(self.counted, use_visits, options)?;
        let matrices = py
            .detach(|| match &self.backend {
                Backend::Cpu(_) => Ok(None),
                Backend::Cuda(device) => device
                    .lock()
                    .map_err(|_| Error::Device("unavailable CUDA workspace".into()))?
                    .target_matrices(rule)
                    .map(Some),
            })
            .map_err(error)?;
        dlpack::pair(matrices, true)
    }

    fn prepare(
        &self,
        py: Python<'_>,
        use_visits: bool,
        options: Options,
        workers: usize,
    ) -> PyResult<NativeDecisions> {
        self.single_policy(py, use_visits, options, workers)
    }

    fn prepare_many(
        &self,
        py: Python<'_>,
        options: Vec<(bool, Options, usize)>,
    ) -> PyResult<Vec<NativeDecisions>> {
        self.policies(py, options)
    }

    fn traces(
        &self,
        py: Python<'_>,
        use_visits: bool,
        options: Options,
        workers: usize,
        lanes: usize,
        inputs: Recorded<'_>,
    ) -> PyResult<NativeTraces> {
        let rule = rule(self.counted, use_visits, options)?;
        py.detach(|| {
            with_actions(lanes, inputs, |steps| {
                self.attach(Recording::Actions(steps), rule, workers)
            })
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (use_visits, options, workers, lanes, inputs, gamma=None))]
    fn vtrace(
        &self,
        py: Python<'_>,
        use_visits: bool,
        options: Options,
        workers: usize,
        lanes: usize,
        inputs: Decisions<'_>,
        gamma: Option<f64>,
    ) -> PyResult<NativeTraces> {
        let rule = rule(self.counted, use_visits, options)?;
        py.detach(|| {
            with_decisions(lanes, inputs, |steps| {
                self.attach(Recording::States(steps, gamma), rule, workers)
            })
        })
        .map_err(error)
    }

    // A single call on the CPU gathers only probabilities read by the scan.
    // CUDA can reuse its existing device-side assembly without a host transfer.
    fn scan<'py>(
        &self,
        py: Python<'py>,
        request: (bool, Options, usize),
        lanes: usize,
        inputs: &Bound<'_, PyAny>,
        settings: (f64, f64, Option<bool>),
    ) -> PyResult<Bound<'py, PyAny>> {
        let (visits, options, workers) = request;
        let (gamma, decay, state) = settings;
        let selected = rule(self.counted, visits, options)?;
        match &self.backend {
            Backend::Cpu(cpu) => {
                let view = cpu.view(selected, workers);
                let data = if let Some(centered) = state {
                    let inputs: Decisions<'_> = inputs.extract()?;
                    py.detach(|| {
                        with_decisions(lanes, inputs, |steps| {
                            if centered {
                                view.advantage_returns(steps, gamma, decay)
                            } else {
                                view.returns(steps, gamma, decay)
                            }
                        })
                    })
                } else {
                    let inputs: Recorded<'_> = inputs.extract()?;
                    py.detach(|| {
                        with_actions(lanes, inputs, |steps| {
                            view.action_returns(steps, gamma, decay)
                        })
                    })
                }
                .map_err(error)?;
                readback::reals(py, data)
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda(_) => {
                let batch = if let Some(centered) = state {
                    self.vtrace(
                        py,
                        visits,
                        options,
                        workers,
                        lanes,
                        inputs.extract()?,
                        centered.then_some(gamma),
                    )?
                } else {
                    self.traces(py, visits, options, workers, lanes, inputs.extract()?)?
                };
                batch.run(
                    py,
                    if state == Some(true) { 1. } else { gamma },
                    decay,
                    false,
                )
            }
        }
    }

    fn run<'py>(
        &self,
        py: Python<'py>,
        use_visits: bool,
        options: Options,
        workers: usize,
        full: bool,
    ) -> PyResult<Packed<'py>> {
        let rule = rule(self.counted, use_visits, options)?;
        match &self.backend {
            Backend::Cpu(cpu) => {
                let view = cpu.view(rule, workers);
                let q = view.scores;
                let mut values = Vec::new();
                // The new bytes object stays private while detached. Only use its allocation as a typed slice if the address is suitably aligned.
                let pi = PyBytes::new_with(py, if full { size_of_val(q) } else { 0 }, |output| {
                    values = py
                        .detach(|| {
                            if !full {
                                return view.values();
                            }
                            if let Ok(pi) = bytemuck::try_cast_slice_mut(output) {
                                return view.write_policy(pi);
                            }
                            let result = view.targets()?;
                            output.copy_from_slice(bytemuck::cast_slice(&result.policy));
                            Ok(result.value)
                        })
                        .map_err(error)?;
                    Ok(())
                })?;
                Ok((pi.into_any(), readback::reals(py, values)?))
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda(device) => {
                let (pi, value) = py
                    .detach(|| {
                        if workers != 1 {
                            return Err(Error::Config);
                        }
                        let mut batch = device
                            .lock()
                            .map_err(|_| Error::Device("unavailable CUDA workspace".into()))?;
                        if full {
                            let result = batch.read(rule)?;
                            Ok((Some(result.policy), result.value))
                        } else {
                            Ok((None, batch.read_values(rule)?))
                        }
                    })
                    .map_err(error)?;
                let policy = match pi {
                    Some(column) => readback::export(py, column)?,
                    None => py.None().into_bound(py),
                };
                Ok((policy, readback::export(py, value)?))
            }
        }
    }
}
