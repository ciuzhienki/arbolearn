//! Keep the same immutable trajectory on the backend where it is read.

use super::{
    Decisions, DecisionsBackend, NativeDecisions, NativeTraces, Recorded, error, readback,
    with_actions, with_decisions,
};
use arbolearn_device::DecisionSteps;
use pyo3::prelude::*;

enum Backend {
    Cpu(DecisionSteps),
    #[cfg(feature = "cuda")]
    Cuda(arbolearn_device::cuda::CudaVTraceSteps),
}

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(super) struct Recording(Backend);

impl Recording {
    pub(super) fn copy_from(
        source: &NativeDecisions,
        py: Python<'_>,
        lanes: usize,
        inputs: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        match &source.0 {
            DecisionsBackend::Cpu(batch, _) => {
                let inputs: Decisions<'_> = inputs.extract()?;
                py.detach(|| with_decisions(lanes, inputs, |steps| batch.record(steps)))
                    .map(Backend::Cpu)
            }
            #[cfg(feature = "cuda")]
            DecisionsBackend::Cuda(batch) => {
                let steps = super::upload::pack(batch, lanes, inputs)?;
                py.detach(|| batch.record(steps)).map(Backend::Cuda)
            }
        }
        .map(Self)
        .map_err(error)
    }
}

#[pymethods]
impl Recording {
    #[getter]
    fn payload_bytes(&self) -> usize {
        match &self.0 {
            Backend::Cpu(_) => 0,
            #[cfg(feature = "cuda")]
            Backend::Cuda(data) => data.payload_bytes(),
        }
    }

    fn returns<'py>(
        &self,
        py: Python<'py>,
        source: &NativeDecisions,
        gamma: f64,
        decay: f64,
        centered: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        match (&self.0, &source.0) {
            (Backend::Cpu(data), DecisionsBackend::Cpu(batch, workers)) => {
                let x = py
                    .detach(|| {
                        if centered {
                            data.advantage_returns(batch, gamma, decay, *workers)
                        } else {
                            data.returns(batch, gamma, decay, *workers)
                        }
                    })
                    .map_err(error)?;
                readback::reals(py, x)
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(data), DecisionsBackend::Cuda(labels)) => {
                let x = py
                    .detach(|| {
                        if centered {
                            data.read_advantages(labels, gamma, decay)
                        } else {
                            data.read_returns(labels, gamma, decay)
                        }
                    })
                    .map_err(error)?;
                readback::export(py, x)
            }
            #[cfg(feature = "cuda")]
            _ => Err(error(arbolearn_device::Error::Config)),
        }
    }

    #[pyo3(signature = (source, gamma=None))]
    fn vtrace(
        &self,
        py: Python<'_>,
        source: &NativeDecisions,
        gamma: Option<f64>,
    ) -> PyResult<NativeTraces> {
        py.detach(|| match (&self.0, &source.0) {
            (Backend::Cpu(data), DecisionsBackend::Cpu(batch, workers)) => match gamma {
                None => batch.vtrace(data.as_steps(), *workers),
                Some(g) => batch.advantages(data.as_steps(), g, *workers),
            }
            .map(NativeTraces::cpu),
            #[cfg(feature = "cuda")]
            (Backend::Cuda(data), DecisionsBackend::Cuda(labels)) => match gamma {
                None => data.vtrace(labels),
                Some(g) => data.advantages(labels, g),
            }
            .map(NativeTraces::cuda),
            #[cfg(feature = "cuda")]
            _ => Err(arbolearn_device::Error::Config),
        })
        .map_err(error)
    }
}

enum ActionBackend {
    Cpu(arbolearn_device::ActionSteps),
    #[cfg(feature = "cuda")]
    Cuda(arbolearn_device::cuda::CudaActionSteps),
}

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(super) struct ActionRecording(ActionBackend);

impl ActionRecording {
    pub(super) fn copy_from(
        source: &NativeDecisions,
        py: Python<'_>,
        lanes: usize,
        inputs: Recorded<'_>,
    ) -> PyResult<Self> {
        py.detach(|| {
            with_actions(lanes, inputs, |steps| match &source.0 {
                DecisionsBackend::Cpu(batch, _) => {
                    batch.record_actions(steps).map(ActionBackend::Cpu)
                }
                #[cfg(feature = "cuda")]
                DecisionsBackend::Cuda(batch) => {
                    batch.record_actions(steps).map(ActionBackend::Cuda)
                }
            })
        })
        .map(Self)
        .map_err(error)
    }
}

#[pymethods]
impl ActionRecording {
    #[getter]
    fn payload_bytes(&self) -> usize {
        match &self.0 {
            ActionBackend::Cpu(_) => 0,
            #[cfg(feature = "cuda")]
            ActionBackend::Cuda(data) => data.payload_bytes(),
        }
    }

    fn returns<'py>(
        &self,
        py: Python<'py>,
        source: &NativeDecisions,
        gamma: f64,
        decay: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        match (&self.0, &source.0) {
            (ActionBackend::Cpu(data), DecisionsBackend::Cpu(labels, workers)) => {
                let x = py
                    .detach(|| data.returns(labels, gamma, decay, *workers))
                    .map_err(error)?;
                readback::reals(py, x)
            }
            #[cfg(feature = "cuda")]
            (ActionBackend::Cuda(data), DecisionsBackend::Cuda(labels)) => {
                let x = py
                    .detach(|| data.read_returns(labels, gamma, decay))
                    .map_err(error)?;
                readback::export(py, x)
            }
            #[cfg(feature = "cuda")]
            _ => Err(error(arbolearn_device::Error::Config)),
        }
    }

    fn traces(&self, py: Python<'_>, source: &NativeDecisions) -> PyResult<NativeTraces> {
        py.detach(|| match (&self.0, &source.0) {
            (ActionBackend::Cpu(data), DecisionsBackend::Cpu(labels, workers)) => labels
                .traces(data.as_steps(), *workers)
                .map(NativeTraces::cpu),
            #[cfg(feature = "cuda")]
            (ActionBackend::Cuda(data), DecisionsBackend::Cuda(labels)) => {
                data.traces(labels).map(NativeTraces::cuda)
            }
            #[cfg(feature = "cuda")]
            _ => Err(arbolearn_device::Error::Config),
        })
        .map_err(error)
    }
}
