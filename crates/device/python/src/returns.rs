//! Borrow numeric buffers while attached. Frozen batches own their data and run independently of the Python interpreter.

use super::{error, readback, validate_backend};
use arbolearn_device::{Error, TraceBatch, TraceColumns, VTraceColumns};
use pyo3::buffer::{PyBuffer, ReadOnlyCell};
use pyo3::prelude::*;
use std::borrow::Cow;

enum Backend {
    Cpu(TraceBatch),
    #[cfg(feature = "cuda")]
    Cuda(
        Box<std::sync::Mutex<arbolearn_device::cuda::CudaTraceBatch>>,
        usize,
    ),
}

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(crate) struct NativeTraces(Backend);

impl NativeTraces {
    fn upload(batch: TraceBatch, _cuda: Option<usize>) -> Self {
        #[cfg(feature = "cuda")]
        if let Some(device) = _cuda {
            return Self::cuda(batch.into_cuda(device));
        }
        Self::cpu(batch)
    }

    pub(super) fn cpu(batch: TraceBatch) -> Self {
        Self(Backend::Cpu(batch))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn cuda(batch: arbolearn_device::cuda::CudaTraceBatch) -> Self {
        let bytes = batch.input_bytes();
        Self(Backend::Cuda(Box::new(std::sync::Mutex::new(batch)), bytes))
    }
}

// Immutable Python bytes can be borrowed while detached. Alignment is not guaranteed by the Python API.
pub(super) fn column<T: bytemuck::Pod>(raw: &[u8]) -> Result<Cow<'_, [T]>, Error> {
    let size = size_of::<T>();
    if size == 0 || !raw.len().is_multiple_of(size) {
        return Err(Error::Dimensions);
    }
    if let Ok(values) = bytemuck::try_cast_slice(raw) {
        return Ok(Cow::Borrowed(values));
    }
    Ok(Cow::Owned(
        raw.chunks_exact(size)
            .map(bytemuck::pod_read_unaligned)
            .collect(),
    ))
}

// Keep these cells attached. The new batch owns its planes before upload.
fn action_values<'a>(
    py: Python<'a>,
    lanes: usize,
    columns: &'a [PyBuffer<f64>],
) -> Result<TraceColumns<'a, ReadOnlyCell<f64>>, Error> {
    let [r, d, v, q, pi, rest @ ..] = columns else {
        return Err(Error::Dimensions);
    };
    if rest.len() > 1 {
        return Err(Error::Dimensions);
    }
    let plane = |x: &'a PyBuffer<f64>| x.as_slice(py).ok_or(Error::Dimensions);
    Ok(TraceColumns {
        lanes,
        rewards: plane(r)?,
        discounts: plane(d)?,
        values: plane(v)?,
        q: plane(q)?,
        target: plane(pi)?,
        behavior: rest.first().map(plane).transpose()?,
    })
}

// A writable exporter can change while detached. Keep the interpreter lock until the slice has been scanned or encoded into owned edges.
fn state_values<'a>(
    py: Python<'a>,
    lanes: usize,
    columns: &'a [PyBuffer<f64>],
    cuts: Option<&'a PyBuffer<u8>>,
) -> Result<VTraceColumns<'a, ReadOnlyCell<f64>, ReadOnlyCell<u8>>, Error> {
    let flags = cuts
        .map(|x| x.as_slice(py).ok_or(Error::Dimensions))
        .transpose()?;
    state_view(lanes, columns, flags, |x| {
        x.as_slice(py).ok_or(Error::Dimensions)
    })
}

// Borrowed and detached calls agree on both layouts. A compact path has
// just one baseline column, including its bootstrap row.
fn state_view<'a, T, N: 'a, F>(
    lanes: usize,
    columns: &'a [T],
    cuts: Option<&'a [F]>,
    plane: impl Fn(&'a T) -> Result<&'a [N], Error>,
) -> Result<VTraceColumns<'a, N, F>, Error> {
    let [r, d, v, tail @ ..] = columns else {
        return Err(Error::Dimensions);
    };
    let (rewards, discounts, values) = (plane(r)?, plane(d)?, plane(v)?);
    let (values, next_values, probabilities) = match tail {
        [] | [_, _] => {
            let path = VTraceColumns::from_path(lanes, rewards, discounts, values)?;
            (path.values, path.next_values, tail)
        }
        [next, rest @ ..] => (values, plane(next)?, rest),
    };
    let (target, behavior) = match probabilities {
        [] => (None, None),
        [p, m] => (Some(plane(p)?), Some(plane(m)?)),
        _ => return Err(Error::Dimensions),
    };
    Ok(VTraceColumns {
        lanes,
        rewards,
        discounts,
        values,
        next_values,
        target,
        behavior,
        cuts,
    })
}

// Only owned snapshots can be shared between CPU workers. Copy while
// attached, then run the same Rust scan a native caller uses.
#[allow(clippy::too_many_arguments)]
fn parallel_states(
    py: Python<'_>,
    lanes: usize,
    columns: &[PyBuffer<f64>],
    cuts: Option<&PyBuffer<u8>>,
    gamma: f64,
    lambda: f64,
    advantages: bool,
    workers: usize,
) -> PyResult<Vec<f64>> {
    let planes = columns
        .iter()
        .map(|c| {
            c.as_slice(py)
                .ok_or_else(|| error(Error::Dimensions))
                .map(|cells| cells.iter().map(ReadOnlyCell::get).collect::<Vec<_>>())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let flags = cuts
        .map(|m| {
            m.as_slice(py)
                .map(|a| a.iter().map(|x| x.get() != 0).collect::<Vec<_>>())
                .ok_or_else(|| error(Error::Dimensions))
        })
        .transpose()?;
    py.detach(move || {
        let input = state_view(lanes, &planes, flags.as_deref(), |x| Ok(x.as_slice()))?;
        if advantages {
            input.advantages_parallel(gamma, lambda, workers)
        } else {
            input.run_parallel(gamma, lambda, workers)
        }
    })
    .map_err(error)
}

#[pymethods]
impl NativeTraces {
    #[new]
    fn new(
        py: Python<'_>,
        lanes: usize,
        columns: Vec<PyBuffer<f64>>,
        cuda: Option<usize>,
    ) -> PyResult<Self> {
        validate_backend(1, cuda)?;
        let data = action_values(py, lanes, &columns).map_err(error)?;
        #[cfg(feature = "cuda")]
        if let Some(device) = cuda
            && data.rewards.len() >= 16384
        {
            let pool = crate::targets::staging::cache_for(device, true);
            let upload = pool.stage_traces(data, ReadOnlyCell::get).map_err(error)?;
            return py.detach(move || upload.upload().map(Self::cuda).map_err(error));
        }
        let batch = data.prepare_with(ReadOnlyCell::get).map_err(error)?;
        Ok(py.detach(move || Self::upload(batch, cuda)))
    }

    #[staticmethod]
    fn edges(
        py: Python<'_>,
        lanes: usize,
        rewards: PyBuffer<f64>,
        discounts: PyBuffer<f64>,
        cuda: Option<usize>,
    ) -> PyResult<Self> {
        validate_backend(1, cuda)?;
        let batch = TraceBatch::from_edge_columns(
            lanes,
            rewards
                .as_slice(py)
                .ok_or_else(|| error(Error::Dimensions))?,
            discounts
                .as_slice(py)
                .ok_or_else(|| error(Error::Dimensions))?,
            ReadOnlyCell::get,
        )
        .map_err(error)?;
        Ok(py.detach(move || Self::upload(batch, cuda)))
    }

    #[staticmethod]
    fn vtrace(
        py: Python<'_>,
        lanes: usize,
        columns: Vec<PyBuffer<f64>>,
        cuts: Option<PyBuffer<u8>>,
        cuda: Option<usize>,
        centered: Option<f64>,
    ) -> PyResult<Self> {
        validate_backend(1, cuda)?;
        let data = state_values(py, lanes, &columns, cuts.as_ref()).map_err(error)?;
        #[cfg(feature = "cuda")]
        if let Some(device) = cuda
            && (data.rewards.len() >= 32768 || (centered.is_none() && data.rewards.len() >= 4096))
        {
            let pool = crate::targets::staging::cache_for(device, true);
            // Freeze borrowed arrays while attached, then submit once.
            // Chunked submission needs extra host fences while holding
            // the interpreter lock, even if the inputs fit in one slot.
            let upload = pool
                .state_traces(&data, centered, ReadOnlyCell::get, |x| x.get() != 0)
                .map_err(error)?;
            return py.detach(move || upload.upload().map(Self::cuda).map_err(error));
        }
        let batch = match centered {
            Some(gamma) => data.advantage_edges_with(gamma, ReadOnlyCell::get, |x| x.get() != 0),
            None => data.prepare_with(ReadOnlyCell::get, |x| x.get() != 0),
        }
        .map_err(error)?;
        Ok(py.detach(move || Self::upload(batch, cuda)))
    }

    #[staticmethod]
    #[pyo3(signature = (lanes, columns, cuts, gamma, trace_decay, advantages, workers=1))]
    #[allow(clippy::too_many_arguments)]
    fn scan_states<'py>(
        py: Python<'py>,
        lanes: usize,
        columns: Vec<PyBuffer<f64>>,
        cuts: Option<PyBuffer<u8>>,
        gamma: f64,
        trace_decay: f64,
        advantages: bool,
        workers: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        if workers == 0 {
            return Err(error(Error::Config));
        }
        if workers > 1 && lanes >= 32 && columns.first().is_some_and(|b| b.item_count() >= 32768) {
            let result = parallel_states(
                py,
                lanes,
                &columns,
                cuts.as_ref(),
                gamma,
                trace_decay,
                advantages,
                workers,
            )?;
            return readback::reals(py, result);
        }
        let data = state_values(py, lanes, &columns, cuts.as_ref()).map_err(error)?;
        readback::scan(py, data.rewards.len(), |out| {
            if advantages {
                data.write_advantages_with(gamma, trace_decay, out, ReadOnlyCell::get, |x| {
                    x.get() != 0
                })
            } else {
                data.write_into_with(gamma, trace_decay, out, ReadOnlyCell::get, |x| x.get() != 0)
            }
        })
    }

    #[staticmethod]
    fn scan<'py>(
        py: Python<'py>,
        lanes: usize,
        columns: Vec<PyBuffer<f64>>,
        gamma: f64,
        trace_decay: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let data = action_values(py, lanes, &columns).map_err(error)?;
        readback::scan(py, data.rewards.len(), |out| {
            data.write_into_with(gamma, trace_decay, out, ReadOnlyCell::get)
        })
    }

    #[getter]
    fn input_bytes(&self) -> usize {
        match &self.0 {
            Backend::Cpu(batch) => batch.input_bytes(),
            #[cfg(feature = "cuda")]
            Backend::Cuda(_, bytes) => *bytes,
        }
    }

    #[pyo3(signature = (gamma, trace_decay, compensated = false))]
    pub(super) fn run<'py>(
        &self,
        py: Python<'py>,
        gamma: f64,
        trace_decay: f64,
        compensated: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        match &self.0 {
            Backend::Cpu(batch) => {
                let (steps, lanes) = batch.shape();
                readback::scan(py, steps * lanes, |out| {
                    py.detach(|| {
                        if compensated {
                            batch.write_compensated(gamma, trace_decay, out)
                        } else {
                            batch.write_into(gamma, trace_decay, out)
                        }
                    })
                })
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda(batch, _) => {
                let column = py
                    .detach(|| {
                        let mut device = batch
                            .lock()
                            .map_err(|_| Error::Device("unavailable CUDA workspace".into()))?;
                        if compensated {
                            device.read_compensated(gamma, trace_decay)
                        } else {
                            device.read(gamma, trace_decay)
                        }
                    })
                    .map_err(error)?;
                super::readback::export(py, column)
            }
        }
    }
}
