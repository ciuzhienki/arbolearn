//! Optional Python bindings for immutable finite and recurrent models. The search runs without the GIL.

use arbolearn_device::{Error, Outcome};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

mod backend;
mod forest;
mod latent;
mod mlp;
mod readback;
mod recurrent;
mod request;
mod returns;
mod table;
mod targets;

use request::{Batch, Request, prepare};
use table::{Network, Node};
type Matrix = Vec<Vec<f64>>;
type Results = (Vec<i64>, Vec<Vec<u32>>, Matrix, Matrix, Matrix, Vec<Matrix>);

fn error(e: Error) -> PyErr {
    match e {
        Error::Device(_) => PyRuntimeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

use readback::{columns, packed};

type Packed<'py> = (
    usize,
    usize,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

fn bytes<'py, T: bytemuck::NoUninit>(py: Python<'py>, values: &[T]) -> Bound<'py, PyBytes> {
    PyBytes::new(py, bytemuck::cast_slice(values))
}

fn validate_backend(workers: usize, cuda: Option<usize>) -> PyResult<()> {
    if workers == 0 || (cuda.is_some() && workers != 1) {
        return Err(PyValueError::new_err(
            "use positive workers on CPU and one on CUDA",
        ));
    }
    if let Some(device) = cuda
        && device >= cuda_count()
    {
        return Err(PyValueError::new_err(format!(
            "unavailable CUDA device {device}"
        )));
    }
    Ok(())
}

#[pyclass(frozen, module = "arbolearn_native._native")]
struct NativeTable {
    backend: Box<dyn backend::Engine>,
    #[pyo3(get)]
    width: usize,
    #[pyo3(get)]
    value_shape: Option<(usize, usize)>,
}

#[pymethods]
impl NativeTable {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rows, workers, cuda, network=None, lookahead=None, potential=None, center_chance=false))]
    fn new(
        py: Python<'_>,
        rows: Vec<Node>,
        workers: usize,
        cuda: Option<usize>,
        network: Option<Network>,
        lookahead: Option<f64>,
        potential: Option<Vec<Vec<f64>>>,
        center_chance: bool,
    ) -> PyResult<Self> {
        validate_backend(workers, cuda)?;
        py.detach(move || {
            table::finish(
                table::rows(rows).map_err(error)?,
                workers,
                cuda,
                network,
                lookahead,
                potential,
                center_chance,
            )
        })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (columns, workers, cuda, network=None, lookahead=None, potential=None, center_chance=false))]
    fn from_columns(
        py: Python<'_>,
        columns: table::Buffers<'_>,
        workers: usize,
        cuda: Option<usize>,
        network: Option<Network>,
        lookahead: Option<f64>,
        potential: Option<Vec<Vec<f64>>>,
        center_chance: bool,
    ) -> PyResult<Self> {
        validate_backend(workers, cuda)?;
        py.detach(move || {
            table::finish(
                table::columns::<f64, _>(columns, arbolearn_device::Table::from_columns)
                    .map_err(error)?,
                workers,
                cuda,
                network,
                lookahead,
                potential,
                center_chance,
            )
        })
    }

    #[staticmethod]
    #[pyo3(signature = (rows, columns, workers, cuda, compensated))]
    fn from_f32(
        py: Python<'_>,
        rows: Option<Vec<Node>>,
        columns: Option<(bool, table::Buffers<'_>)>,
        workers: usize,
        cuda: Option<usize>,
        compensated: bool,
    ) -> PyResult<Self> {
        validate_backend(workers, cuda)?;
        py.detach(move || Self::single(rows, columns, workers, cuda, compensated))
    }

    #[pyo3(signature = (compensated=false))]
    fn to_f32(&self, py: Python<'_>, compensated: bool) -> PyResult<Self> {
        let backend = py
            .detach(|| self.backend.to_f32(compensated))
            .map_err(error)?;
        Ok(Self {
            backend,
            width: self.width,
            value_shape: self.value_shape,
        })
    }

    #[pyo3(signature = (values, head=None, logits=false))]
    fn with_values(
        &self,
        py: Python<'_>,
        values: &[u8],
        head: Option<&[u8]>,
        logits: bool,
    ) -> PyResult<Self> {
        py.detach(|| {
            let values = returns::column::<f64>(values).map_err(error)?;
            let data = head
                .map(returns::column::<f64>)
                .transpose()
                .map_err(error)?;
            let actor = match (data.as_deref(), logits) {
                (None, false) => None,
                (None, true) => return Err(error(Error::Dimensions)),
                (Some(x), false) => Some(backend::Actor::Priors(x)),
                (Some(x), true) => Some(backend::Actor::Logits(x)),
            };
            Ok(Self {
                backend: self.backend.update(&values, actor).map_err(error)?,
                width: self.width,
                value_shape: self.value_shape,
            })
        })
    }

    #[staticmethod]
    #[pyo3(signature=(states, transitions, discounts, workers, cuda, head=None, tree_precision="f64", warp=false, host_batch=None))]
    #[allow(clippy::too_many_arguments)]
    fn affine(
        py: Python<'_>,
        states: Matrix,
        transitions: Vec<Matrix>,
        discounts: Vec<f64>,
        workers: usize,
        cuda: Option<usize>,
        head: Option<Matrix>,
        tree_precision: &str,
        warp: bool,
        host_batch: Option<bool>,
    ) -> PyResult<Self> {
        validate_backend(workers, cuda)?;
        if host_batch.is_some() && (cuda.is_some() || warp) {
            return Err(PyValueError::new_err("host batching requires CPU"));
        }
        let precision = backend::precision(tree_precision)?;
        py.detach(move || {
            let width = discounts.len();
            let model = backend::affine(states, transitions, discounts, head).map_err(error)?;
            let model = match host_batch {
                Some(enabled) => model.with_host_batch(enabled),
                None => model,
            };
            let backend =
                backend::affine_model(model, workers, cuda, precision, warp).map_err(error)?;
            Ok(Self {
                backend,
                width,
                value_shape: None,
            })
        })
    }

    #[getter]
    fn is_cuda(&self) -> bool {
        self.backend.is_cuda()
    }

    #[pyo3(signature = (request, limit=None))]
    fn search(&self, py: Python<'_>, request: Request, limit: Option<usize>) -> PyResult<Results> {
        let (roots, config) = prepare(self.width, request)?;
        let batch = Batch {
            roots: &roots,
            config,
            limit,
        };
        py.detach(|| self.backend.search(batch).map(columns))
            .map_err(error)
    }

    #[pyo3(signature = (request, limit=None))]
    fn search_actions<'py>(
        &self,
        py: Python<'py>,
        request: Request,
        limit: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (roots, config) = prepare(self.width, request)?;
        let batch = Batch {
            roots: &roots,
            config,
            limit,
        };
        let actions = py.detach(|| self.backend.actions(batch)).map_err(error)?;
        readback::actions(py, actions)
    }

    fn search_forest(
        &self,
        py: Python<'_>,
        request: Request,
    ) -> PyResult<(usize, forest::NativeForest)> {
        let (roots, config) = prepare(self.width, request)?;
        py.detach(|| self.backend.forest(&roots, config))
            .map(|forest| (self.width, forest))
            .map_err(error)
    }

    #[pyo3(signature = (request, player, limit=None))]
    fn search_roots(
        &self,
        py: Python<'_>,
        request: Request,
        player: usize,
        limit: Option<usize>,
    ) -> PyResult<(usize, targets::NativeRootBatch)> {
        let (roots, config) = prepare(self.width, request)?;
        let batch = Batch {
            roots: &roots,
            config,
            limit,
        };
        py.detach(|| self.backend.roots(batch, player))
            .map(|batch| (self.width, batch))
            .map_err(error)
    }

    #[pyo3(signature = (request, limit=None))]
    fn search_packed<'py>(
        &self,
        py: Python<'py>,
        request: Request,
        limit: Option<usize>,
    ) -> PyResult<Packed<'py>> {
        let (roots, config) = prepare(self.width, request)?;
        let batch = Batch {
            roots: &roots,
            config,
            limit,
        };
        py.detach(|| self.backend.columns(batch))
            .map_err(error)
            .and_then(|result| packed(py, result))
    }
}

/// Retire this calling thread's CPU workers. The next parallel call detects CPU availability again.
#[pyfunction]
fn release_workers() {
    #[cfg(feature = "pool")]
    arbolearn_device::release_workers();
}

/// Retire the shared root and trace upload pool. Return idle bytes.
/// Active transfers and existing batches remain valid. The next large
/// CUDA upload can create a new pool. CPU-only builds always return zero.
#[pyfunction]
fn release_root_staging(_py: Python<'_>) -> usize {
    #[cfg(feature = "cuda")]
    {
        _py.detach(targets::staging::release)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

#[pyfunction]
fn cuda_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        arbolearn_device::cuda::device_count()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

#[pymodule]
mod _native {
    #[pymodule_export]
    use super::{
        NativeTable, cuda_count,
        forest::{NativeDecisions, NativeForest},
        latent::{NativeFrames, NativeLatent},
        mlp::NativeMlp,
        recurrent::NativeRecurrent,
        release_root_staging, release_workers,
        returns::NativeTraces,
        targets::NativeRootBatch,
    };
}
