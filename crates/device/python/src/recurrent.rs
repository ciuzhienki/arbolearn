//! Host trees keep opaque Python state handles. Reattach only for an actual batch of missing edges.

use super::{
    NativeTable, Packed, Request, Results, columns, error, forest::NativeForest, packed, prepare,
    targets::NativeRootBatch, validate_backend,
};
use arbolearn_device::{
    BatchedModel, CallbackError, Columns, Config, Expansion, MaterializeError, Prediction, Root,
    Transition, TransitionBatch,
};
use pyo3::class::{PyTraverseError, PyVisit};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use bytes::Bytes;
use std::num::NonZeroUsize;

mod arrays;
use arrays::{PackedPredictions, Shape};

enum State {
    Object(Py<PyAny>, u64),
    Array(Bytes),
}

#[derive(Eq, PartialEq, Hash)]
enum Key {
    Object(u64),
    Array(Bytes),
}

fn key(state: &State) -> Key {
    match state {
        State::Object(_, id) => Key::Object(*id),
        State::Array(bytes) => Key::Array(bytes.clone()),
    }
}

type Estimate = ((Py<PyAny>, u64), usize, Vec<f64>, Vec<Option<f64>>, bool);
type Reply = (Estimate, Vec<f64>, f64);

fn node(((state, id), player, value, priors, chance): Estimate) -> Prediction<State> {
    Prediction {
        state: State::Object(state, id),
        player,
        value,
        priors,
        chance,
    }
}

fn build(
    predictions: Vec<Prediction<State>>,
    chance: bool,
    workers: NonZeroUsize,
    batch_limit: Option<NonZeroUsize>,
) -> PyResult<BatchedModel<State>> {
    let mut model = BatchedModel::new(predictions)
        .map_err(error)?
        .with_workers(workers);
    if chance {
        model = model.with_chance();
    }
    if let Some(limit) = batch_limit {
        model = model.with_batch_limit(limit);
    }
    Ok(model)
}

fn failure(e: CallbackError<PyErr>) -> PyErr {
    match e {
        CallbackError::Search(e) => error(e),
        CallbackError::Model(e) => e,
        CallbackError::Count { .. } => PyValueError::new_err(e.to_string()),
    }
}

#[pyclass(frozen, module = "arbolearn_native._native")]
pub(crate) struct NativeRecurrent {
    model: BatchedModel<State>,
    cached: bool,
    shape: Option<Shape>,
    width: usize,
    expand: Py<PyAny>,
}

impl NativeRecurrent {
    fn predict(
        &self,
        queries: &[Expansion<'_, State>],
        out: &mut TransitionBatch<State>,
    ) -> PyResult<()> {
        if let Some(shape) = self.shape {
            return shape.predict(&self.expand, queries, out);
        }
        Python::attach(|py| {
            let requests = queries
                .iter()
                .map(|q| match q.state {
                    State::Object(s, _) => Ok((s.clone_ref(py), q.action, q.row, q.visit)),
                    State::Array(_) => Err(PyValueError::new_err("expected an opaque state")),
                })
                .collect::<PyResult<Vec<_>>>()?;
            let result = self.expand.call1(py, (requests,))?;
            let replies: Vec<Reply> = result.extract(py)?;
            out.extend(
                replies
                    .into_iter()
                    .map(|(child, reward, discount)| Transition {
                        child: node(child),
                        reward,
                        discount,
                    }),
            );
            Ok(())
        })
    }

    fn run(&self, roots: &[Root], config: Config) -> PyResult<Columns> {
        if self.cached {
            self.model
                .search_columns_cached(roots, config, key, |q, out| self.predict(q, out))
        } else {
            self.model
                .search_columns(roots, config, |q, out| self.predict(q, out))
        }
        .map_err(failure)
    }
}

#[pymethods]
impl NativeRecurrent {
    #[new]
    #[pyo3(signature = (inputs, expand, chance, cached, workers, batch_limit = None))]
    fn new(
        inputs: Vec<Estimate>,
        expand: Py<PyAny>,
        chance: bool,
        cached: bool,
        workers: NonZeroUsize,
        batch_limit: Option<NonZeroUsize>,
    ) -> PyResult<Self> {
        let width = inputs.first().map_or(0, |x| x.3.len());
        let predictions = inputs.into_iter().map(node).collect();
        let model = build(predictions, chance, workers, batch_limit)?;
        Ok(Self {
            model,
            width,
            shape: None,
            cached,
            expand,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (shape, inputs, expand, chance, cached, workers, batch_limit = None))]
    fn from_columns(
        shape: (usize, usize, usize, usize),
        inputs: PackedPredictions<'_>,
        expand: Py<PyAny>,
        chance: bool,
        cached: bool,
        workers: NonZeroUsize,
        batch_limit: Option<NonZeroUsize>,
    ) -> PyResult<Self> {
        let (n, stride, players, actions) = shape;
        let shape = Shape {
            stride,
            players,
            actions,
        };
        let mut predictions = Vec::new();
        shape.decode(n, inputs, |node| predictions.push(node.initial()))?;
        let model = build(predictions, chance, workers, batch_limit)?;
        Ok(Self {
            model,
            width: actions,
            shape: Some(shape),
            cached,
            expand,
        })
    }

    #[pyo3(signature = (max_states, batch_limit, workers, cuda, f32_compensated = None))]
    fn materialize(
        &self,
        py: Python<'_>,
        max_states: usize,
        batch_limit: NonZeroUsize,
        workers: usize,
        cuda: Option<usize>,
        f32_compensated: Option<bool>,
    ) -> PyResult<NativeTable> {
        if !self.cached {
            return Err(PyValueError::new_err(
                "materialize requires a key or cache=True for array states",
            ));
        }
        validate_backend(workers, cuda)?;
        let handle = |e: MaterializeError<PyErr>| match e {
            MaterializeError::Expansion(cause) => failure(cause),
            other => PyValueError::new_err(other.to_string()),
        };
        py.detach(|| match f32_compensated {
            Some(compensated) => {
                let table = self
                    .model
                    .materialize_f32(max_states, batch_limit, key, |qs, out| {
                        self.predict(qs, out)
                    })
                    .map_err(handle)?;
                NativeTable::from_single(table, workers, cuda, compensated)
            }
            None => {
                let table = self
                    .model
                    .materialize(max_states, batch_limit, key, |qs, out| {
                        self.predict(qs, out)
                    })
                    .map_err(handle)?;
                NativeTable::from_table(table, workers, cuda)
            }
        })
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.expand)?;
        for state in self.model.states() {
            if let State::Object(object, _) = state {
                visit.call(object)?;
            }
        }
        Ok(())
    }

    fn search(&self, py: Python<'_>, request: Request) -> PyResult<Results> {
        let (roots, config) = prepare(self.width, request)?;
        py.detach(|| {
            if self.cached {
                self.model
                    .search_cached(&roots, config, key, |q, out| self.predict(q, out))
            } else {
                self.model
                    .search(&roots, config, |q, out| self.predict(q, out))
            }
            .map(columns)
            .map_err(failure)
        })
    }

    fn search_actions<'py>(
        &self,
        py: Python<'py>,
        request: Request,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (roots, config) = prepare(self.width, request)?;
        let actions = py.detach(|| {
            if self.cached {
                self.model
                    .search_actions_cached(&roots, config, key, |q, out| self.predict(q, out))
            } else {
                self.model
                    .search_actions(&roots, config, |q, out| self.predict(q, out))
            }
            .map_err(failure)
        })?;
        super::readback::actions(py, actions)
    }

    fn search_packed<'py>(&self, py: Python<'py>, request: Request) -> PyResult<Packed<'py>> {
        let (roots, config) = prepare(self.width, request)?;
        let result = py.detach(|| self.run(&roots, config))?;
        packed(py, result)
    }

    fn search_forest(&self, py: Python<'_>, request: Request) -> PyResult<(usize, NativeForest)> {
        let (roots, config) = prepare(self.width, request)?;
        py.detach(|| {
            let trees = if self.cached {
                self.model
                    .search_forest_cached(&roots, config, key, |q, out| self.predict(q, out))
            } else {
                self.model
                    .search_forest(&roots, config, |q, out| self.predict(q, out))
            }
            .map_err(failure)?;
            Ok((
                self.width,
                NativeForest::cpu(trees, self.model.workers().get()),
            ))
        })
    }

    fn search_roots(
        &self,
        py: Python<'_>,
        request: Request,
        player: usize,
    ) -> PyResult<(usize, NativeRootBatch)> {
        let (roots, config) = prepare(self.width, request)?;
        py.detach(|| {
            let batch =
                NativeRootBatch::from_search(self.run(&roots, config)?, player).map_err(error)?;
            Ok((self.width, batch))
        })
    }
}
