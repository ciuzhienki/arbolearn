//! Read foreign arrays while attached. Only owned storage crosses the interpreter boundary.

use super::error;
use arbolearn_device::{
    Error, VTraceSteps,
    cuda::{CudaDecisionBatch, VTraceUpload},
};
use pyo3::{
    buffer::{Element, PyBuffer, ReadOnlyCell},
    prelude::*,
};

type Columns = (
    PyBuffer<f64>,
    PyBuffer<f64>,
    PyBuffer<u32>,
    PyBuffer<f64>,
    Option<PyBuffer<u32>>,
    Option<PyBuffer<u8>>,
    Option<PyBuffer<f64>>,
    Option<PyBuffer<u32>>,
);

fn column<'a, T: Element>(
    py: Python<'a>,
    values: &'a PyBuffer<T>,
) -> PyResult<&'a [ReadOnlyCell<T>]> {
    values.as_slice(py).ok_or_else(|| error(Error::Dimensions))
}

pub(super) fn pack(
    labels: &CudaDecisionBatch,
    lanes: usize,
    inputs: &Bound<'_, PyAny>,
) -> PyResult<VTraceUpload<'static>> {
    let py = inputs.py();
    if inputs.get_item(0)?.is_instance_of::<pyo3::types::PyBytes>() {
        // Tiny columns are less costly as one tuple of immutable byte strings.
        return super::with_decisions(lanes, inputs.extract()?, |steps| {
            labels.pack_steps(steps, |&x| x, |&i| i, |&b| b)
        })
        .map_err(error);
    }
    let (r, d, a, mu, ids, cut, boot, last): Columns = inputs.extract()?;
    let steps = VTraceSteps {
        lanes,
        rewards: column(py, &r)?,
        discounts: column(py, &d)?,
        actions: column(py, &a)?,
        behavior: column(py, &mu)?,
        roots: ids.as_ref().map(|x| column(py, x)).transpose()?,
        cuts: cut.as_ref().map(|x| column(py, x)).transpose()?,
        bootstrap: boot.as_ref().map(|x| column(py, x)).transpose()?,
        bootstrap_roots: last.as_ref().map(|x| column(py, x)).transpose()?,
    };
    // The main numeric columns set a lower bound on the transfer size.
    let bytes = std::mem::size_of_val(steps.rewards)
        .saturating_add(std::mem::size_of_val(steps.discounts))
        .saturating_add(std::mem::size_of_val(steps.behavior));
    let cache = crate::targets::staging::cache_for(labels.device(), bytes >= 1024 * 1024);
    labels
        .pack_steps_in(&cache, steps, ReadOnlyCell::get, ReadOnlyCell::get, |x| {
            x.get() != 0
        })
        .map_err(error)
}
