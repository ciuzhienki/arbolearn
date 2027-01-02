//! Export owned immutable columns without requiring NumPy at build time. A view of a retained CPU report owns a share of the report only. Mutable tree storage never crosses this boundary.

use super::{Outcome, Packed, Results};
#[cfg(feature = "cuda")]
use arbolearn_device::cuda::HostColumn;
use arbolearn_device::{Columns, SharedColumn, VectorTargets};
use pyo3::{ffi, prelude::*};
use std::{ffi::c_int, sync::Arc};

mod traces;
pub(super) use traces::scan;

enum Storage {
    Actions(Vec<i64>),
    Visits(Vec<u32>),
    Reals(Vec<f64>),
    Trace(traces::Output),
    Shared(Arc<Columns>, fn(&Columns) -> &[u8]),
    Decision(SharedColumn),
    #[cfg(feature = "cuda")]
    Transfer(HostColumn),
}

impl Storage {
    fn data(&self) -> &[u8] {
        match self {
            Self::Actions(v) => bytemuck::cast_slice(v),
            Self::Visits(v) => bytemuck::cast_slice(v),
            Self::Reals(v) => bytemuck::cast_slice(v),
            Self::Trace(v) => bytemuck::cast_slice(&v.0),
            Self::Shared(c, read) => read(c),
            Self::Decision(c) => bytemuck::cast_slice(c.as_ref()),
            #[cfg(feature = "cuda")]
            Self::Transfer(v) => bytemuck::cast_slice(v.as_slice()),
        }
    }

    fn export(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        Ok(Bound::new(py, Readback(self))?.into_any())
    }
}

#[pyclass(frozen, module = "arbolearn_native._native")]
struct Readback(Storage);

#[pymethods]
impl Readback {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "missing buffer descriptor",
            ));
        }
        let data = slf.get().0.data();
        // SAFETY: Python supplies a writable `Py_buffer`. `PyBuffer_FillInfo` retains a reference to the exporting object until release and rejects requests for writable views. The frozen object owns the data or shares its immutable report. The exporter keeps exclusive outputs intact until its last reference is dropped. A valid Rust slice has at most isize::MAX bytes.
        let rc = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                data.as_ptr().cast_mut().cast(),
                size_of_val(data) as ffi::Py_ssize_t,
                1,
                flags,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(PyErr::fetch(slf.py()))
        }
    }
}

#[cfg(feature = "cuda")]
pub(super) fn export(py: Python<'_>, data: HostColumn) -> PyResult<Bound<'_, PyAny>> {
    Storage::Transfer(data).export(py)
}

pub(super) fn reals(py: Python<'_>, data: Vec<f64>) -> PyResult<Bound<'_, PyAny>> {
    Storage::Reals(data).export(py)
}

pub(super) fn actions(py: Python<'_>, data: Vec<i64>) -> PyResult<Bound<'_, PyAny>> {
    Storage::Actions(data).export(py)
}

pub(super) fn columns(rows: Vec<Outcome>) -> Results {
    let n = rows.len();
    let mut action = Vec::with_capacity(n);
    let mut visits = Vec::with_capacity(n);
    let mut value = Vec::with_capacity(n);
    let mut improved = Vec::with_capacity(n);
    let mut policy_value = Vec::with_capacity(n);
    let mut qvalues = Vec::with_capacity(n);
    for row in rows {
        action.push(row.action.map_or(-1, |a| a as i64));
        visits.push(row.visits);
        value.push(row.value);
        improved.push(row.improved);
        policy_value.push(row.policy_value);
        qvalues.push(row.qvalues);
    }
    (action, visits, value, improved, policy_value, qvalues)
}

// Standalone arrays need not pin the other five columns.
pub(super) fn packed(py: Python<'_>, result: Columns) -> PyResult<Packed<'_>> {
    Ok((
        result.actions,
        result.players,
        actions(py, result.action)?,
        Storage::Visits(result.visits).export(py)?,
        reals(py, result.value)?,
        reals(py, result.improved)?,
        reals(py, result.policy_value)?,
        reals(py, result.qvalues)?,
    ))
}

pub(super) fn shared(py: Python<'_>, report: Arc<Columns>) -> PyResult<Packed<'_>> {
    let column = |read| Storage::Shared(Arc::clone(&report), read).export(py);
    Ok((
        report.actions,
        report.players,
        column(|c| bytemuck::cast_slice(&c.action))?,
        column(|c| bytemuck::cast_slice(&c.visits))?,
        column(|c| bytemuck::cast_slice(&c.value))?,
        column(|c| bytemuck::cast_slice(&c.improved))?,
        column(|c| bytemuck::cast_slice(&c.policy_value))?,
        column(|c| bytemuck::cast_slice(&c.qvalues))?,
    ))
}

pub(super) fn labels<'py>(
    py: Python<'py>,
    data: &VectorTargets<SharedColumn>,
) -> PyResult<super::forest::PackedLabels<'py>> {
    Ok((
        data.players,
        Storage::Decision(data.policy.clone()).export(py)?,
        Storage::Decision(data.value.clone()).export(py)?,
    ))
}
