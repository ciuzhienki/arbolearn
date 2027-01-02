//! Reuse a finished scan only after all exported views are gone.

use super::{PyAny, PyResult, Python, Storage};
use pyo3::Bound;
use std::sync::Mutex;

// A process-wide limit independent of batch count and Python threads.
// Keep at most one large output. Contention simply skips the cache.
static IDLE: Mutex<Vec<f64>> = Mutex::new(Vec::new());
const MAX: usize = (4 << 20) / size_of::<f64>();
const MIN: usize = 4096;

pub(super) struct Output(pub(super) Vec<f64>);

impl Drop for Output {
    fn drop(&mut self) {
        if (MIN..=MAX).contains(&self.0.capacity())
            && let Ok(mut idle) = IDLE.try_lock()
        {
            std::mem::swap(&mut *idle, &mut self.0);
        }
    }
}

// Long-lived views of small outputs must not pin a previous large
// allocation. Keep the most recently released buffer and allow at
// most 12.5% spare capacity in an exported view.
fn buffer(cache: &Mutex<Vec<f64>>, len: usize) -> Vec<f64> {
    if (MIN..=MAX).contains(&len)
        && let Ok(mut idle) = cache.try_lock()
        && (len..=len + len / 8).contains(&idle.capacity())
    {
        let mut data = std::mem::take(&mut *idle);
        data.resize(len, 0.);
        return data;
    }
    vec![0.; len]
}

pub(crate) fn scan(
    py: Python<'_>,
    len: usize,
    write: impl FnOnce(&mut [f64]) -> Result<(), arbolearn_device::Error>,
) -> PyResult<Bound<'_, PyAny>> {
    let mut out = Output(buffer(&IDLE, len));
    // Every successful scan overwrites every entry. On any failure
    // there is no Python object exposing the partial result.
    write(&mut out.0).map_err(crate::error)?;
    Storage::Trace(out).export(py)
}

#[test]
fn small_views_leave_a_large_allocation_in_the_cache() {
    let cache = Mutex::new(vec![1.; MAX]);
    let small = buffer(&cache, MIN);
    assert_eq!(small.len(), MIN);
    assert!(small.capacity() <= MIN + MIN / 8);
    let retained = buffer(&cache, MAX);
    assert_eq!(retained.first(), Some(&1.));
    let fresh = buffer(&cache, MAX);
    assert_eq!(fresh.first(), Some(&0.));
    assert_eq!(retained.last(), Some(&1.));
}
