//! A completed device transfer with no intermediate vector allocation.

use super::{Bytes, CubeElement, Error};

/// Own one immutable column of host results. It remains valid across later launches and after dropping the batch. Copy it with [`Self::into_vec`] when retaining many results would tie up too much pinned memory.
#[derive(Debug)]
pub struct HostColumn(Bytes);

impl HostColumn {
    pub(super) fn new(bytes: Bytes, len: usize) -> Result<Self, Error> {
        if bytes.len() != len.checked_mul(size_of::<f64>()).ok_or(Error::Dimensions)?
            || !bytes.as_ptr().cast::<f64>().is_aligned()
        {
            return Err(Error::Dimensions);
        }
        Ok(Self(bytes))
    }

    /// Read the column in place.
    pub fn as_slice(&self) -> &[f64] {
        f64::from_bytes(&self.0)
    }

    /// Detach compatible allocations, copying only when required by the runtime.
    pub fn into_vec(self) -> Vec<f64> {
        self.0
            .try_into_vec::<f64>()
            .unwrap_or_else(|b| f64::from_bytes(&b).to_vec())
    }
}

impl AsRef<[f64]> for HostColumn {
    fn as_ref(&self) -> &[f64] {
        self.as_slice()
    }
}
