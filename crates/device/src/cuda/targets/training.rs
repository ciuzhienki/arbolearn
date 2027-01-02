//! Single-precision training labels that stay on the device that produced the decisions.

use super::{Buffer, Client, CudaDecisionBatch, CudaDevice, Error, dimensions};
use cubecl::prelude::*;

mod kernel;
#[cfg(test)]
mod tests;

/// Forbidden action slots of a batch, uploaded once and reusable for every batch of the same shape on the same device.
pub struct CudaTrainingMask {
    client: Client,
    device: usize,
    actions: usize,
    rows: usize,
    // One bit per slot. Adjacent rows can share a word.
    illegal: Buffer,
}

impl CudaTrainingMask {
    /// Upload a row-major mask where `true` forbids a slot. As for [`super::CudaRootBatch::from_scores`], a CUDA runtime and a valid device index are prerequisites.
    ///
    /// # Errors
    ///
    /// Requires a nonempty rectangular mask whose slot and thread offsets fit in 32 bits. Returns [`Error::Root`] for the first row without an available slot.
    pub fn new(actions: usize, illegal: &[bool], device: usize) -> Result<Self, Error> {
        let rows = crate::targets::shape(actions, illegal.len(), None, None)?;
        dimensions(rows, illegal.len())?;
        if let Some(row) = illegal
            .chunks_exact(actions)
            .position(|flags| flags.iter().all(|&off| off))
        {
            return Err(Error::Root { row });
        }
        let client = cubecl::Device::Cuda(CudaDevice { index: device }).client();
        let flags = illegal
            .chunks(32)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u32, |word, (bit, &off)| word | (u32::from(off) << bit))
            })
            .collect();
        Ok(Self {
            illegal: Buffer::owned::<u32>(&client, flags),
            client,
            device,
            actions,
            rows,
        })
    }
}

/// Checked row-major `f32` policy and value matrices in their own device buffers. They share no storage with the decisions or the mask.
pub struct CudaTrainingLabels {
    client: Client,
    device: usize,
    shape: (usize, usize, usize),
    policy: Buffer,
    value: Buffer,
}

impl CudaTrainingLabels {
    /// Number of rows, action slots, and players.
    #[must_use]
    pub fn shape(&self) -> (usize, usize, usize) {
        self.shape
    }

    /// Hand over the client, device, policy buffer, and value buffer, in that order. The policy holds `rows * actions` elements and the value `rows * players`.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        Client,
        cubecl::Device,
        cubecl::server::Handle,
        cubecl::server::Handle,
    ) {
        let device = cubecl::Device::Cuda(CudaDevice { index: self.device });
        (self.client, device, self.policy.handle, self.value.handle)
    }
}

// Keep the table, recurrent and saved-forest adapters inside their implementation
// module. The sealed boundary ensures the device checks apply to the supplied mask.
pub(super) mod sealed {
    pub trait Sealed {}
}

/// A checked readout for a CUDA student. Use a borrowed [`CudaDecisionBatch`] for
/// precomputed targets, an immutable [`super::CudaForest`] for the original policy,
/// or pass a mutable [`crate::cuda::CudaSearch`] or [`crate::cuda::CudaRollout`]
/// to run the search and produce training labels in one call.
///
/// Direct search and forest readouts transpose the original planes in one
/// kernel, converting double precision to single precision when needed.
/// They skip the intermediate `f64` decision matrices. Every source
/// returns just one status word per decision to the host.
pub trait CudaTrainingSource: sealed::Sealed {
    /// Number of rows, action slots, and players, available before running a search.
    fn training_shape(&self) -> (usize, usize, usize);

    /// Apply [`arbolearn::root::decision_mass_with_tolerance`] in slot order before
    /// conversion to `f32`. Preserve the original probabilities without renormalizing.
    ///
    /// # Errors
    ///
    /// Requires a matching mask on the same GPU and a tolerance in `[0, 1)`. Reports
    /// [`Error::Root`] for invalid distributions or any mass on a forbidden slot, even
    /// if it would round to zero. A nonfinite `f32` value gives [`Error::Numerical`].
    /// Direct search and forest readouts also apply the original search result checks.
    /// Single-precision searches sum the original `f32` probabilities in `f64` and
    /// use the supplied tolerance. Double-precision searches cap it at `1e-10`.
    fn training_labels(
        self,
        mask: &CudaTrainingMask,
        tolerance: f64,
    ) -> Result<CudaTrainingLabels, Error>;
}

impl sealed::Sealed for &CudaDecisionBatch {}

impl CudaTrainingSource for &CudaDecisionBatch {
    fn training_shape(&self) -> (usize, usize, usize) {
        self.shape()
    }

    fn training_labels(
        self,
        mask: &CudaTrainingMask,
        tolerance: f64,
    ) -> Result<CudaTrainingLabels, Error> {
        mask.validate(&self.client, self.shape(), tolerance)?;
        mask.convert::<f64>(self.shape(), tolerance, &self.policy, &self.value, None)
    }
}

impl CudaTrainingMask {
    pub(super) fn validate(
        &self,
        client: &Client,
        (rows, actions, _): (usize, usize, usize),
        tolerance: f64,
    ) -> Result<(), Error> {
        if !(0.0..1.0).contains(&tolerance) {
            return Err(Error::Config);
        }
        if actions != self.actions || rows != self.rows {
            return Err(Error::Dimensions);
        }
        if self.client.service_id() != client.service_id() {
            return Err(Error::Device(
                "decisions and training mask must use the same CUDA device".into(),
            ));
        }
        Ok(())
    }

    // The inputs are either contiguous decision matrices, or the original score
    // planes paired with the search status buffer. The compiler specializes each layout.
    pub(super) fn convert<F: Float>(
        &self,
        shape: (usize, usize, usize),
        tolerance: f64,
        source_policy: &Buffer,
        source_value: &Buffer,
        result: Option<&Buffer>,
    ) -> Result<CudaTrainingLabels, Error> {
        let c = &self.client;
        let (rows, actions, players) = shape;
        let policy = Buffer::allocate::<f32>(c, rows * actions);
        let value = Buffer::allocate::<f32>(c, rows * players);
        let status = Buffer::allocate::<u32>(c, rows);
        kernel::labels::launch::<F>(
            c,
            CubeCount::Static(rows.div_ceil(128) as u32, 1, 1),
            CubeDim::new(c, 128),
            actions,
            players,
            tolerance,
            f32::MAX,
            source_policy.arg(),
            source_value.arg(),
            self.illegal.arg(),
            result.unwrap_or(&self.illegal).arg(),
            policy.arg(),
            value.arg(),
            status.arg(),
            result.is_some(),
        );
        let bytes = c
            .read_one(status.handle)
            .map_err(|e| Error::Device(e.to_string()))?;
        check(u32::from_bytes(&bytes), rows)?;
        Ok(CudaTrainingLabels {
            client: c.clone(),
            device: self.device,
            shape,
            policy,
            value,
        })
    }
}

// The first invalid row determines the error. Search failures take priority within a row.
fn check(words: &[u32], rows: usize) -> Result<(), Error> {
    if words.len() != rows {
        return Err(Error::Dimensions);
    }
    match words.iter().enumerate().find(|&(_, &word)| word != 0) {
        None => Ok(()),
        Some((row, 1)) => Err(Error::Root { row }),
        Some((row, 3)) => Err(Error::Transition { row }),
        Some((row, _)) => Err(Error::Numerical { row }),
    }
}
