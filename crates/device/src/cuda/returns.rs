//! Sweep trace weights against a single batch of stored model predictions.

use super::{Buffer, Client, CudaDevice, Error, HostColumn, fence};
use crate::{
    TraceBatch,
    returns::{self, kernels},
};
use cubecl::prelude::*;

#[cfg(test)]
mod tests;

const TILE: usize = 16;

// Estimate a useful tile size from the largest possible coefficient per step. This heuristic only decides whether to try. The kernel verifies all boundaries with exact equality.
fn prediction_tile<const PRECISE: bool>(steps: usize, lanes: usize, factor: f64) -> Option<usize> {
    // At 1,024 steps a width of 256 still gives four independent
    // tiles per lane. The verification below remains mandatory.
    if lanes > 128 || steps < 1024 {
        return None;
    }
    let bound = if PRECISE { 1e-37 } else { 1e-19 };
    let mut width = 64;
    while width <= steps / 4 {
        if factor.powi(width as i32) < bound {
            return Some(width);
        }
        width *= 2;
    }
    None
}

// A single long unbroken lane serializes a segmented launch. Require a cut in every full quarter of every lane. The largest gap is then at most two quarters plus a short remainder. Check once before releasing the input buffer to CUDA.
pub(super) fn can_split(lanes: usize, len: usize, input: &[f64]) -> bool {
    let discounts = input.split_at(len).1.split_at(len).0;
    if input.len() / len == 3 {
        return cuts_in_quarters(lanes, len, 1, |i| {
            discounts.get(i).is_some_and(|&d| d <= 0.)
        });
    }
    // In a plain path the last plane is the discount itself. Both trace layouts end with weights.
    let weights = input.split_at(input.len() - len).1;
    cuts_in_quarters(lanes, len, 1, |i| {
        discounts.get(i) == Some(&0.) || weights.get(i).is_some_and(|&c| c <= 0.)
    })
}

pub(super) fn cuts_in_quarters(
    lanes: usize,
    len: usize,
    players: usize,
    cut: impl Fn(usize) -> bool,
) -> bool {
    let steps = len / lanes;
    if steps < 512 || lanes * players > 256 {
        return false;
    }
    let quarter = (steps / 4) * lanes;
    (0..4).all(|k| {
        (0..lanes).all(|lane| {
            (k * quarter + lane..(k + 1) * quarter)
                .step_by(lanes)
                .any(&cut)
        })
    })
}

/// A reusable set of trajectory inputs and output space on a single CUDA device.
pub struct CudaTraceBatch {
    client: Client,
    // Only set by the consuming one-shot read. A reusable batch has already checked the lookup.
    pending: Option<(Buffer, usize)>,
    lanes: usize,
    split: bool,
    planes: usize,
    inputs: Buffer,
    targets: Buffer,
    guesses: Option<Buffer>,
    // A plan is cached only after checking all boundaries. All
    // consumed guesses then match the serial continuation exactly.
    predicted: Option<(f64, f64, usize, bool)>,
}

impl TraceBatch {
    /// Upload once to an available CUDA device.
    pub fn cuda(&self, device: usize) -> CudaTraceBatch {
        CudaTraceBatch::upload(device, self.lanes, self.len, self.copy_dense())
    }

    /// Transfer the existing buffer directly to the runtime when the host copy is no longer needed.
    pub fn into_cuda(self, device: usize) -> CudaTraceBatch {
        CudaTraceBatch::upload(device, self.lanes, self.len, self.into_dense())
    }
}

impl CudaTraceBatch {
    /// Bytes in the frozen input columns, excluding the output, device workspaces, and allocator padding. See [`TraceBatch::input_bytes`].
    #[must_use]
    pub fn input_bytes(&self) -> usize {
        self.inputs.len * size_of::<f64>()
    }

    /// The argument is filled by the lookup kernel before the first scan.
    pub(super) fn inputs(&self) -> BufferArg {
        self.inputs.arg()
    }

    pub(super) fn for_recording(
        client: &Client,
        lanes: usize,
        n: usize,
        split: bool,
        centered: bool,
    ) -> Self {
        let planes = if centered { 2 } else { 4 };
        Self::with_inputs(
            client.clone(),
            lanes,
            n,
            Buffer::allocate::<f64>(client, planes * n),
            split,
        )
    }

    fn upload(device: usize, lanes: usize, len: usize, data: Vec<f64>) -> Self {
        let client = cubecl::Device::Cuda(CudaDevice { index: device }).client();
        Self::with_client(client, lanes, len, data)
    }

    pub(super) fn with_client(client: Client, lanes: usize, len: usize, data: Vec<f64>) -> Self {
        let split = can_split(lanes, len, &data);
        let inputs = Buffer::owned(&client, data);
        Self::with_inputs(client, lanes, len, inputs, split)
    }

    pub(super) fn with_inputs(
        client: Client,
        lanes: usize,
        len: usize,
        inputs: Buffer,
        split: bool,
    ) -> Self {
        Self {
            lanes,
            split,
            pending: None,
            planes: inputs.len / len,
            inputs,
            targets: Buffer::allocate::<f64>(&client, len),
            guesses: None,
            predicted: None,
            client,
        }
    }

    /// Results use the same time-major order as [`TraceBatch::run`]. When long lanes contain frequent cuts, independent segments of a lane can run in parallel without regrouping floating-point additions.
    /// For long uninterrupted trajectories a separate pass can predict continuations. The device checks every boundary and repeats only the tiles that need correction.
    ///
    /// # Errors
    ///
    /// Rejects invalid parameters, device read failures and non-finite results.
    pub fn run(&mut self, gamma: f64, lambda: f64) -> Result<Vec<f64>, Error> {
        self.read(gamma, lambda).map(HostColumn::into_vec)
    }

    /// Like [`Self::run`] with a read-only view of the completed transfer. The returned column owns the host buffer, so it survives later scans and dropping this batch.
    pub fn read(&mut self, gamma: f64, lambda: f64) -> Result<HostColumn, Error> {
        self.evaluate::<false>(gamma, lambda)
    }

    /// As for [`crate::TraceBatch::run_compensated`], retaining one rounding correction per lane on the device. A parallel scan verifies both parts at each predicted boundary.
    ///
    /// # Errors
    ///
    /// Same validation and read errors as [`Self::run`].
    pub fn run_compensated(&mut self, gamma: f64, lambda: f64) -> Result<Vec<f64>, Error> {
        self.read_compensated(gamma, lambda)
            .map(HostColumn::into_vec)
    }

    /// As for [`Self::run_compensated`], returning an owned read-only host buffer.
    ///
    /// # Errors
    ///
    /// Same validation and read errors as [`Self::run`].
    pub fn read_compensated(&mut self, gamma: f64, lambda: f64) -> Result<HostColumn, Error> {
        self.evaluate::<true>(gamma, lambda)
    }

    fn evaluate<const PRECISE: bool>(
        &mut self,
        gamma: f64,
        lambda: f64,
    ) -> Result<HostColumn, Error> {
        returns::validate(gamma, lambda)?;

        let steps = self.targets.len / self.lanes;
        let independent = gamma == 0. || lambda == 0.;
        // In long state-value scans, find both ends eight weights at
        // a time. Larger tiles amortize the search for a previous cut.
        // Leave at least 1,024 workers on the smaller batches and
        // about 2,048 on larger ones. The recurrence is still serial
        // between cuts, with no reassociation or predicted boundary.
        if self.split && !PRECISE && !independent && self.planes == 3 && self.targets.len >= 65_536
        {
            let width = if self.targets.len >= 262_144 { 128 } else { 64 };
            return self.sweep_group::<PRECISE>(gamma, lambda, width, 8);
        }
        if self.split || (independent && steps >= 512 && self.lanes <= 256) {
            return self.sweep::<PRECISE>(gamma, lambda, TILE);
        }
        if let Some(width) = prediction_tile::<PRECISE>(steps, self.lanes, gamma * lambda) {
            return self.verify::<PRECISE, true>(gamma, lambda, width);
        }
        self.sweep::<PRECISE>(gamma, lambda, 0)
    }

    fn sweep<const PRECISE: bool>(
        &mut self,
        gamma: f64,
        lambda: f64,
        width: usize,
    ) -> Result<HostColumn, Error> {
        let group = if width > 0 || PRECISE || self.targets.len / self.lanes < 32 {
            1
        } else {
            8
        };
        self.sweep_group::<PRECISE>(gamma, lambda, width, group)
    }

    fn sweep_group<const PRECISE: bool>(
        &mut self,
        gamma: f64,
        lambda: f64,
        width: usize,
        group: usize,
    ) -> Result<HostColumn, Error> {
        let block = 64;
        if width == 0 {
            kernels::scan::launch(
                &self.client,
                CubeCount::Static(self.lanes.div_ceil(block) as u32, 1, 1),
                CubeDim::new(&self.client, block),
                self.lanes as u32,
                gamma,
                lambda,
                self.inputs.arg(),
                self.targets.arg(),
                f64::MAX,
                self.planes,
                PRECISE,
                group,
            );
        } else {
            let tiles = (self.targets.len / self.lanes).div_ceil(width);
            kernels::segmented::launch(
                &self.client,
                CubeCount::Static((self.lanes * tiles).div_ceil(block) as u32, 1, 1),
                CubeDim::new(&self.client, block),
                self.lanes as u32,
                width as u32,
                gamma,
                lambda,
                self.inputs.arg(),
                self.targets.arg(),
                f64::MAX,
                self.planes,
                PRECISE,
                group,
            );
        }
        self.download()
    }

    // Tests can disable the repair pass to inspect the raw mismatch.
    fn verify<const PRECISE: bool, const REPAIR: bool>(
        &mut self,
        gamma: f64,
        lambda: f64,
        width: usize,
    ) -> Result<HostColumn, Error> {
        // Preserve the prediction horizon even when there are too
        // few independent tiles to occupy the GPU. Overlapping reads
        // cost at most four times the original prediction work. Use
        // longer output tiles once there are about 2,048 workers.
        let horizon = width;
        let width = if PRECISE {
            horizon
        } else {
            let enough = self.targets.len.div_ceil(2048).next_power_of_two();
            enough.max(64).max(horizon / 4).min(horizon)
        };
        self.verify_horizon::<PRECISE, REPAIR>(gamma, lambda, width, horizon, 8)
    }

    #[cfg(test)]
    fn verify_group<const PRECISE: bool, const REPAIR: bool>(
        &mut self,
        gamma: f64,
        lambda: f64,
        width: usize,
        group: usize,
    ) -> Result<HostColumn, Error> {
        self.verify_horizon::<PRECISE, REPAIR>(gamma, lambda, width, width, group)
    }

    // The horizon affects only the initial guesses. All scans check
    // the complete boundary words before exposing any results.
    fn verify_horizon<const PRECISE: bool, const REPAIR: bool>(
        &mut self,
        gamma: f64,
        lambda: f64,
        width: usize,
        horizon: usize,
        group: usize,
    ) -> Result<HostColumn, Error> {
        let steps = self.targets.len / self.lanes;
        let count = steps.div_ceil(width) * self.lanes;
        let slots = count * if PRECISE { 2 } else { 1 };
        let client = &self.client;
        if self
            .guesses
            .as_ref()
            .is_none_or(|buffer| buffer.len < slots)
        {
            self.guesses = Some(Buffer::allocate::<f64>(client, slots));
        }
        let guesses = self.guesses.as_ref().ok_or(Error::Dimensions)?;
        let blocks = count.div_ceil(64) as u32;
        let plan = (gamma, lambda, width, PRECISE);
        let fresh = self.predicted.take() != Some(plan);
        if fresh {
            kernels::heads::launch(
                client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new(client, 64),
                self.lanes as u32,
                width as u32,
                horizon as u32,
                gamma,
                lambda,
                self.inputs.arg(),
                guesses.arg(),
                f64::MAX,
                self.planes,
                PRECISE,
                group,
            );
        }
        kernels::verify::launch(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new(client, 64),
            self.lanes as u32,
            width as u32,
            gamma,
            lambda,
            f64::NAN,
            self.inputs.arg(),
            guesses.arg(),
            self.targets.arg(),
            f64::MAX,
            self.planes,
            PRECISE,
            group,
        );
        if fresh && REPAIR {
            kernels::repair::launch(
                client,
                CubeCount::Static(self.lanes.div_ceil(64) as u32, 1, 1),
                CubeDim::new(client, 64),
                self.lanes as u32,
                width as u32,
                gamma,
                lambda,
                self.inputs.arg(),
                guesses.arg(),
                self.targets.arg(),
                f64::MAX,
                self.planes,
                PRECISE,
            );
        }
        let result = self.download()?;
        self.predicted = Some(plan);
        Ok(result)
    }

    pub(super) fn read_lookup(
        mut self,
        status: Buffer,
        players: usize,
        gamma: f64,
        lambda: f64,
    ) -> Result<HostColumn, Error> {
        self.pending = Some((status, players));
        self.read(gamma, lambda)
    }

    fn download(&self) -> Result<HostColumn, Error> {
        let target = self.targets.handle.clone();
        let bytes = if let Some((status, players)) = &self.pending {
            let output = fence::read(&self.client, vec![status.handle.clone(), target])?;
            let [words, result] = output.try_into().map_err(|_| Error::Dimensions)?;
            check_lookup(&words, self.targets.len, *players)?;
            result
        } else {
            fence::read(&self.client, vec![target])?
                .pop()
                .ok_or(Error::Dimensions)?
        };
        let data = HostColumn::new(bytes, self.targets.len)?;
        returns::checked(data.as_slice())?;
        Ok(data)
    }
}

pub(super) fn check_lookup(
    bytes: &cubecl::bytes::Bytes,
    n: usize,
    players: usize,
) -> Result<(), Error> {
    let checks = u32::from_bytes(bytes);
    if checks.len() != n.div_ceil(32) {
        return Err(Error::Dimensions);
    }
    if let Some(&row) = checks.iter().find(|&&i| (i as usize) < n) {
        return Err(Error::Transition {
            row: row as usize / players,
        });
    }
    Ok(())
}
