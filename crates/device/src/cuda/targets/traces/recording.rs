//! Retain one immutable recording across different search policies.

use super::{
    Buffer, Client, CudaDecisionBatch, CudaRootBatch, CudaTraceBatch, Error, Rule, Snapshot,
    VTraceSteps, checked, lookup_states, scored, snapshot,
};
use crate::cuda::HostColumn;
use cubecl::prelude::*;

mod upload;
pub use upload::VTraceUpload;

/// Recorded decisions on a CUDA device, independent of the model, rule, and value estimates. Create with [`CudaDecisionBatch::record`] or [`CudaRootBatch::record`]. Keep the same meanings for all rows, actions, and player coordinates when changing policies.
pub struct CudaVTraceSteps {
    client: Client,
    shape: (usize, usize, usize),
    lanes: usize,
    n: usize,
    indexed: bool,
    split: bool,
    data: Buffer,
    keys: Buffer,
}

impl CudaDecisionBatch {
    /// Look up a trajectory and read the state targets in one request. The host reads the validation status with the results.
    ///
    /// # Errors
    ///
    /// As for [`Self::vtrace`] and [`CudaTraceBatch::read`].
    pub fn read_returns<'a>(
        &self,
        steps: impl Into<VTraceUpload<'a>>,
        gamma: f64,
        lambda: f64,
    ) -> Result<HostColumn, Error> {
        self.read_once(steps, gamma, lambda, false)
    }

    /// As [`Self::read_returns`] for centered edges. Gamma is applied before centering.
    ///
    /// # Errors
    ///
    /// As for [`Self::advantages`] and [`CudaTraceBatch::read`].
    pub fn read_advantages<'a>(
        &self,
        steps: impl Into<VTraceUpload<'a>>,
        gamma: f64,
        lambda: f64,
    ) -> Result<HostColumn, Error> {
        self.read_once(steps, gamma, lambda, true)
    }

    fn read_once<'a>(
        &self,
        steps: impl Into<VTraceUpload<'a>>,
        gamma: f64,
        lambda: f64,
        centered: bool,
    ) -> Result<HostColumn, Error> {
        crate::returns::validate(gamma, lambda)?;
        steps
            .into()
            .send(&snapshot(self))?
            .read_once(self, gamma, lambda, centered)
    }

    /// Upload a trajectory once to compare fixed decision snapshots. Only the recording is retained.
    ///
    /// # Errors
    ///
    /// Checks the column layout and the upload. The lookup checks individual transitions, including the need for a bootstrap under the selected policy.
    pub fn record<'a>(&self, steps: impl Into<VTraceUpload<'a>>) -> Result<CudaVTraceSteps, Error> {
        CudaVTraceSteps::record(snapshot(self), steps.into())
    }
}

impl CudaRootBatch {
    /// Upload a scalar recording for several score tables or rules.
    ///
    /// # Errors
    ///
    /// As for [`CudaDecisionBatch::record`].
    pub fn record(&self, steps: VTraceSteps<'_>) -> Result<CudaVTraceSteps, Error> {
        CudaVTraceSteps::record(scored(self), steps.into())
    }
}

impl CudaVTraceSteps {
    fn record(snapshot: Snapshot<'_>, steps: VTraceUpload<'_>) -> Result<Self, Error> {
        let recording = steps.send(&snapshot)?;
        // A later lookup may run on another thread. Wait for just these two inputs.
        cubecl::future::block_on(
            snapshot
                .client
                .sync_buffers([&recording.data.handle, &recording.keys.handle]),
        )
        .map_err(|err| Error::Device(err.to_string()))?;
        Ok(recording)
    }

    /// Device payload of the recording, excluding allocator overhead and
    /// any trace output. Only cuts and the final step need bootstrap rows.
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.data.len * size_of::<f64>() + self.keys.len * size_of::<u32>()
    }

    /// Steps, physical lanes, and players. For the label matrix dimensions use [`Self::decision_shape`].
    #[must_use]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.n / self.lanes / self.shape.2, self.lanes, self.shape.2)
    }

    /// Required number of decisions, action slots, and players.
    #[must_use]
    pub fn decision_shape(&self) -> (usize, usize, usize) {
        self.shape
    }

    /// Resolve the recorded actions and next predictions from a new policy. The resulting batch remains valid after either input is dropped.
    ///
    /// # Errors
    ///
    /// As for [`CudaDecisionBatch::vtrace`]. The device and label dimensions must also match the recording.
    pub fn vtrace(&self, labels: &CudaDecisionBatch) -> Result<CudaTraceBatch, Error> {
        self.attach(&snapshot(labels), None)
    }

    /// Prepare the centered backups with gamma fixed now. Run with gamma one and the desired lambda.
    ///
    /// # Errors
    ///
    /// As for [`Self::vtrace`]. Gamma must lie in `[0,1]`.
    pub fn advantages(
        &self,
        labels: &CudaDecisionBatch,
        gamma: f64,
    ) -> Result<CudaTraceBatch, Error> {
        crate::returns::validate(gamma, 1.)?;
        self.attach(&snapshot(labels), Some(gamma))
    }

    /// Resolve a scalar recording against scores under a new rule.
    ///
    /// # Errors
    ///
    /// As for [`CudaRootBatch::vtrace`], with the same device and shape checks as [`Self::vtrace`].
    pub fn vtrace_from_scores(
        &self,
        scores: &mut CudaRootBatch,
        rule: Rule,
    ) -> Result<CudaTraceBatch, Error> {
        self.check(&scored(scores))?;
        scores.launch(rule, true)?;
        self.attach(&scored(scores), None)
    }

    /// Prepare centered backups for a new rule on a scalar score table.
    ///
    /// # Errors
    ///
    /// As for [`Self::vtrace_from_scores`]. Gamma must lie in `[0,1]`.
    pub fn advantages_from_scores(
        &self,
        scores: &mut CudaRootBatch,
        rule: Rule,
        gamma: f64,
    ) -> Result<CudaTraceBatch, Error> {
        crate::returns::validate(gamma, 1.)?;
        self.check(&scored(scores))?;
        scores.launch(rule, true)?;
        self.attach(&scored(scores), Some(gamma))
    }

    fn check(&self, snapshot: &Snapshot<'_>) -> Result<(), Error> {
        if self.shape != snapshot.shape() {
            return Err(Error::Dimensions);
        }
        if self.client.service_id() != snapshot.client.service_id() {
            return Err(Error::Device(
                "the recording and decisions must use the same CUDA device".into(),
            ));
        }
        Ok(())
    }

    /// Look up the new labels and read all state returns in one request.
    ///
    /// # Errors
    ///
    /// As for [`Self::vtrace`] and [`CudaTraceBatch::read`].
    pub fn read_returns(
        &self,
        labels: &CudaDecisionBatch,
        gamma: f64,
        lambda: f64,
    ) -> Result<HostColumn, Error> {
        self.read_once(labels, gamma, lambda, false)
    }

    /// As [`Self::read_returns`] for advantages.
    ///
    /// # Errors
    ///
    /// As for [`Self::advantages`] and [`CudaTraceBatch::read`].
    pub fn read_advantages(
        &self,
        labels: &CudaDecisionBatch,
        gamma: f64,
        lambda: f64,
    ) -> Result<HostColumn, Error> {
        self.read_once(labels, gamma, lambda, true)
    }

    fn read_once(
        &self,
        labels: &CudaDecisionBatch,
        gamma: f64,
        lambda: f64,
        centered: bool,
    ) -> Result<HostColumn, Error> {
        crate::returns::validate(gamma, lambda)?;
        let (batch, status) = self.lookup(&snapshot(labels), centered.then_some(gamma))?;
        batch.read_lookup(
            status,
            labels.players,
            if centered { 1. } else { gamma },
            lambda,
        )
    }

    pub(super) fn attach(
        &self,
        snapshot: &Snapshot<'_>,
        centered: Option<f64>,
    ) -> Result<CudaTraceBatch, Error> {
        let (batch, status) = self.lookup(snapshot, centered)?;
        checked(snapshot.client, status, self.n, snapshot.players, batch)
    }

    fn lookup(
        &self,
        snapshot: &Snapshot<'_>,
        centered: Option<f64>,
    ) -> Result<(CudaTraceBatch, Buffer), Error> {
        self.check(snapshot)?;
        let c = snapshot.client;
        let n = self.n;
        let batch = CudaTraceBatch::for_recording(
            c,
            self.lanes * snapshot.players,
            n,
            self.split,
            centered.is_some(),
        );
        let status = Buffer::allocate::<u32>(c, n.div_ceil(32));
        lookup_states::launch(
            c,
            CubeCount::Static(n.div_ceil(128) as u32, 1, 1),
            CubeDim::new(c, 128),
            n,
            snapshot.actions,
            snapshot.players,
            self.lanes,
            u32::from(self.indexed),
            f64::MAX,
            f64::MIN_POSITIVE,
            snapshot.scores.arg(),
            snapshot.policy.arg(),
            snapshot.priced.unwrap_or(snapshot.value).arg(),
            self.data.arg(),
            self.keys.arg(),
            batch.inputs(),
            status.arg(),
            centered.unwrap_or(1.),
            centered.is_some(),
            snapshot.priced.is_some(),
        );
        Ok((batch, status))
    }
}
