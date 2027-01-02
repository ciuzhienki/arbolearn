//! Reuse immutable observed edges across scalar policy and critic snapshots.

use super::{
    Buffer, Client, CudaDecisionBatch, CudaRootBatch, CudaTraceBatch, Error, Rule, Snapshot,
    TraceSteps, checked, scored, snapshot,
};
use crate::cuda::{HostColumn, returns::can_split};

/// Time-major Tree Backup or Retrace recording on one CUDA device.
/// Upload once with [`CudaDecisionBatch::record_actions`]. No Q values
/// or target policy entries are stored in this object.
pub struct CudaActionSteps {
    client: Client,
    shape: (usize, usize, usize),
    lanes: usize,
    n: usize,
    split: bool,
    data: Buffer,
}

impl CudaDecisionBatch {
    /// Upload an action recording for repeated lookups. Closed edges
    /// may contain arbitrary padding in every successor column.
    ///
    /// # Errors
    ///
    /// Requires scalar action scores, matching column lengths and a
    /// successful upload. Row errors are reported on lookup, in time order.
    pub fn record_actions(&self, steps: TraceSteps<'_>) -> Result<CudaActionSteps, Error> {
        if self.scores.is_none() {
            return Err(Error::Config);
        }
        CudaActionSteps::capture(&snapshot(self), steps)
    }
}

impl CudaRootBatch {
    /// As [`CudaDecisionBatch::record_actions`] before choosing a rule.
    pub fn record_actions(&self, steps: TraceSteps<'_>) -> Result<CudaActionSteps, Error> {
        CudaActionSteps::capture(&scored(self), steps)
    }
}

impl CudaActionSteps {
    fn capture(snapshot: &Snapshot<'_>, steps: TraceSteps<'_>) -> Result<Self, Error> {
        let shape = snapshot.shape();
        let data = steps.inputs(shape.0, shape.1)?;
        let n = steps.rewards.len();
        let lanes = steps.lanes;
        let split = can_split(lanes, n, &data);
        let client = snapshot.client.clone();
        let data = Buffer::owned(&client, data);
        // Another thread may start the first lookup.
        cubecl::future::block_on(client.sync_buffers([&data.handle]))
            .map_err(|err| Error::Device(err.to_string()))?;
        Ok(Self {
            client,
            shape,
            lanes,
            n,
            split,
            data,
        })
    }

    /// Time steps and physical lanes.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.n / self.lanes, self.lanes)
    }

    /// Required decision rows and action slots.
    #[must_use]
    pub fn decision_shape(&self) -> (usize, usize) {
        (self.shape.0, self.shape.1)
    }

    /// Bytes retained on the device, excluding the allocator and temporary outputs.
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.data.len * size_of::<f64>()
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

    fn lookup(&self, snapshot: &Snapshot<'_>) -> (CudaTraceBatch, Buffer) {
        let c = snapshot.client;
        let input = Buffer::allocate::<f64>(c, self.data.len);
        let batch = CudaTraceBatch::with_inputs(c.clone(), self.lanes, self.n, input, self.split);
        snapshot.gather_actions(self.n, batch, Some(&self.data))
    }

    fn policy<'a>(&self, labels: &'a CudaDecisionBatch) -> Result<Snapshot<'a>, Error> {
        if labels.scores.is_none() {
            return Err(Error::Config);
        }
        let table = snapshot(labels);
        self.check(&table)?;
        Ok(table)
    }

    /// Freeze the current policy, Q and values for several scans.
    ///
    /// # Errors
    ///
    /// As for [`CudaDecisionBatch::traces`]. Requires the same shape
    /// and device as at capture.
    pub fn traces(&self, labels: &CudaDecisionBatch) -> Result<CudaTraceBatch, Error> {
        let table = self.policy(labels)?;
        let (batch, status) = self.lookup(&table);
        checked(table.client, status, self.n, 1, batch)
    }

    /// Apply a new rule on a compatible [`CudaRootBatch`] and freeze the
    /// corresponding edges. As for [`CudaRootBatch::traces`].
    pub fn traces_from_scores(
        &self,
        scores: &mut CudaRootBatch,
        rule: Rule,
    ) -> Result<CudaTraceBatch, Error> {
        self.check(&scored(scores))?;
        scores.launch(rule, true)?;
        let table = scored(scores);
        let (batch, status) = self.lookup(&table);
        checked(table.client, status, self.n, 1, batch)
    }

    /// Resolve and scan once. Read the validation status and results
    /// together. Checks the same inputs as [`Self::traces`] and
    /// [`CudaTraceBatch::read`].
    pub fn read_returns(
        &self,
        labels: &CudaDecisionBatch,
        gamma: f64,
        lambda: f64,
    ) -> Result<HostColumn, Error> {
        crate::returns::validate(gamma, lambda)?;
        let table = self.policy(labels)?;
        let (batch, status) = self.lookup(&table);
        batch.read_lookup(status, 1, gamma, lambda)
    }
}
