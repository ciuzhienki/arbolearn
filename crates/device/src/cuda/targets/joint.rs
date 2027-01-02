//! A fixed distribution per decision, independent of the tree that produced it.

use super::{
    Buffer, Client, CudaForest, CudaRootBatch, Error, HostColumn, Rule, kernel, search::support,
};
use crate::VectorTargets;
use arbolearn::root::{PriorUpdate, TreePolicy, TreeReadout, TreeRule};
use cubecl::prelude::*;

/// The policy and expected payoff for every actor in a batch. Both matrices stay on the GPU until [`Self::read`].
/// The batch can outlive the model and forest. Snapshots produced by [`super::CudaRootBatch::prepare`] retain scalar Q values and check eligibility even when the policy gives an action zero mass.
pub struct CudaDecisionBatch {
    pub(super) client: Client,
    pub(super) actions: usize,
    pub(super) players: usize,
    // Scalar readouts keep Q with masked slots packed as -infinity. Forest labels have no Q.
    pub(super) scores: Option<Buffer>,
    pub(super) policy: Buffer,
    pub(super) value: Buffer,
    // The same value allocation including the optional charge trailer.
    pub(super) priced: Option<Buffer>,
}

impl CudaForest {
    /// Apply two rules as in [`Self::targets`] and keep both matrices on the device. Only one status word per root returns to the host. A new rule or a failed revaluation cannot change a previously returned batch.
    ///
    /// # Errors
    ///
    /// As for [`Self::targets`].
    pub fn decisions(
        &mut self,
        interior: impl Into<arbolearn::root::TreeRule>,
        root: Rule,
    ) -> Result<CudaDecisionBatch, Error> {
        let (batch, status) = self.project(TreePolicy::new(interior, root).into(), &[], false)?;
        batch.checked(status)
    }

    /// As [`Self::decisions`], conditioning the given prior on the visited
    /// support and applying an optional relative entropy bound. The prior
    /// uses the original row-major action order. The labels and root
    /// charges stay on device. Pass raw rewards to the result's V-trace
    /// methods, including on repeated recordings.
    ///
    /// # Errors
    ///
    /// As for [`crate::Forest::prior_targets`], or if device transfer fails.
    pub fn prior_decisions(
        &mut self,
        interior: impl Into<TreeRule>,
        priors: &[f64],
        update: impl Into<PriorUpdate>,
    ) -> Result<CudaDecisionBatch, Error> {
        let update = update.into();
        let keep_costs = update.charges();
        let (batch, status) =
            self.project(TreeReadout::prior(interior, update), priors, keep_costs)?;
        batch.checked(status)
    }

    /// As [`Self::prior_decisions`], returning policies and all players'
    /// expected values on the host in the same transfer as validation.
    ///
    /// # Errors
    ///
    /// As for [`Self::prior_decisions`].
    pub fn prior_targets(
        &mut self,
        interior: impl Into<TreeRule>,
        priors: &[f64],
        update: impl Into<PriorUpdate>,
    ) -> Result<VectorTargets, Error> {
        let (batch, status) = self.project(TreeReadout::prior(interior, update), priors, false)?;
        let labels = batch.transfer(Some(status))?;
        Ok(VectorTargets {
            actions: labels.actions,
            players: labels.players,
            policy: labels.policy.into_vec(),
            value: labels.value.into_vec(),
        })
    }

    /// As [`Self::targets`], retaining the completed host transfers. The columns stay valid after the next pass and after dropping the forest.
    pub fn read_targets(
        &mut self,
        interior: impl Into<arbolearn::root::TreeRule>,
        root: Rule,
    ) -> Result<VectorTargets<HostColumn>, Error> {
        let (batch, status) = self.project(TreePolicy::new(interior, root).into(), &[], false)?;
        batch.transfer(Some(status))
    }
}

impl CudaDecisionBatch {
    pub(super) fn checked(self, status: Buffer) -> Result<Self, Error> {
        let bytes = super::fence::read(&self.client, vec![status.handle])?
            .pop()
            .ok_or(Error::Dimensions)?;
        support(u32::from_bytes(&bytes), self.rows(), self.actions)?;
        Ok(self)
    }

    pub(super) fn rows(&self) -> usize {
        self.value.len / self.players
    }

    /// Number of decisions, action slots, and players.
    #[must_use]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.rows(), self.actions, self.players)
    }

    /// Value this fixed policy using a scalar critic on the same GPU.
    /// This replaces all original player baselines and charges with the
    /// external critic's ordinary expected return.
    /// As for [`crate::DecisionBatch::with_critic`], the critic determines which actions are available to later Tree Backup and Retrace queries. The result shares both immutable input buffers and owns fresh values. A paired root batch supplies its critic scores. Selection scores and counts are unused. Only one validation word per row returns to the host.
    ///
    /// # Errors
    ///
    /// Rejects incompatible shapes, different devices, or a masked critic score under positive policy mass. All slots must have the same meaning in both inputs.
    pub fn with_critic(&self, critic: &CudaRootBatch) -> Result<Self, Error> {
        let (value, status) = self.evaluate(critic)?;
        Self {
            client: self.client.clone(),
            actions: self.actions,
            players: 1,
            scores: Some(critic.scores.clone()),
            priced: None,
            policy: self.policy.clone(),
            value,
        }
        .checked(status)
    }

    /// Evaluate the fixed policy once using the same Q and mask checks as
    /// [`Self::with_critic`]. The result owns the queued values. Read
    /// [the column](super::CudaRootValues::read) to check coverage and
    /// transfer one expectation per row in the same synchronization.
    ///
    /// # Errors
    ///
    /// Rejects mismatched dimensions or devices at submission. A masked
    /// critic score with positive policy mass fails at readback.
    pub fn critic_values(&self, critic: &CudaRootBatch) -> Result<super::CudaRootValues, Error> {
        let (value, status) = self.evaluate(critic)?;
        Ok(super::CudaRootValues::critic(
            self.client.clone(),
            value,
            status,
            self.actions,
        ))
    }

    fn evaluate(&self, critic: &CudaRootBatch) -> Result<(Buffer, Buffer), Error> {
        if self.actions != critic.actions || self.policy.len != critic.scores.len {
            return Err(Error::Dimensions);
        }
        if self.client.service_id() != critic.client.service_id() {
            return Err(Error::Device(
                "policy and critic must use the same CUDA device".into(),
            ));
        }
        let c = &self.client;
        let rows = self.rows();
        let value = Buffer::allocate::<f64>(c, rows);
        let status = Buffer::allocate::<u32>(c, rows);
        let split = self.actions <= 16 && rows >= 4096;
        if split {
            let levels = self.actions.max(8).next_power_of_two().ilog2();
            let block_rows = 128usize >> levels;
            kernel::reprice::launch(
                c,
                CubeCount::Static(rows.div_ceil(block_rows) as u32, 1, 1),
                CubeDim::new(c, 128),
                self.actions as u32,
                f64::MAX,
                self.policy.arg(),
                critic.scores.arg(),
                value.arg(),
                status.arg(),
                levels,
            );
        }
        kernel::evaluate::launch(
            c,
            kernel::blocks(rows, split),
            CubeDim::new(c, 128),
            self.actions as u32,
            f64::MAX,
            self.policy.arg(),
            critic.scores.arg(),
            value.arg(),
            status.arg(),
            split,
        );
        Ok((value, status))
    }

    /// Download a CPU snapshot for state-return queries. This keeps KL
    /// charges. Like [`Self::read`], it omits scalar Q and masks.
    ///
    /// # Errors
    ///
    /// Rejects failed transfers and invalid columns.
    pub fn read_decisions(&self) -> Result<crate::DecisionBatch, Error> {
        let Some(packed) = &self.priced else {
            let labels = self.read()?;
            return crate::DecisionBatch::try_from(VectorTargets {
                actions: self.actions,
                players: self.players,
                policy: labels.policy.into_vec(),
                value: labels.value.into_vec(),
            });
        };
        let columns = self
            .client
            .read(vec![self.policy.handle.clone(), packed.handle.clone()])
            .map_err(|e| Error::Device(e.to_string()))?;
        let [pi, values] = columns.try_into().map_err(|_| Error::Dimensions)?;
        let policy = HostColumn::new(pi, self.policy.len)?.into_vec();
        crate::DecisionBatch::priced(
            self.actions,
            self.players,
            policy,
            f64::from_bytes(&values),
            [self.rows()],
        )
    }

    /// Read the policy and payoff matrices, leaving the device batch intact.
    /// For state returns including the current KL charge, use [`Self::read_decisions`].
    ///
    /// # Errors
    ///
    /// Reports transfer failures or malformed columns.
    pub fn read(&self) -> Result<VectorTargets<HostColumn>, Error> {
        self.transfer(None)
    }

    fn transfer(&self, status: Option<Buffer>) -> Result<VectorTargets<HostColumn>, Error> {
        let mut handles = vec![self.policy.handle.clone(), self.value.handle.clone()];
        let check = status.is_some();
        if let Some(status) = status {
            handles.push(status.handle);
        }
        let mut columns = super::fence::read(&self.client, handles)?;
        if check {
            let words = columns.pop().ok_or(Error::Dimensions)?;
            support(u32::from_bytes(&words), self.rows(), self.actions)?;
        }
        let [policy, value] = columns.try_into().map_err(|_| Error::Dimensions)?;
        Ok(VectorTargets {
            actions: self.actions,
            players: self.players,
            policy: HostColumn::new(policy, self.policy.len)?,
            value: HostColumn::new(value, self.value.len)?,
        })
    }
}
