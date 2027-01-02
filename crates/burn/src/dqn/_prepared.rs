//! Cache replay inputs without caching value predictions.

use super::{Batch, DecisionRule, Discrete, Dqn, Error, Feedback, Network, Row, Rule, Update};
use crate::_parallel::{Partition, Pending};

/// Reusable device inputs for one DQN optimizer step.
///
/// [`Dqn::prepare_with_rule`] freezes the successor rule, legal order,
/// and any priors. Every update still evaluates the current networks.
/// [`Dqn::prepare_returns`] stores fixed targets instead. Both own their
/// tensors, so the original replay rows can be dropped. Retain a bounded
/// number of batches to limit device memory.
pub struct PreparedBatch {
    pub(super) data: Partition<Batch>,
    #[cfg(feature = "profile-graph")]
    origin: (std::thread::ThreadId, cubecl_environment::stream::StreamId),
    dimensions: [usize; 2],
    bootstrap: Option<(Rule, f64)>,
}

impl PreparedBatch {
    // Only a whole-fit graph retains inputs directly. Recorded gradient
    // updates instead copy ordinary batch tensors into private slots.
    #[cfg(feature = "profile-graph")]
    pub(super) fn check_recording(&self) -> Result<(), Error> {
        if self.origin.0 != std::thread::current().id() {
            return Err(Error::Cuda("capturing replay prepared on another thread"));
        }
        if self.origin.1 != cubecl_environment::stream::StreamId::current() {
            return Err(Error::Cuda("capturing replay prepared on another stream"));
        }
        // A host projection cannot consume predictions during capture.
        if self
            .data
            .single()
            .ok_or(Error::Dimensions)?
            .uses_host_projection()
        {
            return Err(Error::Cuda("capturing a host prior projection"));
        }
        Ok(())
    }

    /// Number of recorded actions, including rows with no successor.
    pub fn rows(&self) -> usize {
        self.data.rows
    }
}

impl<M: Network> Dqn<M> {
    pub(super) fn dimensions(&self) -> [usize; 2] {
        [self.online.inputs(), self.online.outputs()]
    }

    /// Validate and upload rows for repeated updates with one successor
    /// rule. Use [`Argmax`](arbolearn::root::Rule::Argmax) for the same backup
    /// as [`Self::update`]. Rebuild the batch when a prior changes.
    ///
    /// # Errors
    ///
    /// Checks inputs and decision rule as in [`Self::update_with_rule`].
    pub fn prepare_with_rule<S: AsRef<[f32]>, I>(
        &self,
        rows: &[&Row<S, I>],
        rule: impl DecisionRule<Discrete<S, usize>, usize>,
    ) -> Result<PreparedBatch, Error> {
        let dimensions = self.dimensions();
        let [inputs, outputs] = dimensions;
        let data = self.devices.prepare(rows.len(), |range, device| {
            let rows = rows.get(range).ok_or(Error::Dimensions)?;
            Batch::new(rows, inputs, outputs, self.config, &rule, device)
        })?;
        Ok(PreparedBatch {
            data,
            #[cfg(feature = "profile-graph")]
            origin: (
                std::thread::current().id(),
                cubecl_environment::stream::StreamId::current(),
            ),
            dimensions,
            bootstrap: Some((self.config.rule, self.config.gamma)),
        })
    }

    /// Validate and upload fixed action returns as in [`Self::update_returns`].
    /// Successor observations and bootstrap configuration are unused.
    ///
    /// # Errors
    ///
    /// Checks observations, actions, target count and finite single precision.
    pub fn prepare_returns<S: AsRef<[f32]>, I>(
        &self,
        rows: &[&Row<S, I>],
        targets: &[f64],
    ) -> Result<PreparedBatch, Error> {
        if rows.len() != targets.len() {
            return Err(Error::ValueTarget);
        }
        let dimensions = self.dimensions();
        let [inputs, outputs] = dimensions;
        let data = self.devices.prepare(rows.len(), |range, device| {
            let targets = targets.get(range.clone()).ok_or(Error::Dimensions)?;
            let rows = rows.get(range).ok_or(Error::Dimensions)?;
            Batch::returns(rows, targets, inputs, outputs, device)
        })?;
        Ok(PreparedBatch {
            data,
            #[cfg(feature = "profile-graph")]
            origin: (
                std::thread::current().id(),
                cubecl_environment::stream::StreamId::current(),
            ),
            dimensions,
            bootstrap: None,
        })
    }

    /// Train on a retained batch, including the normal target sync schedule.
    /// Compatible learners can share the data. Keep the meanings of
    /// input features and action slots fixed.
    ///
    /// # Errors
    ///
    /// Checks model dimensions, device partitions and, for a bootstrap,
    /// the discount and selector. The usual loss and gradient checks apply.
    pub fn update_prepared(&mut self, batch: &PreparedBatch) -> Result<Update, Error> {
        self.at_rate(self.config.learning_rate).prepared(batch)
    }

    /// Apply one optimizer step per retained batch at the configured rate.
    /// The target network follows its usual synchronization schedule,
    /// including any boundaries within the group. On one device all losses
    /// are read together. Keep groups bounded to limit temporary storage.
    ///
    /// When every batch has one shard, Double DQN can reuse the same
    /// frozen scores for selection and evaluation in the step immediately
    /// after a target copy within this group. Frozen inference must give
    /// repeatable scores for the same inputs and weights. Sharing a single
    /// random draw between the two roles can change the backup.
    ///
    /// As for replica training, use a network without mutable side effects.
    ///
    /// # Errors
    ///
    /// Rejects an empty group and any error of [`Self::update_prepared`].
    /// No weights, moments, target snapshot or step count are committed
    /// until every step has succeeded.
    pub fn fit_prepared<'a>(
        &mut self,
        batches: impl IntoIterator<Item = &'a PreparedBatch>,
    ) -> Result<Vec<Update>, Error> {
        let batches: Vec<_> = batches.into_iter().collect();
        if batches.is_empty() {
            return Err(Error::EmptyBatch);
        }
        if self.updates.checked_add(batches.len() as u64).is_none() {
            return Err(Error::InvalidInterval);
        }
        for batch in &batches {
            self.compatible(batch)?;
        }
        let mut staged = self.stage();
        let reports = if batches.iter().all(|b| b.data.single().is_some()) {
            let (next, mut reports, pending) =
                staged.submit(&batches, Pending::step, |_, data, online, target| {
                    data.loss(online, Some(target), None)
                })?;
            for (report, value) in reports.iter_mut().zip(pending.finish(&next.online)?) {
                report.loss = value;
            }
            staged = next;
            reports
        } else {
            batches
                .into_iter()
                .map(|b| staged.update_prepared(b))
                .collect::<Result<_, _>>()?
        };
        *self = staged;
        Ok(reports)
    }

    pub(super) fn submit(
        mut self,
        batches: &[&PreparedBatch],
        mut step: impl FnMut(
            &mut Pending,
            M,
            &mut burn::optim::ModuleOptimizer,
            f64,
            burn::tensor::Tensor<1>,
        ) -> Result<M, Error>,
        mut objective: impl FnMut(
            usize,
            &Batch,
            &M,
            super::_batch::Target<'_, M>,
        ) -> Result<burn::tensor::Tensor<1>, Error>,
    ) -> Result<(Self, Vec<Update>, Pending), Error> {
        let mut reports = Vec::with_capacity(batches.len());
        let mut pending = Pending::new(batches.len());
        // The starting target could come from a checkpoint or a manual
        // override. Only rely on a copy made within this transaction.
        let mut synchronized = false;
        for (index, batch) in batches.iter().enumerate() {
            let data = batch.data.single().ok_or(Error::Dimensions)?;
            let target = if synchronized {
                super::_batch::Target::Synchronized(&self.target)
            } else {
                super::_batch::Target::Independent(&self.target)
            };
            let loss = objective(index, data, &self.online, target)?;
            self.online = step(
                &mut pending,
                self.online,
                &mut self.optimizer,
                self.config.learning_rate,
                loss,
            )?;
            // Advance the clock now. The next bootstrap may already need
            // this exact online snapshot as its target.
            let report = self.finish(0., None);
            synchronized = report.synced;
            reports.push(report);
        }
        Ok((self, reports, pending))
    }

    pub(super) fn compatible(&self, batch: &PreparedBatch) -> Result<(), Error> {
        if batch.dimensions != self.dimensions()
            || batch
                .bootstrap
                .is_some_and(|pair| pair != (self.config.rule, self.config.gamma))
        {
            return Err(Error::Dimensions);
        }
        batch.data.check(&self.devices)
    }
}

impl<M: Network> super::DqnStep<'_, M> {
    pub(super) fn retained(
        self,
        batch: &PreparedBatch,
        feedback: Feedback<'_>,
    ) -> Result<Update, Error> {
        self.agent.compatible(batch)?;
        let mut batches = batch.data.batches();
        self.train(batch.rows(), feedback, |_, _| {
            batches.next().ok_or(Error::Dimensions)
        })
    }
}
