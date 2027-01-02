//! Detached policy and value planes from a resident scalar score table.

use super::super::fence;
use super::{CudaDecisionBatch, CudaRootBatch, CudaTraceBatch, Error, Rule, TraceSteps, snapshot};

#[cfg(test)]
mod profile;

impl CudaRootBatch {
    /// Keep a rule for repeated trace lookups. Share scores and retain
    /// both output planes without downloading them. The workspace can
    /// reuse a plane once the last reader drops its snapshot.
    ///
    /// # Errors
    ///
    /// Rejects unsupported rules or missing visit evidence. Reports device synchronization errors.
    pub fn prepare(&mut self, rule: Rule) -> Result<CudaDecisionBatch, Error> {
        let batch = self.enqueue(self.requested(rule)?)?;
        self.finish(std::slice::from_ref(&batch))?;
        Ok(batch)
    }

    /// Evaluate several policies on the same resident scores. Return independent
    /// snapshots in request order, sharing the critic and waiting once for all
    /// output columns. Each snapshot can outlive this workspace.
    ///
    /// # Errors
    ///
    /// Rejects an empty list or an invalid rule before launching the first
    /// kernel. As in [`Self::prepare`], a device error rejects the whole read.
    pub fn prepare_many(&mut self, rules: &[Rule]) -> Result<Vec<CudaDecisionBatch>, Error> {
        if rules.is_empty() {
            return Err(Error::Dimensions);
        }
        let requests = rules
            .iter()
            .map(|&r| self.requested(r))
            .collect::<Result<Vec<_>, _>>()?;
        let results = requests
            .into_iter()
            .map(|r| self.enqueue(r))
            .collect::<Result<Vec<_>, _>>()?;
        self.finish(&results)?;
        Ok(results)
    }

    fn finish(&self, batches: &[CudaDecisionBatch]) -> Result<(), Error> {
        // A consumer may use another stream. Include both planes of
        // every result, even when several kernels used the same rule.
        let planes = |b: &CudaDecisionBatch| [b.policy.handle.clone(), b.value.handle.clone()];
        if let [only] = batches {
            return fence::wait(&self.client, planes(only));
        }
        let handles = batches.iter().flat_map(planes).collect::<Vec<_>>();
        fence::wait(&self.client, handles)
    }

    fn enqueue(&mut self, rule: Rule) -> Result<CudaDecisionBatch, Error> {
        self.submit(rule, true)?;
        let client = &self.client;
        self.shared_outputs = true;
        Ok(CudaDecisionBatch {
            client: client.clone(),
            actions: self.actions,
            players: 1,
            scores: Some(self.scores.clone()),
            priced: None,
            policy: self.policy.clone(),
            value: self.value.clone(),
        })
    }
}

impl CudaDecisionBatch {
    /// Gather recorded successors using a fixed scalar policy. See [`CudaRootBatch::traces`].
    ///
    /// # Errors
    ///
    /// Requires a batch produced by [`CudaRootBatch::prepare`] or [`Self::with_critic`]. A policy without scalar action scores returns [`Error::Config`].
    pub fn traces(&self, steps: TraceSteps<'_>) -> Result<CudaTraceBatch, Error> {
        snapshot(self).actions(steps.lanes, self.action_inputs(steps)?)
    }

    /// Gather Tree Backup or Retrace and scan with one synchronized read of both the validation status and returns. Checks the same inputs as [`Self::traces`] followed by [`CudaTraceBatch::read`].
    pub fn read_action_returns(
        &self,
        steps: TraceSteps<'_>,
        gamma: f64,
        lambda: f64,
    ) -> Result<crate::cuda::HostColumn, Error> {
        crate::returns::validate(gamma, lambda)?;
        let (batch, status) =
            snapshot(self).lookup_actions(steps.lanes, self.action_inputs(steps)?);
        batch.read_lookup(status, 1, gamma, lambda)
    }

    fn action_inputs(&self, steps: TraceSteps<'_>) -> Result<Vec<f64>, Error> {
        if self.scores.is_none() {
            return Err(Error::Config);
        }
        steps.inputs(self.value.len, self.actions)
    }
}
