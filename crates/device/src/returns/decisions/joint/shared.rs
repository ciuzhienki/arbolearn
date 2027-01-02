//! Shared, immutable columns for evaluating multiple critics on the same policy.

use super::DecisionBatch;
use crate::{Error, TargetColumns, VectorTargets};
use std::sync::Arc;

/// An immutable column of [shared decisions](DecisionBatch::into_shared).
/// Cloning the column retains its allocation. It does not copy the elements.
#[derive(Clone, Debug, PartialEq)]
pub struct SharedColumn(Arc<Vec<f64>>);

impl AsRef<[f64]> for SharedColumn {
    fn as_ref(&self) -> &[f64] {
        self.0.as_slice()
    }
}

impl SharedColumn {
    /// Recover the original elements, copying only when another owner remains.
    #[must_use]
    pub fn into_vec(self) -> Vec<f64> {
        Arc::unwrap_or_clone(self.0)
    }
}

impl DecisionBatch {
    /// Preserve both allocations and make the policy cheap to reuse with
    /// [additional critics](DecisionBatch::revalue). This keeps the original
    /// player values, scores, mask and any charges until a critic is substituted.
    #[must_use]
    pub fn into_shared(self) -> DecisionBatch<SharedColumn> {
        let labels = self.labels;
        DecisionBatch {
            labels: VectorTargets {
                actions: labels.actions,
                players: labels.players,
                policy: SharedColumn(Arc::new(labels.policy)),
                value: SharedColumn(Arc::new(labels.value)),
            },
            evidence: self.evidence,
            costs: self.costs,
        }
    }
}

impl DecisionBatch<SharedColumn> {
    /// As [`Self::with_shared_critic`], sharing the policy matrix too.
    /// Each result owns only the new scalar value column and handles to the
    /// immutable policy, critic and optional mask. No earlier snapshot is
    /// modified. Use [`Self::critic_values`] if the critic is needed only once.
    ///
    /// ```
    /// use arbolearn_device::{DecisionBatch, VectorTargets};
    /// use std::sync::Arc;
    /// let policy = DecisionBatch::try_from(VectorTargets {
    ///     actions: 2, players: 1, policy: vec![0.25, 0.75], value: vec![1.],
    /// })?.into_shared();
    /// let row = policy.revalue(Arc::new(vec![0., 4.]), None, 1)?;
    /// assert_eq!(row.labels().value.as_ref(), [3.]);
    /// assert_eq!(policy.labels().value.as_ref(), [1.]);
    /// # Ok::<(), arbolearn_device::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Same dimension, support and worker checks as [`Self::critic_values`].
    pub fn revalue(
        &self,
        scores: Arc<Vec<f64>>,
        eligible: Option<Arc<Vec<bool>>>,
        workers: usize,
    ) -> Result<Self, Error> {
        let value = self.critic_values(&scores, eligible.as_deref().map(Vec::as_slice), workers)?;
        Ok(Self::snapshot(
            TargetColumns {
                actions: self.labels.actions,
                policy: self.labels.policy.clone(),
                value: SharedColumn(Arc::new(value)),
            },
            scores,
            eligible,
        ))
    }
}
