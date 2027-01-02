//! Estimate a scenario effect from the slots that see the last draw.
//! Use it only for comparing survivors, never for pruning or further visits.

use super::{Error, Finalists, Halving, Outcome};
use crate::root::Samples;

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct LastRound {
    // Record whether pruning ever compared different estimates at
    // equal coverage. Raw means across phases include scenario effects.
    pub(super) ranked: bool,
    complete: u32,
    rows: Vec<(usize, f64, f64)>,
}

impl Halving {
    // Every survivor has the same visit count at a round boundary.
    // A caller can stop between any two visits or extend the budget.
    // Record only the most recent round, never one entry per visit.
    pub(crate) fn observe(&mut self, slot: usize, prior: u32, mean: f64, value: f64) {
        let Some(last) = &mut self.shared else { return };
        if prior == 0 {
            return;
        }
        if last.complete != prior {
            last.complete = prior;
            last.rows.clear();
        }
        last.rows.push((slot, mean, value));
    }
}

impl LastRound {
    pub(super) fn snapshot(&self, width: usize) -> Self {
        // A newly requested phase can already have fewer active slots
        // than the previous round, before its first result arrives.
        if self.rows.len() >= width {
            return Self {
                ranked: self.ranked,
                ..Self::default()
            };
        }
        let mut partial = self.clone();
        // Terminal and live outcomes can arrive in different orders.
        partial.rows.sort_unstable_by_key(|&(slot, _, _)| slot);
        partial
    }
}

impl<A> Finalists<A> {
    // The survivor slots and the partial last round are both in original order. Merge them lazily so selecting one slot never clones actions.
    fn paired_scores(
        &self,
    ) -> Result<impl Iterator<Item = Result<(usize, f64), Error>> + '_, Error> {
        let last = self.shared.as_ref().ok_or(Error::InvalidConfig)?;
        let n = u64::from(last.complete);
        let k = last.rows.len();
        // Compute (k * (n * old_i + y_i) + sum(old_j - y_j)) /
        // (k * (n + 1)). Round only after the shared shock cancels.
        let mut offset = Samples::new();
        for &(_, old, y) in &last.rows {
            offset.add(old);
            offset.add(-y);
        }
        let mut pending = last.rows.iter().copied().peekable();
        Ok(self.slots.iter().copied().map(move |slot| {
            let mean = if let Some((_, old, y)) = pending.next_if(|&(i, _, _)| i == slot) {
                let mut adjusted = offset.clone();
                adjusted.add_counted(old, n * k as u64);
                adjusted.add_counted(y, k as u64);
                adjusted.average(k * (n as usize + 1))
            } else {
                self.root
                    .policy
                    .get(slot)
                    .ok_or(Error::InconsistentInformation)?
                    .mean
            };
            if pending
                .peek()
                .is_some_and(|&(i, _, _)| i <= slot || self.slots.last() == Some(&slot))
            {
                return Err(Error::InconsistentInformation);
            }
            mean.is_finite()
                .then_some((slot, mean))
                .ok_or(Error::InvalidUtility)
        }))
    }

    /// Original slot of the highest [paired estimate](Self::paired_estimates).
    /// Keep the earliest proposal in an exact tie. This reads only the surviving scores, without allocating a policy or cloning the proposals.
    ///
    /// # Errors
    ///
    /// Requires at least one survivor and the same conditions as
    /// [paired estimation](Self::paired_estimates).
    pub fn best_paired_slot(&self) -> Result<usize, Error> {
        crate::root::try_first_max(self.paired_scores()?)?
            .map(|(slot, _)| slot)
            .ok_or(Error::NoActions)
    }
}

impl<A: Clone> Finalists<A> {
    /// Estimate survivor returns on a common set of scenarios when the
    /// last budget increment covers only part of a round. The count and
    /// empirical probability of every surviving action stay unchanged.
    /// [`Self::root`] and [`Self::retained`] keep the observed means.
    ///
    /// Suppose `n` draws have been shared by every survivor. For the
    /// subset with another draw, subtract the subset's mean change from
    /// each updated mean. Comparisons within the subset use all `n+1`
    /// draws. Its mean relative to the other actions uses only the `n`
    /// common draws. A lone extra draw gives no paired comparison.
    ///
    /// This cancels additive effects shared by all actions. An interaction
    /// between the scenario and the action can make it worse. Adjusted
    /// estimates can also exceed the observed reward range. A complete
    /// round returns the ordinary retained outcome.
    ///
    /// # Errors
    ///
    /// Requires a halving search with [shared scenarios](crate::sampled::Scenarios::Shared)
    /// and [fresh outcomes](crate::sampled::Widening::Always). Returns
    /// [`Error::InvalidUtility`] if a corrected mean exceeds finite range.
    pub fn paired_estimates(&self) -> Result<Outcome<A>, Error> {
        let scores = self.paired_scores()?;
        let mut out = self.retained();
        for (arm, score) in out.policy.iter_mut().zip(scores) {
            arm.mean = score?.1;
        }
        Ok(out)
    }
}
