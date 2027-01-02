//! The same stored root can come from a live model or a retained forest.
//! Borrow the action payoffs from nested rows or contiguous columns.
use super::Target;
use arbolearn::root::{Error, PolicyCost, normalize_vector_policy};

pub(in crate::planner) struct Report<'a, Q> {
    pub actor: usize,
    pub recommendation: Option<usize>,
    pub visits: &'a [u32],
    pub scores: &'a [Q],
    pub priors: &'a [f64],
    pub policy: &'a mut [f64],
    pub value: &'a mut [f64],
}

impl<Q: AsRef<[f64]>> Report<'_, Q> {
    // Full precision improved targets bypass this call. Only an imported
    // single precision policy needs normalization before replay.
    pub(in crate::planner) fn apply(
        self,
        target: Target,
        mask: &mut Vec<bool>,
    ) -> Result<PolicyCost, Error> {
        match target {
            Target::Improved => {
                normalize_vector_policy(self.policy, self.scores, self.value, 1e-6)?
            }
            Target::Recommended => {
                let action = self.recommendation.ok_or(Error::NoDecision)?;
                let q = self.scores.get(action).ok_or(Error::Dimensions)?.as_ref();
                if q.len() != self.value.len() {
                    return Err(Error::Dimensions);
                }
                self.policy.fill(0.);
                *self.policy.get_mut(action).ok_or(Error::Dimensions)? = 1.;
                self.value.copy_from_slice(q);
            }
            Target::Weighted(rule) => {
                mask.clear();
                mask.extend(self.visits.iter().map(|&n| n > 0));
                rule.write_vector_targets(
                    self.actor,
                    self.scores,
                    Some(self.visits),
                    Some(mask),
                    self.policy,
                    self.value,
                )?;
            }
            Target::Prior(update) => {
                return update.write_visited_rows_with_cost(
                    self.actor,
                    self.scores,
                    self.visits,
                    self.priors,
                    self.policy,
                    self.value,
                );
            }
        }
        Ok(PolicyCost::default())
    }
}
