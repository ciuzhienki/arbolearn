//! Execute a proposed finite-state policy with a separate guard at
//! each remaining horizon. Both policies use the original transition law.

use super::{Error, Mdp, Plan};
use crate::rl::control::FrozenPolicy;
use crate::root::guard_policy;

impl Mdp {
    /// Change the baseline toward the candidate with [`guard_policy`] on every decision. Use [`Self::mixture_from_targets`] to supply predictions from two searches. Terminal rows are all zero.
    ///
    /// Pop one policy per real transition. At each horizon the guard compares both choices followed by the **baseline** for the remaining steps. The value returned with a draw instead includes the guarded policies in all later steps. Following the stack from the end is at least as good in expectation as the baseline at every state on this model, up to rounding. Changing the model or taking the mode can lose this property.
    ///
    /// This keeps changes within the proposed direction at each slot. Use [`Self::mixture_union`] followed by [`Self::countdown`] if any combination of supported actions is acceptable. Storing all policy rows requires space proportional to `steps * states * actions`.
    ///
    /// ```
    /// use arbolearn::rl::{Discrete, Policy, mdp::{Mdp, Branch}};
    /// use arbolearn::rng::Rng;
    /// let model = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1.,1,3.)], vec![Branch::new(1.,0,1.)]],
    ///     vec![vec![],vec![]],
    /// ])?;
    /// let cash = [[1.,0.], [0.,0.]];
    /// let wait = [[0.,1.], [0.,0.]];
    /// let mut plan = model.guarded_countdown(&cash, &wait, 1., 2)?;
    /// let obs = Discrete::new(0, [0,1]);
    /// let mut rng = Rng::new(7);
    /// let first = plan.pop().unwrap().act(&obs, &mut rng)?;
    /// assert_eq!((first.action, first.info.value), (1,4.));
    /// assert_eq!(plan.pop().unwrap().act(&obs,&mut rng)?.action, 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checks masks and probabilities as in [`Self::evaluate_mixture`], a positive horizon, a discount in `[0,1]`, and finite returns.
    pub fn guarded_countdown(
        &self,
        baseline: &[impl AsRef<[f64]>],
        candidate: &[impl AsRef<[f64]>],
        gamma: f64,
        steps: usize,
    ) -> Result<Vec<FrozenPolicy<'static>>, Error> {
        if !(0. ..=1.).contains(&gamma) || steps == 0 {
            return Err(Error::Iteration);
        }
        let plan = Plan::mixture(self, baseline)?;
        if candidate.len() != self.states() {
            return Err(Error::Shape);
        }
        for (s, row) in candidate.iter().enumerate() {
            self.visit_distribution(s, row.as_ref(), |_, _, _| Ok(()))?;
        }
        let mut layers = Vec::new();
        layers.try_reserve_exact(steps).map_err(|_| Error::Shape)?;
        let mut reference = vec![0.; self.states()];
        let mut guarded = reference.clone();
        let mut update = reference.clone();
        let mut bounds = vec![(0., 0.); self.actions()];
        let mut policy = Vec::with_capacity(self.states());
        for _ in 0..steps {
            policy.clear();
            for (state, (p, q)) in baseline.iter().zip(candidate).enumerate() {
                let (p, q) = (p.as_ref(), q.as_ref());
                if self.legal(state).ok_or(Error::Shape)?.is_empty() {
                    policy.push(vec![0.; self.actions()]);
                    continue;
                }
                // The guard ignores unused slots. In particular, an unrelated
                // extreme action cannot overflow while testing this change.
                for (a, ((l, h), (&old, &new))) in
                    bounds.iter_mut().zip(p.iter().zip(q)).enumerate()
                {
                    if old > 0. || new > 0. {
                        *l = self.action_value(state, a, gamma, &reference)?;
                        *h = *l;
                    }
                }
                policy.push(guard_policy(p, q, &bounds).map_err(|_| Error::Policy { state })?);
            }
            Plan::mixture(self, &policy)?.sweep(gamma, &guarded, &mut update)?;
            std::mem::swap(&mut update, &mut guarded);
            layers.push(self.freeze_mixture(&policy, &guarded)?);
            if layers.len() < steps {
                plan.sweep(gamma, &reference, &mut update)?;
                std::mem::swap(&mut update, &mut reference);
            }
        }
        Ok(layers)
    }
}

#[cfg(test)]
mod _tests;
