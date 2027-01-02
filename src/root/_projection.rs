//! Map proposal probabilities to the action coordinates used by an actor or learner.

use super::{
    _mean, Error, POLICY_TOLERANCE, TrainingTargets, Utility, decision_mass_with_tolerance, finite,
};

/// Evaluate a dense, fixed distribution using a second set of payoffs. The two slices use the same slots. Zero probabilities skip the corresponding payoff and allow arbitrary padding. Use [`TrainingTargets::try_evaluate`] for sparse actions or a fallible lookup.
///
/// ```
/// use arbolearn::root::evaluate_policy;
/// let q = [5., f64::NAN, -3.];
/// assert_eq!(evaluate_policy(&[0.75, 0., 0.25], &q)?, 3.);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::Dimensions`] for unequal lengths and [`Error::NonFinite`] for non-finite payoffs with positive probability. The probabilities must pass [`crate::root::decision_mass`]. The function normalizes the weights before taking the mean.
pub fn evaluate_policy<U: Utility>(policy: &[f64], critic: &[U]) -> Result<U, Error> {
    evaluate(policy, critic, std::iter::repeat(None))
}

/// Evaluate a fixed policy against a critic used for action corrections.
///
/// This extends [`evaluate_policy`] by checking the critic at eligible
/// actions with probability zero. A recording can still reference one of
/// those actions. With no mask all actions are eligible. Disabled slots
/// may contain padding but must have zero probability.
///
/// ```
/// use arbolearn::root::evaluate_masked_policy;
/// let q=[5.,f64::NAN,-3.];
/// let pi=[0.75,0.,0.25];
/// assert_eq!(evaluate_masked_policy(&pi,&q,Some(&[true,false,true]))?,3.);
/// assert!(evaluate_masked_policy(&pi,&q,None).is_err());
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
///
/// # Errors
///
/// Requires matching lengths, a valid distribution as in [`super::decision_mass`],
/// and finite payoffs for every eligible action. An uncovered positive
/// probability returns [`Error::NoDecision`] before any payoff error.
pub fn evaluate_masked_policy<U: Utility>(
    policy: &[f64],
    critic: &[U],
    eligible: Option<&[bool]>,
) -> Result<U, Error> {
    match eligible {
        Some(mask) if mask.len() != policy.len() => Err(Error::Dimensions),
        Some(mask) => evaluate(policy, critic, mask.iter().copied().map(Some)),
        None => evaluate(policy, critic, std::iter::repeat(Some(true))),
    }
}

// A sole unit probability needs neither a mass reduction nor a
// weighted sum. Do not drop a second weight even when 1 + w rounds to 1.
#[inline]
fn deterministic(policy: &[f64]) -> Option<usize> {
    let slot = policy.iter().position(|&p| p != 0.)?;
    if *policy.get(slot)? != 1. {
        return None;
    }
    policy
        .get(slot + 1..)?
        .iter()
        .fold(true, |ok, &p| ok & (p == 0.))
        .then_some(slot)
}

// Validate the support, payoffs and mass together. Only an absent flag
// (for a standalone expectation) can infer eligibility from the policy.
fn evaluate<U: Utility>(
    policy: &[f64],
    critic: &[U],
    flags: impl Iterator<Item = Option<bool>> + Clone,
) -> Result<U, Error> {
    if policy.len() != critic.len() {
        return Err(Error::Dimensions);
    }
    if policy.len() > 16
        && let Some(slot) = deterministic(policy)
    {
        if flags.clone().nth(slot) == Some(Some(false)) {
            return Err(Error::NoDecision);
        }
        let valid = critic
            .iter()
            .zip(flags)
            .enumerate()
            .fold(true, |valid, (i, (&x, flag))| {
                valid & (!flag.unwrap_or(i == slot) | finite(x))
            });
        if !valid {
            return Err(Error::NonFinite);
        }
        return critic.get(slot).copied().ok_or(Error::Dimensions);
    }
    evaluate_slots(policy.iter().copied().zip(critic.iter().copied()), flags)
}

// Dense critics and sampled proposals both supply a weight and payoff per slot. Provide one flag per slot or repeat a constant.
#[inline]
pub(crate) fn evaluate_slots<U: Utility>(
    rows: impl ExactSizeIterator<Item = (f64, U)> + Clone,
    flags: impl Iterator<Item = Option<bool>>,
) -> Result<U, Error> {
    let slots = rows.len();
    let (mut valid, mut covered) = (true, true);
    let mass = super::ordered_sum(rows.clone().zip(flags).map(|((p, x), flag)| {
        let on = flag.unwrap_or(p > 0.);
        covered &= (0. ..=1.).contains(&p) & (on | (p == 0.));
        valid &= !on | finite(x);
        p
    }));
    if !covered {
        return Err(Error::NoDecision);
    }
    super::policy_mass(mass, POLICY_TOLERANCE)?;
    if !valid {
        return Err(Error::NonFinite);
    }
    Ok(_mean::normalized(rows, mass, slots))
}

impl<A, U> TrainingTargets<A, U> {
    /// Evaluate a frozen policy with an independent estimate of each action's return. This leaves the original value intact. Each positive slot calls `payoff` once in order, even when an action repeats. A zero weight skips the call. The new return can use different player coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecision`] for an empty policy, probabilities outside `[0, 1]`, or total mass farther than `1e-10` from one. Valid policies are normalized. Returns [`Error::NonFinite`] for an invalid payoff.
    ///
    /// ```
    /// use arbolearn::root::{Branch, Rule};
    /// let best = Rule::GREEDY.targets(0, [Branch::new('a', 10.), Branch::new('b', 6.)])?;
    /// assert_eq!(best.value, Some(10.));
    /// assert_eq!(best.evaluate(|&a| if a == 'a' { 5. } else { 6. })?, 5.);
    /// # Ok::<(),arbolearn::root::Error>(())
    /// ```
    pub fn evaluate<V: Utility>(&self, mut payoff: impl FnMut(&A) -> V) -> Result<V, Error> {
        self.try_evaluate(|a| Ok(payoff(a)))
    }

    /// Evaluate the same positive slots as [`Self::evaluate`] with a fallible critic. A missing prediction can fail the lookup without substituting a zero payoff. The critic runs only after the policy passes validation.
    ///
    /// # Errors
    ///
    /// Propagates the first critic error and converts policy and numerical failures through `E::from`.
    pub fn try_evaluate<V: Utility, E: From<Error>>(
        &self,
        payoff: impl FnMut(&A) -> Result<V, E>,
    ) -> Result<V, E> {
        let mass = self.policy_mass()?;
        _mean::try_normalized(
            self.policy.iter().map(|(a, p)| (*p, a)),
            mass,
            self.policy.len(),
            payoff,
            || Error::NonFinite.into(),
        )
    }

    /// As [`Self::policy_mass`] with an absolute tolerance on the sum. For example, a source using single precision can require a larger tolerance. Every probability must still lie in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Rejects malformed labels or a tolerance outside `[0, 1)`.
    pub fn policy_mass_with_tolerance(&self, tolerance: f64) -> Result<f64, Error> {
        decision_mass_with_tolerance(self.policy.iter().map(|&(_, p)| p), tolerance)
    }

    /// Write a normalized distribution into an existing action row. The callback receives each proposal's position and action. Map repeated proposals to the same index to add their probabilities. Omitted actions receive zero. Return `None` for an unavailable action only if its probability is zero.
    ///
    /// This only changes the representation of a policy. Apply the rule before projecting. If the algorithm pools observed returns before comparing actions, do that before applying the rule.
    ///
    /// ```
    /// use arbolearn::root::TrainingTargets;
    /// let targets = TrainingTargets {
    ///     policy: vec![('b',0.5),('a',0.25),('b',0.25),('x',0.)],
    ///     value:Some(2.),
    /// };
    /// let legal = ['c','b','a'];
    /// let mut row = [f64::NAN;3];
    /// targets.write_policy(&mut row, |_,a| legal.iter().position(|x|x==a))?;
    /// assert_eq!(row,[0.,0.75,0.25]);
    /// # Ok::<(),arbolearn::root::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checks [`Self::policy_mass`]. A missing index for a positive probability or an index outside the destination gives [`Error::Dimensions`]. Every error clears the destination.
    pub fn write_policy(
        &self,
        row: &mut [f64],
        index: impl FnMut(usize, &A) -> Option<usize>,
    ) -> Result<(), Error> {
        self.write_policy_with_tolerance(row, index, POLICY_TOLERANCE)
    }

    /// As [`Self::write_policy`], with the rounding tolerance of [`Self::policy_mass_with_tolerance`].
    ///
    /// # Errors
    ///
    /// Same mapping checks as [`Self::write_policy`]. Also rejects a tolerance outside `[0, 1)`.
    pub fn write_policy_with_tolerance(
        &self,
        row: &mut [f64],
        mut index: impl FnMut(usize, &A) -> Option<usize>,
        tolerance: f64,
    ) -> Result<(), Error> {
        row.fill(0.);
        self.policy_mass_with_tolerance(tolerance)?;
        for (slot, (action, p)) in self.policy.iter().enumerate() {
            let destination = index(slot, action);
            if destination.is_none() && *p == 0. {
                continue;
            }
            let Some(cell) = destination.and_then(|i| row.get_mut(i)) else {
                row.fill(0.);
                return Err(Error::Dimensions);
            };
            *cell += *p;
        }
        // Sum in destination order. A change of grouping can move a probability just above one if we divide by the original mass.
        let total = super::ordered_sum(row.iter().copied());
        if total != 1. {
            for p in row {
                *p /= total;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod _tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utility::GeneralSum;

    #[test]
    fn dense_critics_normalize_near_unit_mass_and_ignore_only_zero_weight_slots() {
        let policy = [0.25, 0., 0.75 + 1e-12];
        let q = [
            GeneralSum([f64::MAX, 8.]),
            GeneralSum([f64::NAN, 1.]),
            GeneralSum([f64::MAX, -4.]),
        ];
        let value = evaluate_policy(&policy, &q).unwrap();
        assert_eq!(value.0[0], f64::MAX);
        let expected = (2. - 4. * (0.75 + 1e-12)) / (1. + 1e-12);
        assert!((value.0[1] - expected).abs() < 1e-15);
        assert_eq!(evaluate_policy(&[0., 1., 0.], &q), Err(Error::NonFinite));
        assert_eq!(evaluate_policy(&[1., 1., 0.], &q), Err(Error::NoDecision));
        assert_eq!(evaluate_policy(&[0., 1.], &q), Err(Error::Dimensions));
    }
}

#[test]
fn masked_values_validate_all_recordable_actions_and_prioritize_coverage() {
    use crate::utility::GeneralSum;
    let q = [
        GeneralSum([2., 3.]),
        GeneralSum([f64::NAN, 0.]),
        GeneralSum([-4., 2.]),
    ];
    let mask = [true, false, true];
    for t in [0., -1e-12, 1e-12] {
        let pi = [0.25 + t, 0., 0.75];
        assert_eq!(
            evaluate_masked_policy(&pi, &q, Some(&mask)),
            evaluate_policy(&pi, &q)
        );
        assert_eq!(evaluate_masked_policy(&pi, &q, None), Err(Error::NonFinite));
        assert_eq!(
            evaluate_masked_policy(&pi, &q, Some(&[true, true, false])),
            Err(Error::NoDecision)
        );
    }
    for pi in [
        [-0.5, 0.5, 1.],
        [f64::NAN, 0., 1.],
        [1., 0., 1.],
        [0., 0., 0.],
        [0., 1., 0.],
    ] {
        assert_eq!(
            evaluate_masked_policy(&pi, &q, Some(&mask)),
            Err(Error::NoDecision)
        );
    }
    assert_eq!(
        evaluate_masked_policy(&[1., 0., 0.], &q, Some(&[])),
        Err(Error::Dimensions)
    );
    assert_eq!(
        evaluate_masked_policy(&[1.], &q, None),
        Err(Error::Dimensions)
    );
}

#[test]
#[allow(clippy::indexing_slicing)]
fn deterministic_rows_still_validate_the_critic_and_the_entire_tail() {
    for width in [17, 24, 31, 32, 257, 512] {
        for slot in [0, 1, width / 2, width - 1] {
            let mut p = vec![0.; width];
            let mut q = vec![1.; width];
            let mut legal = vec![true; width];
            let extra = (slot + 1) % width;
            p[slot] = 1.;
            q[slot] = -0.;
            q[extra] = f64::INFINITY;
            assert_eq!(
                evaluate_policy(&p, &q).map(f64::to_bits),
                Ok((-0_f64).to_bits())
            );
            assert_eq!(
                evaluate_masked_policy(&p, &q, Some(&legal)),
                Err(Error::NonFinite)
            );
            legal[slot] = false;
            assert_eq!(
                evaluate_masked_policy(&p, &q, Some(&legal)),
                Err(Error::NoDecision)
            );
            legal[slot] = true;
            legal[extra] = false;
            assert_eq!(
                evaluate_masked_policy(&p, &q, Some(&legal)).map(f64::to_bits),
                Ok((-0_f64).to_bits())
            );
            p[extra] = f64::from_bits(1);
            assert_eq!(
                evaluate_masked_policy(&p, &q, Some(&legal)),
                Err(Error::NoDecision)
            );
            assert_eq!(evaluate_policy(&p, &q), Err(Error::NonFinite));
            p[extra] = f64::NAN;
            assert_eq!(evaluate_policy(&p, &q), Err(Error::NoDecision));
        }
    }
}
