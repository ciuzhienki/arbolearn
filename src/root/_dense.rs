//! Fit one distribution into the caller's flat action buffers.

use super::{_mean::mean_with_counts, _scores::check_critic, Error, Rule};
mod visits;

/// Validate an imported policy, normalize it in place and evaluate all players.
/// Accepts rounded probabilities from another precision. The same policy is
/// applied to every coordinate using the reduction from [`Rule::write_vector_targets`].
/// Zero-probability rows can contain nonfinite padding.
///
/// # Errors
///
/// Checks total mass and each probability as in [`super::decision_mass_with_tolerance`].
/// Each action must have one score per player and at least one player. Supported
/// payoffs must be finite. Both outputs stay unchanged on failure.
///
/// ```
/// use arbolearn::root::normalize_vector_policy;
/// let mut policy = [f64::from(1.0_f32 / 3.0); 3];
/// let q = [[3., 0.], [0., 6.], [0., 0.]];
/// let mut value = [0.; 2];
/// normalize_vector_policy(&mut policy, &q, &mut value, 1e-6)?;
/// assert_eq!(policy, [1. / 3.; 3]);
/// assert_eq!(value, [1., 2.]);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
pub fn normalize_vector_policy<T: AsRef<[f64]>>(
    policy: &mut [f64],
    q: &[T],
    value: &mut [f64],
    tolerance: f64,
) -> Result<(), Error> {
    if value.is_empty()
        || policy.len() != q.len()
        || q.iter().any(|row| row.as_ref().len() != value.len())
    {
        return Err(Error::Dimensions);
    }
    let mass = super::decision_mass_with_tolerance(policy.iter().copied(), tolerance)?;
    let scores = q.iter().map(AsRef::as_ref);
    if policy
        .iter()
        .zip(scores.clone())
        .any(|(&p, row)| p > 0. && !row.iter().all(|v| v.is_finite()))
    {
        return Err(Error::NonFinite);
    }
    if mass != 1. {
        for p in &mut *policy {
            *p /= mass;
        }
    }
    evaluate_rows(policy, scores, value);
    Ok(())
}

pub(super) fn evaluate_rows<'a>(
    policy: &[f64],
    rows: impl Iterator<Item = &'a [f64]> + Clone,
    value: &mut [f64],
) {
    evaluate_columns(policy, rows, None::<std::iter::Empty<u64>>, value)
}

// Every source vector has the checked player width, including padding.
// Keep zero-weight slots aligned with the original visit column.
#[allow(clippy::indexing_slicing)]
fn evaluate_columns<'a>(
    policy: &[f64],
    rows: impl Iterator<Item = &'a [f64]> + Clone,
    counts: Option<impl Iterator<Item = u64> + Clone>,
    value: &mut [f64],
) {
    for (p, dst) in value.iter_mut().enumerate() {
        let weighted = policy
            .iter()
            .zip(rows.clone())
            .map(|(&w, scores)| (w, scores[p]));
        *dst = mean_with_counts(weighted, counts.clone());
    }
}

impl Rule {
    /// Fit one policy from the acting player's scores and evaluate every player's return under it. Use when the player count is only known at runtime. `q` has one vector per action. `policy` has one entry per action and `value` one per player.
    ///
    /// The mask, visit counts and treatment of padding match [`Self::write_targets`]. No intermediate matrix is built.
    ///
    /// # Errors
    ///
    /// All vectors must have the same number of players and contain the acting coordinate. Every coordinate of an eligible action must be finite. The rule must be valid on the available slots. Discard the output buffers on error.
    pub fn write_vector_targets<T: AsRef<[f64]>>(
        self,
        player: usize,
        q: &[T],
        visits: Option<&[u32]>,
        legal: Option<&[bool]>,
        policy: &mut [f64],
        value: &mut [f64],
    ) -> Result<(), Error> {
        if player >= value.len()
            || q.len() != policy.len()
            || visits.is_some_and(|ns| ns.len() != q.len())
            || legal.is_some_and(|mask| mask.len() != q.len())
            || q.iter().any(|v| v.as_ref().len() != value.len())
        {
            return Err(Error::Dimensions);
        }
        let rows = q.iter().enumerate().map(|(i, scores)| {
            let count = visits.and_then(|ns| ns.get(i)).copied().unwrap_or(1);
            let enabled = legal.is_none_or(|m| m.get(i) == Some(&true));
            (scores.as_ref(), count, enabled)
        });
        self.write_rows(player, rows, policy, value)
    }

    /// Fit the acting player's policy on visited actions and write the full payoff vector. The row-major `q` has one contiguous vector per action. The length of `value` determines the number of players.
    ///
    /// This is [`Self::write_vector_targets`] with the mask `visits > 0`, without building a separate mask or allocating per action. Completed scores for unvisited actions are ignored.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions, non-finite visited payoffs and rules that cannot be applied to this support. Discard both outputs on error.
    pub fn write_visited_targets(
        self,
        player: usize,
        q: &[f64],
        visits: &[u32],
        policy: &mut [f64],
        value: &mut [f64],
    ) -> Result<(), Error> {
        if player >= value.len()
            || policy.len() != visits.len()
            || policy.len().checked_mul(value.len()) != Some(q.len())
        {
            return Err(Error::Dimensions);
        }
        // Keep a small visited set on the stack and reduce common one- and two-player payoffs in a single pass.
        if visits.len() <= 64 {
            match value.len() {
                1 => return self.compact::<1>(player, q, visits, policy, value),
                2 => return self.compact::<2>(player, q, visits, policy, value),
                _ => {}
            }
        }
        let rows = q
            .chunks_exact(value.len())
            .zip(visits)
            .map(|(scores, &n)| (scores, n, n > 0));
        self.write_rows(player, rows, policy, value)
    }

    // The caller checked the actor, width, and output lengths. The active indices form an increasing subsequence of at most 64 slots.
    #[allow(clippy::indexing_slicing)]
    fn compact<const P: usize>(
        self,
        player: usize,
        q: &[f64],
        visits: &[u32],
        policy: &mut [f64],
        value: &mut [f64],
    ) -> Result<(), Error> {
        use crate::utility::GeneralSum;
        let mut active = [0u8; 64];
        let mut n = 0;
        let rows = q.as_chunks::<P>().0;
        for (slot, (&count, row)) in (0u8..).zip(visits.iter().zip(rows)) {
            if count > 0 {
                if !row.iter().all(|x| x.is_finite()) {
                    return Err(Error::NonFinite);
                }
                active[n] = slot;
                policy[n] = if self == Self::Visits {
                    f64::from(count)
                } else {
                    row[player]
                };
                n += 1;
            }
        }
        self.normalize(&mut policy[..n], n)?;
        let mean = super::_mean::reduce(
            active[..n]
                .iter()
                .zip(policy.iter())
                .map(|(&i, &w)| (w, GeneralSum(rows[usize::from(i)]))),
            (self == Self::Visits).then(|| {
                active[..n]
                    .iter()
                    .map(|&i| u64::from(visits[usize::from(i)]))
            }),
            Some(visits.len()),
            1.,
        );
        value.copy_from_slice(&mean.0);

        // Scatter backwards in place. Each destination is at or to the right of its source.
        policy[n..].fill(0.);
        for i in (0..n).rev() {
            let w = std::mem::take(&mut policy[i]);
            policy[usize::from(active[i])] = w;
        }
        Ok(())
    }

    fn write_rows<'a>(
        self,
        player: usize,
        rows: impl Iterator<Item = (&'a [f64], u32, bool)> + Clone,
        policy: &mut [f64],
        value: &mut [f64],
    ) -> Result<(), Error> {
        let mut eligible = 0;
        for (dst, (scores, count, enabled)) in policy.iter_mut().zip(rows.clone()) {
            if enabled {
                if !scores.iter().all(|v| v.is_finite()) {
                    return Err(Error::NonFinite);
                }
                eligible += 1;
            }
            *dst = match (self, enabled) {
                (Self::Visits, true) => f64::from(count),
                (Self::Visits, false) => 0.,
                (_, true) => *scores.get(player).ok_or(Error::Dimensions)?,
                (_, false) => f64::NEG_INFINITY,
            };
        }
        self.normalize(policy, eligible)?;
        let counts = (self == Self::Visits).then(|| rows.clone().map(|(_, n, _)| u64::from(n)));
        evaluate_columns(policy, rows.map(|(scores, _, _)| scores), counts, value);
        Ok(())
    }

    /// Write a scalar root policy in original slot order and return its expected Q. Use for dense search output or a batch of one-step estimates. Masked slots receive zero probability and their Q values may be padding. With no counts, each eligible slot represents one visit. Only [`Self::Visits`] reads the counts.
    ///
    /// Rows up to 64 actions use no heap allocation. Wider rows need scratch space only for [`Self::Elite`].
    ///
    /// ```
    /// use arbolearn::root::Rule;
    /// let mut policy = [0.; 3];
    /// let q = [3., f64::NAN, 5.];
    /// let legal = [true, false, true];
    /// let value = Rule::EpsilonGreedy(0.5).write_targets(&q, None, Some(&legal), &mut policy)?;
    /// assert_eq!(policy, [0.25, 0., 0.75]);
    /// assert_eq!(value, 4.5);
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// All supplied buffers must have the same length. The other checks match [`Self::targets`] on the eligible branches. On failure discard the scratch contents of `policy`.
    pub fn write_targets(
        self,
        q: &[f64],
        visits: Option<&[u32]>,
        legal: Option<&[bool]>,
        policy: &mut [f64],
    ) -> Result<f64, Error> {
        self.dense(q, None, visits, legal, policy)
    }

    /// Write the policy from `scores` and return its expectation under a separate `critic`. Both rows use the same slots. Counts and masks have the same meaning as in [`Self::write_targets`]. Even a legal action with zero probability must have a finite critic value.
    ///
    /// ```
    /// use arbolearn::root::Rule;
    /// let mut policy = [0.; 3];
    /// let q = [1., f64::NAN, 1.];
    /// let v = [-4., f64::NAN, 12.];
    /// let value = Rule::GREEDY.write_targets_with(
    ///     &q, &v, None, Some(&[true, false, true]), &mut policy,
    /// )?;
    /// assert_eq!((policy, value), ([0.5, 0., 0.5], 4.));
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Self::write_targets`]. The critic must also match the selector width. Discard the policy on error.
    pub fn write_targets_with(
        self,
        scores: &[f64],
        critic: &[f64],
        visits: Option<&[u32]>,
        legal: Option<&[bool]>,
        policy: &mut [f64],
    ) -> Result<f64, Error> {
        self.dense(scores, Some(critic), visits, legal, policy)
    }

    fn dense(
        self,
        q: &[f64],
        critic: Option<&[f64]>,
        visits: Option<&[u32]>,
        legal: Option<&[bool]>,
        policy: &mut [f64],
    ) -> Result<f64, Error> {
        if q.len() != policy.len()
            || critic.is_some_and(|c| c.len() != q.len())
            || visits.is_some_and(|ns| ns.len() != q.len())
            || legal.is_some_and(|mask| mask.len() != q.len())
        {
            return Err(Error::Dimensions);
        }
        if self == Self::Argmax {
            let (slot, payoff) = super::_scores::selected(q, critic, legal)?;
            policy.fill(0.);
            *policy.get_mut(slot).ok_or(Error::Dimensions)? = 1.;
            return Ok(payoff);
        }
        if matches!(self, Self::EpsilonGreedy(0.) | Self::Elite(1))
            && (critic.is_some() || super::_winner::shared_width(q.len(), legal.is_some()))
        {
            return super::_winner::shared(q, critic.unwrap_or(q), legal, Some(policy));
        }
        // Both score columns must be finite at every legal slot, even
        // when the rule would assign no mass to this action or row.
        if let Some(c) = critic {
            check_critic(c, legal)?;
        }
        self.fill_weights(q, visits, legal, policy)?;
        let payoff = critic.unwrap_or(q);
        Ok(mean_with_counts(
            policy.iter().copied().zip(payoff.iter().copied()),
            (self == Self::Visits).then(|| {
                (0..payoff.len())
                    .map(|i| visits.and_then(|v| v.get(i)).map_or(1, |&n| u64::from(n)))
            }),
        ))
    }

    // Buffers already have the same width. A sampler needs no payoff reduction.
    // The sampling path always has one visit per slot and no mask.
    #[inline(always)]
    pub(super) fn fill_weights(
        self,
        q: &[f64],
        visits: Option<&[u32]>,
        legal: Option<&[bool]>,
        policy: &mut [f64],
    ) -> Result<(), Error> {
        if self == Self::Visits {
            return visits::visit_weights(q, visits, legal, policy);
        }
        let n = if let Some(mask) = legal {
            let mut n = 0;
            let mut valid = true;
            for ((out, &value), &enabled) in policy.iter_mut().zip(q).zip(mask) {
                n += usize::from(enabled);
                valid &= !enabled | value.is_finite();
                *out = if enabled { value } else { f64::NEG_INFINITY };
            }
            if !valid {
                return Err(Error::NonFinite);
            }
            n
        } else {
            check_critic(q, None)?;
            policy.copy_from_slice(q);
            q.len()
        };
        self.normalize(policy, n)
    }
}

#[cfg(test)]
mod tests;

#[test]
fn imported_policies_only_read_supported_payoffs_and_validate_before_mutation() {
    let mut pi = [0.5, 0.5 + 1e-8, 0.];
    let original = pi;
    let mut values = [17., 22.];
    let q = [[f64::MAX, 1.], [f64::MAX, -1.], [f64::NAN, f64::INFINITY]];
    assert_eq!(
        normalize_vector_policy(&mut pi, &q, &mut values, 1e-10),
        Err(Error::NoDecision)
    );
    let mut invalid = q;
    invalid[1][1] = f64::NAN;
    assert_eq!(
        normalize_vector_policy(&mut pi, &invalid, &mut values, 1e-6),
        Err(Error::NonFinite)
    );
    assert_eq!(
        normalize_vector_policy(&mut pi, &q, &mut values[..1], 1e-6),
        Err(Error::Dimensions)
    );
    assert_eq!(pi, original);
    assert_eq!(values, [17., 22.]);
    normalize_vector_policy(&mut pi, &q, &mut values, 1e-6).unwrap();
    assert_eq!(values, [f64::MAX, pi[0] - pi[1]]);
    assert_eq!(pi[2], 0.);
    assert!(super::decision_mass(pi.into_iter()).is_ok());
}

#[test]
fn masked_expectations_match_written_targets_at_lane_boundaries() {
    for width in [0_u32, 1, 7, 8, 9, 16, 31, 65, 512] {
        let visits = (0..width).map(|i| i % 7).collect::<Vec<_>>();
        let scores = (0..width)
            .map(|i| {
                if i % 5 == 1 {
                    f64::NAN
                } else {
                    f64::from((i * 17) % 9)
                }
            })
            .collect::<Vec<_>>();
        let critic = (0..width).map(|i| f64::from(i) - 4.).collect::<Vec<_>>();
        let mask = scores.iter().map(|q| q.is_finite()).collect::<Vec<_>>();
        let mut row = vec![0.; scores.len()];
        for rule in [
            Rule::Argmax,
            Rule::GREEDY,
            Rule::Elite(1),
            Rule::Elite(4),
            Rule::EpsilonGreedy(0.2),
            Rule::Boltzmann(0.75),
            Rule::Visits,
        ] {
            for legal in [Some(mask.as_slice()), None] {
                let weights = Some(visits.as_slice());
                let a = rule.write_targets(&scores, weights, legal, &mut row);
                assert_eq!(rule.expected_masked(&scores, None, weights, legal), a);
                let b = rule.write_targets_with(&scores, &critic, weights, legal, &mut row);
                assert_eq!(
                    rule.expected_masked(&scores, Some(&critic), weights, legal),
                    b
                );
            }
        }
    }
    let q = [0., f64::INFINITY, f64::MAX, f64::MAX];
    let legal = Some([true, false, true, true].as_slice());
    assert_eq!(
        Rule::GREEDY.expected_masked(&q, None, None, legal),
        Ok(f64::MAX)
    );
    assert_eq!(
        Rule::Argmax.expected_masked(&q, Some(&[1., f64::NAN, 2., 3.]), None, legal),
        Ok(2.)
    );
    assert_eq!(
        Rule::Argmax.expected_masked(&q, Some(&[f64::NAN, 0., 2., 3.]), None, legal),
        Err(Error::NonFinite)
    );
    assert_eq!(
        Rule::Argmax.expected_masked(&q, None, None, Some(&[false; 4])),
        Err(Error::NoDecision)
    );
    assert_eq!(
        Rule::Argmax.expected_masked(&q, None, Some(&[0; 3]), legal),
        Err(Error::Dimensions)
    );
}

#[test]
fn tied_zeroes_keep_the_sign_of_the_first_supported_action() {
    let scores = [9., -0., -2., -1., 0., -2., -3., -2., 0.];
    let mut mask = [true; 9];
    mask[0] = false;
    for rule in [Rule::Argmax, Rule::GREEDY, Rule::Elite(1)] {
        let q = [-2., -0., -2., -1., 0., -2., -3., -2., 0.];
        let a = rule.expected(&q);
        let b = rule.expected_masked(&scores, None, None, Some(&mask));
        let mut row = [0.; 9];
        let c = rule.write_targets(&scores, None, Some(&mask), &mut row);
        for result in [a, b, c] {
            assert_eq!(
                result.map(f64::to_bits),
                Ok((-0.0f64).to_bits()),
                "{rule:?}"
            );
        }
    }
}

#[test]
fn invalid_live_scores_precede_missing_mass_in_either_column() {
    let ok = [1., 2.];
    let bad = [f64::NAN, 2.];
    let legal = [true, false];
    for (scores, critic) in [(&ok, &bad), (&bad, &ok)] {
        for rule in [Rule::Visits, Rule::Elite(2)] {
            assert_eq!(
                rule.write_targets_with(scores, critic, Some(&[0, 1]), Some(&legal), &mut [0.; 2]),
                Err(Error::NonFinite)
            );
            assert_eq!(
                rule.expected_masked(scores, Some(critic), Some(&[0, 1]), Some(&legal)),
                Err(Error::NonFinite)
            );
        }
    }
}
