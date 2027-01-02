//! Keep a fixed policy while replacing its baseline and the Q for every recorded move.

use super::{DecisionBatch, Error, VectorTargets};
use crate::{Columns, Forest, TargetColumns, workers::Workers};
use arbolearn::root;
use std::sync::Arc;

impl Columns {
    fn check_improved(&self) -> Result<(), Error> {
        if self.action.len().checked_mul(self.actions) != Some(self.improved.len()) {
            return Err(Error::Dimensions);
        }
        if let Some(row) = self
            .action
            .iter()
            .position(|&a| a < 0 || a as usize >= self.actions)
        {
            return Err(Error::Root { row });
        }
        Ok(())
    }

    /// Borrow the search's original improved probabilities and policy values. These may include legal moves with no visits. No readout rule is applied.
    ///
    /// # Errors
    ///
    /// Requires a decision at each root and valid target columns.
    pub fn improved_decisions(&self) -> Result<DecisionBatch<&[f64]>, Error> {
        self.check_improved()?;
        DecisionBatch::checked(VectorTargets {
            actions: self.actions,
            players: self.players,
            policy: &self.improved,
            value: &self.policy_value,
        })
    }

    /// Normalize a copy of the improved policy and evaluate all players
    /// from the action scores using [`root::normalize_vector_policy`].
    /// Use `1e-6` for a report widened from single precision. The stored
    /// policy values and the original action scores remain unchanged.
    ///
    /// # Errors
    ///
    /// Requires a decision at each root, rectangular columns, probabilities
    /// with total mass within `tolerance` of one, and finite supported scores.
    pub fn normalized_improved_decisions(&self, tolerance: f64) -> Result<DecisionBatch, Error> {
        self.check_improved()?;
        if self.action.is_empty()
            || self.actions == 0
            || self.players == 0
            || self.improved.len().checked_mul(self.players) != Some(self.qvalues.len())
            || self.action.len().checked_mul(self.players) != Some(self.policy_value.len())
        {
            return Err(Error::Dimensions);
        }
        let mut policy = self.improved.clone();
        let mut value = vec![0.; self.policy_value.len()];
        let mut slots = Vec::with_capacity(self.actions);
        for (row, ((probabilities, estimates), payoffs)) in policy
            .chunks_exact_mut(self.actions)
            .zip(self.qvalues.chunks_exact(self.actions * self.players))
            .zip(value.chunks_exact_mut(self.players))
            .enumerate()
        {
            slots.clear();
            slots.extend(estimates.chunks_exact(self.players));
            root::normalize_vector_policy(probabilities, &slots, payoffs, tolerance)
                .map_err(|e| crate::targets::row_error(row, e))?;
        }
        DecisionBatch::checked(VectorTargets {
            actions: self.actions,
            players: self.players,
            policy,
            value,
        })
    }

    /// As [`Self::improved_decisions`], transferring both matrices into a standalone snapshot.
    pub fn into_improved_decisions(self) -> Result<DecisionBatch, Error> {
        self.check_improved()?;
        DecisionBatch::try_from(VectorTargets {
            actions: self.actions,
            players: self.players,
            policy: self.improved,
            value: self.policy_value,
        })
    }
}

impl Forest {
    /// Save the original improved probabilities and policy values from [`Self::columns`]. Later revaluations do not affect this snapshot. For single precision this checks the policy mass to `1e-6`, normalizes in double precision and recomputes the player values from the original action estimates. [`Self::columns`] keeps the raw report.
    ///
    /// # Errors
    ///
    /// Rejects a root without a decision or invalid policy or value columns.
    pub fn improved_decisions(&self) -> Result<DecisionBatch, Error> {
        if self.single {
            return self.columns().normalized_improved_decisions(1e-6);
        }
        let labels = self.columns().improved_decisions()?.into_labels();
        Ok(DecisionBatch {
            labels: VectorTargets {
                actions: labels.actions,
                players: labels.players,
                policy: labels.policy.to_vec(),
                value: labels.value.to_vec(),
            },
            evidence: None,
            costs: Vec::new(),
        })
    }
}

impl<C: AsRef<[f64]>> DecisionBatch<C> {
    /// Reuse this policy with one external Q per slot. This evaluates
    /// the external critic's ordinary expected return. It discards any
    /// charges tied to the original players and their baselines.
    /// The returned scalar snapshot uses the supplied critic's coordinate, even when the original search has several players. The mask belongs to the critic. It must cover all positive probabilities and every action needed for a later trace. It may include additional legal moves with zero probability.
    ///
    /// ```
    /// use arbolearn_device::VectorTargets;
    /// let policy = VectorTargets { actions:3, players:2,
    ///     policy:vec![0.25, 0., 0.75], value:vec![7., -7.] };
    /// let paired = policy.decisions()?.with_critic(vec![8., 4., -4.], None, 1)?;
    /// assert_eq!(paired.labels().value, [-1.]);
    /// assert_eq!(paired.labels().policy, policy.policy);
    /// # Ok::<(), arbolearn_device::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects mismatched shapes, masked actions with positive probability, non-finite eligible estimates, or zero workers.
    pub fn with_critic(
        &self,
        scores: Vec<f64>,
        eligible: Option<Vec<bool>>,
        workers: usize,
    ) -> Result<DecisionBatch, Error> {
        self.with_shared_critic(Arc::new(scores), eligible.map(Arc::new), workers)
    }

    /// As [`Self::with_critic`], sharing the critic and optional mask across several policies.
    pub fn with_shared_critic(
        &self,
        scores: Arc<Vec<f64>>,
        eligible: Option<Arc<Vec<bool>>>,
        workers: usize,
    ) -> Result<DecisionBatch, Error> {
        let value = self.critic_values(&scores, eligible.as_deref().map(Vec::as_slice), workers)?;
        Ok(DecisionBatch::snapshot(
            TargetColumns {
                actions: self.labels.actions,
                policy: self.labels.policy.as_ref().to_vec(),
                value,
            },
            scores,
            eligible,
        ))
    }

    /// Evaluate the fixed policy once, borrowing the new scalar Q values.
    /// Return one expected payoff per row without cloning the policy or
    /// retaining the critic. As with [`Self::with_critic`], the result
    /// uses the new critic's coordinates and discards original charges.
    ///
    /// # Errors
    ///
    /// Requires matching shapes, positive workers, finite legal scores and
    /// a critic mask covering every slot with positive policy probability.
    pub fn critic_values(
        &self,
        scores: &[f64],
        mask: Option<&[bool]>,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        let (rows, actions, _) = self.shape();
        if workers == 0 {
            return Err(Error::Config);
        }
        let policy = self.labels.policy.as_ref();
        if crate::targets::dimensions(actions, scores, None, mask)? != rows {
            return Err(Error::Dimensions);
        }
        let mut value = vec![0.; rows];
        let run = |first: usize, dst: &mut [f64]| -> Result<(), Error> {
            // A fixed slot count lets the compiler unroll the coverage
            // and validation checks without changing the accumulation order.
            if actions == 8 {
                return fixed::<8>(first, policy, scores, mask, dst);
            }
            if actions == 16 {
                return fixed::<16>(first, policy, scores, mask, dst);
            }
            for (i, v) in dst.iter_mut().enumerate() {
                let row = first + i;
                let slots = row * actions..(row + 1) * actions;
                let pi = policy.get(slots.clone()).ok_or(Error::Dimensions)?;
                let q = scores.get(slots.clone()).ok_or(Error::Dimensions)?;
                let eligible = mask
                    .map(|v| v.get(slots).ok_or(Error::Dimensions))
                    .transpose()?;
                *v = root::evaluate_masked_policy(pi, q, eligible)
                    .map_err(|err| crate::targets::row_error(row, err))?;
            }
            Ok(())
        };
        let threads = Workers::new(workers.min(rows).min((scores.len() / 16_384).max(1)));
        if threads.limit == 1 {
            run(0, &mut value)?;
        } else {
            let width = rows.div_ceil(threads.limit);
            let mut jobs = value
                .chunks_mut(width)
                .enumerate()
                .map(|(i, dst)| (i * width, dst, Ok(())))
                .collect::<Vec<_>>();
            threads.each(jobs.iter_mut(), |(first, dst, result)| {
                *result = run(*first, dst)
            });
            for (_, _, result) in jobs {
                result?;
            }
        }
        Ok(value)
    }
}

fn fixed<const N: usize>(
    first: usize,
    policy: &[f64],
    scores: &[f64],
    mask: Option<&[bool]>,
    values: &mut [f64],
) -> Result<(), Error> {
    let range = first..first + values.len();
    let pi = policy
        .as_chunks::<N>()
        .0
        .get(range.clone())
        .ok_or(Error::Dimensions)?;
    let q = scores
        .as_chunks::<N>()
        .0
        .get(range)
        .ok_or(Error::Dimensions)?;
    let mut masks = mask.map(|v| v.as_chunks::<N>().0.iter().skip(first));
    for (i, ((p, x), dst)) in pi.iter().zip(q).zip(values).enumerate() {
        let flags = masks.as_mut().and_then(Iterator::next);
        *dst = match short_value(p, x, flags.unwrap_or(&[true; N])) {
            Some(v) => v,
            None => root::evaluate_masked_policy(p, x, flags.map(<[_; N]>::as_slice))
                .map_err(|err| crate::targets::row_error(first + i, err))?,
        };
    }
    Ok(())
}

// A snapshot owns a previously validated policy. Check the new support
// and every eligible score, including actions of probability zero. A
// single positive slot determines the value without any products.
#[inline(always)]
fn short_value<const N: usize>(p: &[f64; N], q: &[f64; N], mask: &[bool; N]) -> Option<f64> {
    let mut valid = true;
    let mut live = 0u32;
    let mut mass = 0.;
    for (i, ((&w, &x), &on)) in p.iter().zip(q).zip(mask).enumerate() {
        mass += w;
        valid &= (!on | x.is_finite()) & (on | (w == 0.));
        live |= u32::from(w > 0.) << i;
    }
    if !valid {
        return None;
    }
    let first = *q.get(live.trailing_zeros() as usize)?;
    if live.is_power_of_two() {
        return Some(first);
    }
    let mut sum = 0.;
    let mut magnitude = 0.;
    let mut constant = true;
    for (&w, &x) in p.iter().zip(q) {
        let term = if mass == 1. { w } else { w / mass } * x;
        sum += term;
        magnitude += term.abs();
        constant &= (w == 0.) | (x == first);
    }
    if constant {
        return Some(first);
    }
    // Let the shared root operation recover masked nonfinite padding,
    // ill-conditioned sums and tiny or overflowing products.
    (sum.abs() > magnitude * ((N as f64 + 8.) * f64::EPSILON)
        && sum.abs() >= f64::MIN_POSITIVE * 4294967296.
        && !crate::kernel::rank::extreme(magnitude)
        && sum.is_finite())
    .then_some(sum)
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn narrow_critic_changes_preserve_order_ties_and_exceptional_rows() {
        let u = f64::from_bits(1);
        for width in [8, 16] {
            let rows = 4161;
            let mut policy = vec![0.; rows * width];
            let mut scores = vec![0.; rows * width];
            let mut mask = vec![true; rows * width];
            let mut expected = Vec::new();
            for (i, ((p, q), flags)) in policy
                .chunks_exact_mut(width)
                .zip(scores.chunks_exact_mut(width))
                .zip(mask.chunks_exact_mut(width))
                .enumerate()
            {
                match i % 6 {
                    0 => {
                        p[0] = 1.0_f64.next_down();
                        q[0] = -0.;
                    }
                    1 => {
                        p[..4].fill(0.25);
                        q[..4].copy_from_slice(&[1e18, 3., -1e18, -2.]);
                    }
                    2 => {
                        p[..2].fill(0.5);
                        q[..2].copy_from_slice(&[u, 2. * u]);
                    }
                    3 => {
                        p[..3].fill(1. / 3.);
                        q[..3].fill(f64::MAX);
                    }
                    4 => {
                        p[..3].fill((1. + 1e-12) / 3.);
                        q[..3].copy_from_slice(&[0.1, -7., 1.7]);
                    }
                    5 if i % 12 == 5 => {
                        p[..2].copy_from_slice(&[0.75, 0.25]);
                        q[..2].copy_from_slice(&[f64::MAX, -f64::MAX]);
                    }
                    _ => {
                        p[..2].fill(0.5);
                        q[..2].copy_from_slice(&[-0., 0.]);
                    }
                }
                flags[5] = false;
                if i % 7 == 4 {
                    q[5] = f64::NAN;
                }
                p.rotate_right(i % width);
                q.rotate_right(i % width);
                flags.rotate_right(i % width);
                expected.push(
                    root::evaluate_masked_policy(p, q, Some(flags))
                        .unwrap()
                        .to_bits(),
                );
            }
            let labels = VectorTargets {
                actions: width,
                players: 1,
                policy,
                value: vec![0.; rows],
            };
            let frozen = labels.decisions().unwrap();
            for n in [1, 4] {
                let values = frozen.critic_values(&scores, Some(&mask), n).unwrap();
                assert!(
                    values
                        .into_iter()
                        .map(f64::to_bits)
                        .eq(expected.iter().copied())
                );
            }
            // A zero-weight legal slot is still a possible recorded action.
            let row = rows - rows % 6 - 6;
            let base = row * width;
            let winner = base + row % width;
            scores[base + (row + 1) % width] = f64::INFINITY;
            assert_eq!(
                frozen.critic_values(&scores, Some(&mask), 4),
                Err(Error::Numerical { row })
            );
            mask[winner] = false;
            assert_eq!(
                frozen.critic_values(&scores, Some(&mask), 4),
                Err(Error::Root { row })
            );
        }
    }
}
