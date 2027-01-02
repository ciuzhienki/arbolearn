//! Constrain a proposed redistribution of action probability using
//! independently supplied bounds on baseline action values.

use super::{Error, TrainingTargets, decision_mass};

mod _check;
use _check::Check;
#[cfg(test)]
mod _tests;

type Bounds = (f64, f64);

/// Keep as much of a proposed policy change as possible given bounds on the return of each action **followed by the baseline**. For each legal slot supply an inclusive `(lower, upper)` pair in the acting player's units. All bounds must hold together. Other players and the continuation policy must be fixed. A tree's visit counts alone give no such bounds.
///
/// In exact arithmetic, maximize the probability moved from the baseline toward the candidate, with each coordinate between the two and worst-case expected gain at least zero. The check compares normalized distributions. A full acceptance or rejection preserves the original weights. Rounding can make the result more conservative. Sample the returned policy with [`super::Selection::Sample`] to realize its expectation.
///
/// Combine repeated actions and fill missing slots with zero on both sides first when using physical action bounds. See [`TrainingTargets::write_policy`]. Time is linear for a candidate that passes the check and `O(n log n)` otherwise.
///
/// ```
/// use arbolearn::root::guard_policy;
/// let baseline = [1., 0., 0.];
/// let candidate = [0., 0.25, 0.75];
/// let bounds = [(1., 1.), (2., 3.), (0., 4.)];
/// let policy = guard_policy(&baseline, &candidate, &bounds)?;
/// // Gain on the second action pays for up to 0.25 on the third.
/// assert!((policy[0] - 0.5).abs() < 1e-12);
/// assert_eq!(policy[1], 0.25);
/// assert!((policy[2] - 0.25).abs() < 1e-12);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
///
/// # Errors
///
/// Checks both rows with [`decision_mass`]. Requires equal lengths and finite, ordered bounds on every slot with mass under either policy.
pub fn guard_policy(
    baseline: &[f64],
    candidate: &[f64],
    bounds: &[(f64, f64)],
) -> Result<Vec<f64>, Error> {
    if baseline.len() != candidate.len() || baseline.len() != bounds.len() {
        return Err(Error::Dimensions);
    }
    let p_mass = decision_mass(baseline.iter().copied())?;
    let q_mass = decision_mass(candidate.iter().copied())?;
    for ((&p, &q), &(l, h)) in baseline.iter().zip(candidate).zip(bounds) {
        if p == 0. && q == 0. {
            continue;
        }
        if !l.is_finite() || !h.is_finite() {
            return Err(Error::NonFinite);
        }
        if l > h {
            return Err(Error::InvalidRule);
        }
    }

    let check = Check::new(baseline, candidate, bounds);
    if baseline == candidate || check.accepts(candidate) {
        return Ok(candidate.to_vec());
    }

    let mut policy = Vec::with_capacity(baseline.len());
    let mut donors = Vec::new();
    let mut receivers = Vec::new();
    for ((&p, &q), &(l, h)) in baseline.iter().zip(candidate).zip(bounds) {
        let p = p / p_mass;
        let q = q / q_mass;
        let slot = policy.len();
        if p > q {
            donors.push(Limit {
                slot,
                end: q,
                value: h,
            });
        } else if q > p {
            receivers.push(Limit {
                slot,
                end: q,
                value: l,
            });
        }
        policy.push(p);
    }

    // For any amount moved, the best lower bound takes from the
    // lowest upper values and gives to the highest lower values.
    // Bounds on the active slots are finite. Both signs of zero give the same guarantee.
    let compare = |x: f64, y: f64| x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal);
    donors.sort_unstable_by(|a, b| compare(a.value, b.value).then(a.slot.cmp(&b.slot)));
    receivers.sort_unstable_by(|a, b| compare(b.value, a.value).then(a.slot.cmp(&b.slot)));
    let peak = transfer(&mut policy, &check, &donors, &receivers);
    Ok(verify(policy, peak, &check, baseline))
}

struct Limit {
    slot: usize,
    end: f64,
    value: f64,
}

// Marginal gains are nonincreasing. Save the policy at the highest
// guarantee so a rounded transfer at the boundary can be shortened.
// Every slot was captured immediately before pushing its probability.
#[allow(clippy::indexing_slicing)]
fn transfer(
    policy: &mut [f64],
    check: &Check<'_>,
    donors: &[Limit],
    receivers: &[Limit],
) -> Option<Vec<f64>> {
    let mut credit = 0.;
    let mut peak = None;
    let (mut i, mut j) = (0, 0);
    while let (Some(d), Some(r)) = (donors.get(i), receivers.get(j)) {
        let available = policy[d.slot] - d.end;
        let space = r.end - policy[r.slot];
        let mut mass = available.min(space);
        let gain = check.gain(r.value, d.value);
        if gain < 0. {
            if credit <= 0. {
                break;
            }
            peak.get_or_insert_with(|| policy.to_vec());
            mass = mass.min(credit / -gain);
        }
        credit = mass.mul_add(gain, credit);
        if mass == available {
            policy[d.slot] = d.end;
            i += 1;
        } else {
            policy[d.slot] -= mass;
        }
        if mass == space {
            policy[r.slot] = r.end;
            j += 1;
        } else {
            policy[r.slot] += mass;
        }
        if mass < available.min(space) {
            break;
        }
    }
    peak
}

fn verify(
    mut policy: Vec<f64>,
    peak: Option<Vec<f64>>,
    check: &Check<'_>,
    baseline: &[f64],
) -> Vec<f64> {
    let acceptable = |row: &[f64]| decision_mass(row.iter().copied()).is_ok() && check.accepts(row);
    if acceptable(&policy) {
        return policy;
    }
    if let Some(peak) = peak {
        // Back off only on transfers with negative marginal gain.
        let end = policy.clone();
        for fraction in [1e-14, 1e-12, 1e-9, 1e-6, 1e-3] {
            for ((x, &a), &b) in policy.iter_mut().zip(&end).zip(&peak) {
                *x = (b - a).mul_add(fraction, a);
            }
            if acceptable(&policy) {
                return policy;
            }
        }
        if acceptable(&peak) {
            return peak;
        }
    }
    baseline.to_vec()
}

impl<A, U> TrainingTargets<A, U> {
    /// Apply [`guard_policy`] in the existing slot order and clear the stale value. Supply a probability for each slot, including repeated actions. If the baseline uses actions omitted here, project both policies onto their union with [`Self::write_policy`] and call [`guard_policy`] directly.
    ///
    /// # Errors
    ///
    /// The same checks as [`guard_policy`].
    pub fn guarded(mut self, baseline: &[f64], bounds: &[(f64, f64)]) -> Result<Self, Error> {
        let candidate: Vec<_> = self.policy.iter().map(|(_, p)| *p).collect();
        let policy = guard_policy(baseline, &candidate, bounds)?;
        for ((_, p), q) in self.policy.iter_mut().zip(policy) {
            *p = q;
        }
        self.value = None;
        Ok(self)
    }
}
