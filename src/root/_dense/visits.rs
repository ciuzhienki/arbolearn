//! Normalize a row of completed simulation counts.

use super::super::_visits::normalize_counts;
use super::{Error, check_critic};

// Integer addition can run in parallel with the eligibility and finiteness
// checks. The shared normalizer recomputes a potentially wrapped sum.
pub(super) fn visit_weights(
    q: &[f64],
    counts: Option<&[u32]>,
    legal: Option<&[bool]>,
    policy: &mut [f64],
) -> Result<(), Error> {
    let mut total = 0u64;
    let mut valid = true;
    match (counts, legal) {
        (Some(ns), Some(mask)) => {
            for (((out, &x), &n), &on) in policy.iter_mut().zip(q).zip(ns).zip(mask) {
                valid &= !on | x.is_finite();
                let count = if on { n } else { 0 };
                *out = f64::from(count);
                total = total.wrapping_add(u64::from(count));
            }
        }
        (Some(ns), None) => {
            for ((out, &x), &n) in policy.iter_mut().zip(q).zip(ns) {
                valid &= x.is_finite();
                *out = f64::from(n);
                total = total.wrapping_add(u64::from(n));
            }
        }
        (None, Some(mask)) => {
            for ((out, &x), &on) in policy.iter_mut().zip(q).zip(mask) {
                valid &= !on | x.is_finite();
                *out = f64::from(on);
                total += u64::from(on);
            }
        }
        (None, None) => {
            check_critic(q, None)?;
            policy.fill(1.);
            total = q.len() as u64;
        }
    }
    if !valid {
        return Err(Error::NonFinite);
    }
    if total == 0 && (q.is_empty() || legal.is_some_and(|m| !m.contains(&true))) {
        return Err(Error::NoDecision);
    }
    normalize_counts(policy, Some(total))
}
