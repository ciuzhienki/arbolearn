//! Coordinate-wise means shared by search and learning.

use super::_binary::average;
use crate::utility::Utility;
pub(crate) use crate::utility::finite;
use arbolearn_numerics::needs_exact;

/// Accumulate the mixed value in the same pass that reads the visited edges.
#[cfg(feature = "search")]
#[derive(Default)]
pub(crate) struct Mixture {
    visits: f64,
    mass: f64,
    scaled_mass: f64,
    mean: f64,
}

#[cfg(feature = "search")]
impl Mixture {
    pub(crate) fn add(&mut self, prior: f64, n: u64, q: f64) {
        if n > 0 {
            self.visits += n as f64;
            if prior > 0.0 {
                let total = self.mass + prior;
                if total.is_finite() {
                    self.mean = combine(self.mean, self.mass, q, prior);
                } else {
                    self.add_scaled(prior, q);
                }
                self.mass = total;
            }
        }
    }

    // Once the raw sum overflows it stays infinite. Change units once and keep all subsequent priors in those units. This power of two puts every finite prior below four.
    #[cold]
    fn add_scaled(&mut self, prior: f64, q: f64) {
        if prior.is_infinite() {
            // An unchecked infinite prior keeps the original arithmetic, including infinity divided by infinity after an infinite sum.
            self.mean = combine(self.mean, self.mass, q, prior);
            self.scaled_mass = prior;
            return;
        }
        if self.mass.is_finite() {
            self.scaled_mass = self.mass * f64::MIN_POSITIVE;
        }
        let weight = prior * f64::MIN_POSITIVE;
        self.mean = if weight < f64::MIN_POSITIVE
            && self.scaled_mass.is_finite()
            && self.mean.is_finite()
            && q.is_finite()
        {
            average::extend_scaled(self.scaled_mass, self.mean, prior, q)
        } else {
            combine(self.mean, self.scaled_mass, q, weight)
        };
        self.scaled_mass += weight;
    }

    pub(crate) fn value(&self, evaluation: f64) -> f64 {
        if self.mass <= 0.0 {
            return evaluation;
        }
        // The public allocator accepts unchecked scores. Preserve its propagation of nonfinite inputs, including matching infinities.
        if !self.mean.is_finite() || !evaluation.is_finite() {
            return blend(self.mean, evaluation, 1. / (1. + self.visits));
        }
        prediction_mean(evaluation, self.mean, self.visits)
    }
}

// Finite weights must have a representable sum. Use the smaller share directly.
// Computing it as one minus the larger one can erase a rare but valuable outcome.
#[cfg(feature = "search")]
pub(crate) fn combine<U: Utility>(a: U, left: f64, b: U, right: f64) -> U {
    let mass = left + right;
    let (main, rare, small) = if right > left {
        (b, a, left)
    } else {
        (a, b, right)
    };
    let fraction = small / mass;
    // Even a share rounded to zero can carry a normal payoff.
    if fraction < f64::MIN_POSITIVE && small > 0. && mass.is_finite() && finite(a) && finite(b) {
        return U::from_coordinates(|p| {
            average::conditional_mean([(left, a.of(p)), (right, b.of(p))].into_iter())
        });
    }
    U::from_coordinates(|p| blend(main.of(p), rare.of(p), fraction))
}

// Preserve identical values exactly. Opposite signs can overflow b - a.
#[cfg(feature = "search")]
fn blend(a: f64, b: f64, fraction: f64) -> f64 {
    if a.is_sign_negative() == b.is_sign_negative() {
        a + (b - a) * fraction
    } else {
        a * (1.0 - fraction) + b * fraction
    }
}

// Track the absolute sum alongside the ordered dot product. If the rounding error can reach the size of the answer, let all readers resolve the sign with the same exact reduction.
#[inline]
fn estimate(rows: impl Iterator<Item = (f64, f64)>, mass: f64) -> (f64, f64, bool) {
    let add = |(sum, magnitude), (p, x): (f64, f64)| {
        let term = p * x;
        (sum + term, magnitude + term.abs())
    };
    let mut tiny_share = false;
    let (sum, magnitude) = if mass == 1. {
        rows.fold((0., 0.), add)
    } else {
        rows.map(|(p, x)| {
            let share = p / mass;
            // The relative error bound fails for a subnormal share or one rounded to zero. A large payoff can still make it decisive.
            tiny_share |= share < f64::MIN_POSITIVE && p > 0.;
            (share, x)
        })
        .fold((0., 0.), add)
    };
    (sum, magnitude, tiny_share)
}

pub(crate) fn policy_mean<U: Utility>(rows: impl Iterator<Item = (f64, U)> + Clone) -> U {
    mean_with_counts(rows, None::<std::iter::Empty<u64>>)
}

// A visit allocation retains exact integer evidence. Use it for the exceptional path, since rounding each n / total before multiplying can manufacture a residual even for an exactly balanced decision.
pub(super) fn mean_with_counts<U: Utility>(
    rows: impl Iterator<Item = (f64, U)> + Clone,
    counts: Option<impl Iterator<Item = u64> + Clone>,
) -> U {
    let width = rows.size_hint().1;
    reduce(rows, counts, width, 1.)
}

// Sparse critics may omit zero-probability padding. Use the original slot count for the same cancellation threshold in both representations.
pub(super) fn normalized<U: Utility>(
    rows: impl Iterator<Item = (f64, U)> + Clone,
    mass: f64,
    slots: usize,
) -> U {
    let none = None::<std::iter::Empty<u64>>;
    reduce(rows, none, Some(slots), mass)
}

// When a payoff is expensive or fallible, evaluate it once in slot order. Keep small policies on the stack. The caller supplies validated probabilities, their total, and the original width including padding.
pub(crate) fn try_normalized<A, U: Utility, E>(
    rows: impl Iterator<Item = (f64, A)>,
    mass: f64,
    slots: usize,
    mut payoff: impl FnMut(A) -> Result<U, E>,
    invalid: impl Fn() -> E,
) -> Result<U, E> {
    let mut local = [(0., U::zero()); 8];
    let mut spill = Vec::new();
    let mut used = 0;
    for (p, action) in rows {
        if p > 0. {
            let q = payoff(action)?;
            if !finite(q) {
                return Err(invalid());
            }
            if let Some(slot) = local.get_mut(used) {
                *slot = (p, q);
                used += 1;
            } else {
                spill.push((p, q));
            }
        }
    }
    let terms = local.iter().take(used).chain(&spill).copied();
    Ok(normalized(terms, mass, slots))
}

// A chance node conditions on the outcomes for which a value exists.
// Their total mass need not yet be one.
#[cfg(feature = "search")]
pub(crate) fn conditional_mean<U: Utility>(
    rows: impl Iterator<Item = (f64, U)> + Clone,
) -> Option<U> {
    let (mass, slots) = rows
        .clone()
        .fold((0., 0), |(sum, n), (p, _)| (sum + p, n + 1));
    (mass > 0.).then(|| normalized(rows, mass, slots))
}

// The initial prediction counts once. Keep n in the accumulator's units because visits summed across edges can exceed u64::MAX.
#[inline]
#[cfg(feature = "search")]
fn prediction_mean(initial: f64, mean: f64, n: f64) -> f64 {
    if n == 0. || mean == initial {
        return initial;
    }
    let total = 1. + n;
    let sum = mean.mul_add(n, initial);
    if sum.is_finite() {
        // Round the signed numerator before dividing. The two roundings can still put a nearly constant mean one ulp past an endpoint.
        (sum / total).clamp(initial.min(mean), initial.max(mean))
    } else if initial.is_sign_negative() == mean.is_sign_negative() {
        mean + (initial - mean) / total
    } else {
        mean * (n / total) + initial / total
    }
}

#[cfg(feature = "search")]
pub(crate) fn with_prediction<U: Utility>(prediction: U, expected: U, visits: u64) -> U {
    let n = visits as f64;
    U::from_coordinates(|p| prediction_mean(prediction.of(p), expected.of(p), n))
}

// A compact read may keep only the live slots and their visit counts.
// Supply the width before compaction to preserve the dense error bound.
pub(super) fn reduce<U: Utility>(
    rows: impl Iterator<Item = (f64, U)> + Clone,
    counts: Option<impl Iterator<Item = u64> + Clone>,
    width: Option<usize>,
    mass: f64,
) -> U {
    U::from_coordinates(|player| {
        let terms = rows.clone().map(move |(w, x)| (w, x.of(player)));
        let initial = estimate(terms.clone(), mass);
        finish(terms, counts.clone(), width, mass, initial)
    })
}

// Each column uses the scalar reduction order. Reuse the caller's scale buffer for the absolute sums until the centers have been resolved.
pub(super) fn column_means<'a>(
    rows: impl Iterator<Item = (f64, &'a [f64])> + Clone,
    mass: f64,
    slots: usize,
    center: &mut [f64],
    magnitude: &mut [f64],
) {
    // A narrow row can use the scalar reduction directly. This avoids a second inner loop with two scratch buffers on every observation.
    if center.len() <= 2 {
        for (i, mean) in center.iter_mut().enumerate() {
            *mean = normalized(
                rows.clone()
                    .map(|(w, row)| (w, row.get(i).copied().unwrap_or(f64::NAN))),
                mass,
                slots,
            );
        }
        return;
    }
    let mut tiny = false;
    for (w, row) in rows.clone() {
        let share = if mass == 1. {
            w
        } else {
            let p = w / mass;
            tiny |= p < f64::MIN_POSITIVE && w > 0.;
            p
        };
        for ((sum, abs), &x) in center.iter_mut().zip(magnitude.iter_mut()).zip(row) {
            let term = share * x;
            *sum += term;
            *abs += term.abs();
        }
    }
    for (i, (sum, abs)) in center.iter_mut().zip(magnitude).enumerate() {
        let terms = rows
            .clone()
            .map(|(w, row)| (w, row.get(i).copied().unwrap_or(f64::NAN)));
        *sum = finish(
            terms,
            None::<std::iter::Empty<u64>>,
            Some(slots),
            mass,
            (*sum, *abs, tiny),
        );
        *abs = 0.;
    }
}

#[inline]
fn finish(
    terms: impl Iterator<Item = (f64, f64)> + Clone,
    counts: Option<impl Iterator<Item = u64>>,
    width: Option<usize>,
    mass: f64,
    (mut sum, mut magnitude, mut tiny_share): (f64, f64, bool),
) -> f64 {
    let mut live = terms.clone().filter(|(w, _)| *w > 0.);
    if !sum.is_finite() {
        // Ignore padding with a nonfinite payoff, retaining slot order.
        // A model backup can produce a non-finite value even for finite inputs. Never pass it to the exact binary reducer.
        if live.clone().any(|(_, x)| !x.is_finite()) {
            return f64::NAN;
        }
        (sum, magnitude, tiny_share) = estimate(live.clone(), mass);
    }
    let Some((_, first)) = live.next() else {
        return sum;
    };
    // Preserve exact ties and the sign of the first supported zero.
    if (first != sum || first == 0.) && live.all(|(_, x)| x == first) {
        return first;
    }
    if tiny_share
        || needs_exact(
            sum,
            magnitude,
            width.unwrap_or_else(|| terms.clone().count()),
        )
    {
        return resolve(terms, counts, mass);
    }
    sum
}

#[cold]
fn resolve(
    rows: impl Iterator<Item = (f64, f64)> + Clone,
    counts: Option<impl Iterator<Item = u64>>,
    mass: f64,
) -> f64 {
    if let Some(ns) = counts {
        return super::_samples::Samples::counted(
            rows.zip(ns)
                .filter(|((w, _), _)| *w > 0.)
                .map(|((_, x), n)| (n, x)),
        );
    }
    let supported = rows.filter(|(p, _)| *p > 0.);
    // The estimate uses rounded p / mass. Under cancellation, even an exact dot of those ratios can reverse a decision. Divide once, after accumulating the original weights.
    if mass == 1. {
        let exact = super::_binary::dot(supported.clone());
        if exact.is_finite() {
            return exact;
        }
    }
    // A mass rounded to one can also hide enough extra weight to overflow the dot product. Recover its exact denominator too.
    average::conditional_mean(supported)
}

/// Update an online branch mean after the `count`th observation. The second result is the increment used by the paired variance recurrence. Finished batches use [`super::Branch::from_returns`] for order-independent ties.
#[inline]
pub(crate) fn mean_step(old: f64, sample: f64, count: u64) -> (f64, f64) {
    let n = count as f64;
    let delta = sample - old;
    if delta.is_finite() {
        let step = delta / n;
        (old + step, step)
    } else {
        // Opposite finite extremes can overflow the subtraction. Combine the scaled terms directly to preserve cancellation near zero.
        (old * ((n - 1.) / n) + sample / n, sample / n - old / n)
    }
}

#[cfg(test)]
mod tests;
