//! The low part of a continuation belongs to the path, even when the current label has already been rounded.

use super::{Advantage, Continuation, Error, Lambda, Trace, finite};
use crate::utility::{Backup, Utility};

// Compute r + d * next - base with one final rounding. One FMA suffices
// whenever the subtraction is exact, including zero reward or baseline.
#[inline]
fn centered(r: f64, d: f64, next: f64, base: f64) -> f64 {
    let shifted = Continuation::sum(r, -base);
    if shifted.low == 0. {
        return d.mul_add(next, shifted.high);
    }

    let product = d * next;
    let error = d.mul_add(next, -product);
    let top = Continuation::sum(shifted.high, product);
    let result = Continuation::sum(top.high, top.low + shifted.low + error);
    // The two additions of three low parts lose at most 4 eps times
    // their largest magnitude. Allow one subnormal unit for underflow.
    // Only an ambiguous rounding or overflow needs the exact dot product.
    let scale = top.low.abs().max(shifted.low.abs()).max(error.abs());
    let bound = (4. * f64::EPSILON * scale).max(f64::from_bits(1));
    let magnitude = result.high.abs();
    let half_gap = 0.5 * (magnitude - magnitude.next_down());
    if result.low.abs() + bound < half_gap {
        return result.high;
    }
    crate::root::exact_dot([(1., r), (d, next), (-1., base)].into_iter())
}

// Each independent target needs one rounding, including at the overflow
// boundary. Multi-step paths also carry the residual to the predecessor.
#[inline]
pub(super) fn one_step<R: Utility>(edge: Backup<R>, value: R) -> Result<R, Error> {
    finite(edge.apply(finite(value)?))
}

impl<R: Utility> Continuation<R> {
    #[inline]
    pub(super) fn bootstrap(edge: Backup<R>, value: R) -> Result<Self, Error> {
        let total = Self::new(finite(value)?).prepend(edge);
        finite(total.value())?;
        Ok(total)
    }

    pub(super) fn bootstrap_label(
        edge: Backup<R>,
        value: R,
        baseline: R,
    ) -> Result<(Self, Advantage<R>), Error> {
        let total = Self::bootstrap(edge, value)?;
        let target = total.high;
        let advantage = finite(R::from_coordinates(|p| {
            centered(
                edge.reward.of(p),
                edge.discount,
                value.of(p),
                baseline.of(p),
            )
        }))?;
        Ok((total, Advantage { target, advantage }))
    }

    // Retry only when the caller needs one root and an intermediate
    // suffix overflowed. All individual inputs have already been checked.
    // Keep a power-of-two scale on each coordinate of the continuation.
    #[cold]
    pub(super) fn recover_root(
        leaf: R,
        edges: impl DoubleEndedIterator<Item = Backup<R>> + Clone,
    ) -> Result<R, Error> {
        let reward = R::from_coordinates(|p| {
            let mut value = Continuation::new(leaf.of(p));
            let mut units = 1.;
            let mut widened = false;
            for edge in edges.clone().rev() {
                // Combine powers of two with the discount before scaling.
                // Two products can erase a subnormal low word in between.
                let restored = value.scale(edge.discount * units);
                let child = if restored.value().is_finite() {
                    units = 1.;
                    restored
                } else {
                    value.scale(edge.discount)
                };
                let reward = edge.reward.of(p);
                value = Continuation::new(reward / units).plus(child);
                if !value.value().is_finite() {
                    // Both terms fit, so halving once suffices.
                    units *= 2.;
                    widened = true;
                    value = Continuation::new(reward / units).plus(child.scale(0.5));
                }
            }
            if !widened {
                return value.value();
            }

            // Two words can still lose a third term deciding an overflow
            // tie. The exact dot product applies only when no prefix
            // discount has rounded. Otherwise keep the reverse backup.
            let mut exact = true;
            let mut weight = 1_f64;
            let last = Backup {
                reward: leaf,
                discount: 1.,
            };
            let terms = edges.clone().chain([last]).map(|edge| {
                let w = weight;
                weight *= edge.discount;
                if w != 0. && edge.discount != 0. {
                    // A product has at most 106 bits. Widen it by that
                    // many places so even a subnormal residual is visible.
                    let s = 2f64.powi(106);
                    exact &= weight != 0. && (w * s).mul_add(edge.discount, -weight * s) == 0.;
                }
                (w, edge.reward.of(p))
            });
            let sum = crate::root::exact_dot(terms);
            if exact { sum } else { value.value() * units }
        });
        finite(reward)
    }

    // Interpolate from the nearer endpoint. Subtract a shared large baseline before scaling the small remainder.
    #[inline]
    pub(super) fn mix(self, base: R, weight: Lambda) -> Self {
        let w = weight.weight();
        if w == 1. {
            return self;
        }
        if w == 0. {
            return Self::new(base);
        }
        let difference = self.plus(Self::new(base.scaled(-1.)));
        let result = if w <= 0.5 {
            Self::new(base).plus(difference.scale(w))
        } else {
            self.plus(difference.scale(w - 1.))
        };
        if finite(result.high).is_ok() {
            return result;
        }
        result.repair_with(self.weighted(base, weight))
    }

    fn weighted(self, base: R, weight: Lambda) -> Self {
        let result = self.weighted_parts(base, weight.weight());
        if finite(result.high).is_err() {
            return result.repair_with(Self::new(weight.mix(base, self.high)));
        }
        result
    }

    pub(super) fn sampled(self, step: Backup<R>, value: R, ratio: f64, effective: f64) -> Self {
        if effective == 0. {
            return Self::new(step.reward).mix(value, Lambda(ratio));
        }
        // At the subnormal boundary, forming the sampled return first can change the effective discount by a large fraction. Match the stored search edge exactly.
        if effective.is_subnormal() {
            let reward = Self::new(step.reward).mix(value, Lambda(ratio));
            return reward.plus(self.scale(effective));
        }
        let result = self.prepend(step).mix(value, Lambda(ratio));
        if ratio == 1. || finite(result.high).is_ok() {
            return result;
        }
        // Even the sampled return may overflow before clipping. Weight the two parts separately only for those coordinates.
        let reward = Self::new(step.reward).weighted(value, Lambda(ratio));
        result.repair_with(reward.plus(self.scale(step.discount).scale(ratio)))
    }

    // The ordinary branch edge has already combined r + d * (v - c * q). Delay rounding both subtractions until after the continuation is known.
    pub(super) fn branch(
        self,
        step: Backup<R>,
        trace: Trace<R>,
        lambda: Lambda,
    ) -> Result<Self, Error> {
        let (v, q, c) = trace.terms(lambda)?;
        if c == 0. {
            return Self::bootstrap(step, v);
        }
        if v == q {
            return Ok(self.mix(v, Lambda(c)).prepend(step));
        }
        let reward = Self::intercept(step, v, q, c);
        let mut result = reward.plus(self.scale(c).scale(step.discount));
        if finite(reward.high).is_err() {
            result = result.repair_with(self.recover_branch(step, v, q, c));
        }
        // A second player's different Q must not select a different
        // arithmetic path for a player whose estimates coincide.
        let shared = |p| v.of(p) == q.of(p);
        if R::PLAYERS > 1 && (0..R::PLAYERS).any(shared) {
            result = result.replace_where(self.mix(v, Lambda(c)).prepend(step), shared);
        }
        Ok(result)
    }

    #[cold]
    fn recover_branch(self, step: Backup<R>, v: R, q: R, c: f64) -> Self {
        // A materialized edge can overflow even when its complete backup is
        // finite. Include the tail before restoring the scale. There are at
        // most four terms, each bounded by MAX before quartering.
        let shifted = Backup {
            reward: step.reward.scaled(0.25),
            discount: step.discount,
        };
        let delta = self.scale(0.25).plus(Self::new(q.scaled(-0.25)));
        let child = Self::new(v.scaled(0.25)).plus(delta.scale(c));
        child.prepend(shifted).scale(4.)
    }

    pub(super) fn label(self, baseline: R) -> Result<(Self, Advantage<R>), Error> {
        let target = finite(self.high)?;
        let advantage = finite(self.plus(Self::new(baseline.scaled(-1.))).high)?;
        Ok((self, Advantage { target, advantage }))
    }
}
