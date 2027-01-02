//! A regularized root policy with a choice of relative entropy direction.
//! Search can use the same weighting with completed scores or revalued branches.

mod dense;
mod fit;
pub use fit::PriorExample;
mod limit;
mod logits;
pub use logits::LogPolicy;
#[cfg(test)]
mod profile;
mod reverse;
mod value;
pub use limit::{KlDirection, PriorUpdate};
#[cfg(feature = "search")]
pub(crate) use reverse::{project as project_reverse, reverse_offset};
pub use value::{PolicyCost, PriorValue};

use super::{Branch, Error, Player, TrainingTargets, Utility, finite, policy_mean, with_policy};

/// Subtract the common value before scaling. Large equal values can otherwise overflow to the same infinity, or erase a much smaller log prior.
pub(crate) fn scaled_difference(value: f64, origin: f64, scale: f64) -> f64 {
    let delta = value - origin;
    if delta.is_finite() {
        scale * delta
    } else {
        // Opposite finite extremes may have a representable scaled difference.
        scale * value - scale * origin
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PriorPeak {
    value: f64,
    tail: f64,
    lift: bool,
}

pub(crate) fn prior_peak(mut values: impl Iterator<Item = f64>, scale: f64) -> Option<PriorPeak> {
    let first = values.next()?;
    let (lo, hi) = values.fold((first, first), |(lo, hi), q| (lo.min(q), hi.max(q)));
    let (value, tail) = if scale < 0. { (lo, hi) } else { (hi, lo) };
    // A model prior can be as small as 2^-149. Until the smallest factor falls below 2^-873 even that product is normal.
    let lift = scaled_difference(tail, value, scale) < -873. * std::f64::consts::LN_2;
    Some(PriorPeak { value, tail, lift })
}

impl PriorPeak {
    #[inline]
    pub(crate) fn factor(self, q: f64, scale: f64) -> f64 {
        if q == self.value {
            return if self.lift { PRIOR_SCALE } else { 1. };
        }
        let x = scaled_difference(q, self.value, scale);
        if !self.lift {
            x.exp()
        } else if x >= -1022. * std::f64::consts::LN_2 {
            PRIOR_SCALE * x.exp()
        } else {
            // A large prior can rescue even an exponential that rounds to zero.
            let half = (0.5 * x).exp();
            (PRIOR_SCALE * half) * half
        }
    }

    // The forward update can replace each weight as soon as its only
    // use in the reduction is complete. Keep zero slots positive zero.
    #[inline]
    fn mass(self, prior: f64, score: f64, scale: f64) -> f64 {
        if prior > 0. {
            prior * self.factor(score, scale)
        } else {
            0.
        }
    }

    #[inline]
    pub(crate) fn normalize(self, out: &mut [f64], sum: f64) {
        if self.lift && sum >= 2. / f64::EPSILON && sum.is_finite() {
            // A quotient at or below half the smallest positive value rounds to zero, including the tie. With lifted model weights the sum is at least 2^363, above the 2^53 required to keep both power-of-two multiplications exact and normal.
            let halfway = (sum * f64::MIN_POSITIVE) * (0.5 * f64::EPSILON);
            for w in out {
                // Mask the numerator before division so a vectorized loop can also avoid underflow. Keep the sign of zero.
                let numerator = if *w <= halfway {
                    0_f64.copysign(*w)
                } else {
                    *w
                };
                *w = numerator / sum;
            }
            return;
        }
        for w in out {
            *w /= sum;
        }
    }
}

/// Writes `pi'(a) = prior(a) * exp(scale * q(a)) / Z` into `out`.
/// This is the dense Gumbel policy update. Supply matching vectors of
/// nonnegative priors and finite scores. A signed scale is allowed.
/// A zero prior gives zero mass. An empty support yields all zeros.
/// For validated candidates and multi-player values use [`prior_targets`].
pub fn improved_policy(priors: &[f64], q: &[f64], scale: f64, out: &mut Vec<f64>) {
    debug_assert_eq!(priors.len(), q.len());
    out.resize(priors.len().min(q.len()), 0.);
    improve(priors.iter().copied().zip(q.iter().copied()), scale, out);
}

// With positive model weights in [2^-149, 2^128), a common factor of 2^512 keeps the largest sum of addressable slots below 2^704. Even the least positive weight at the best score then exceeds 2^362. Small probabilities only need to round to zero at the final division.
const PRIOR_SCALE: f64 = f64::from_bits((1023 + 512) << 52);

fn improve(rows: impl Iterator<Item = (f64, f64)> + Clone, scale: f64, out: &mut [f64]) -> bool {
    let values = rows.clone().filter_map(|(p, v)| (p > 0.).then_some(v));
    let Some(top) = prior_peak(values, scale) else {
        out.fill(0.);
        return false;
    };
    improve_at(rows, top, scale, out);
    true
}

// A constrained solve keeps the support and the maximizing score fixed
// while it adjusts a nonnegative coefficient.
pub(crate) fn improve_at(
    rows: impl Iterator<Item = (f64, f64)> + Clone,
    top: PriorPeak,
    scale: f64,
    out: &mut [f64],
) {
    let mut sum = 0.;
    for (w, (p, q)) in out.iter_mut().zip(rows.clone()) {
        if wide_weight(p) {
            return improve_wide(rows, top.value, scale, out);
        }
        *w = top.mass(p, q, scale);
        sum += *w;
    }
    top.normalize(out, sum);
}

#[inline]
fn wide_weight(p: f64) -> bool {
    p > 0. && (p < f64::from(f32::from_bits(1)) || p > f64::from(f32::MAX))
}

// A large common log weight can erase a close score difference and
// taking logs of adjacent large weights can give a tie. Locate a
// competitive reference first. Center both terms on the same action
// before rounding. The largest prior alone can be on a losing action.
fn improve_wide(
    rows: impl Iterator<Item = (f64, f64)> + Clone,
    top: f64,
    scale: f64,
    out: &mut [f64],
) {
    let mut best = f64::NEG_INFINITY;
    let mut pivot = (1., top);
    for (p, q) in rows.clone().filter(|&(p, _)| p > 0.) {
        let x = p.ln() + scaled_difference(q, top, scale);
        if x > best || (x == best && p > pivot.0) {
            best = x;
            pivot = (p, q);
        }
    }
    let mut peak = f64::NEG_INFINITY;
    for (w, (p, q)) in out.iter_mut().zip(rows.clone()) {
        *w = if p > 0. {
            relative_log(p, pivot.0) + scaled_difference(q, pivot.1, scale)
        } else {
            f64::NEG_INFINITY
        };
        peak = peak.max(*w);
    }
    // Avoid an exp(log(ratio)) round trip on small, representable
    // tails. A second player's payoff can amplify even a single ulp.
    // Keep the centered log for cancellation near one or extreme odds.
    let mut sum = 0.;
    for (w, (p, q)) in out.iter_mut().zip(rows) {
        let delta = scaled_difference(q, pivot.1, scale) - peak;
        let ratio = p / pivot.0;
        *w = if p == 0. || delta == 0. {
            ratio
        } else if ratio.is_normal()
            && !(0.5..2.).contains(&ratio)
            && delta.abs() <= 1022. * std::f64::consts::LN_2
        {
            ratio * delta.exp()
        } else {
            (*w - peak).exp()
        };
        sum += *w;
    }
    for w in out {
        *w /= sum;
    }
}

// Both inputs are positive. Divide the smaller by the larger to
// preserve common power-of-two rescalings. Only subtract logs when
// the ratio could lose significand bits.
fn relative_log(p: f64, reference: f64) -> f64 {
    if p == reference {
        return 0.;
    }
    let (small, large) = (p.min(reference), p.max(reference));
    let log = if small >= large * 0.5 {
        ((small - large) / large).ln_1p()
    } else {
        let ratio = small / large;
        if ratio.is_normal() {
            ratio.ln()
        } else {
            small.ln() - large.ln()
        }
    };
    if p < reference { log } else { -log }
}

/// By default weight each branch by `prior * exp(inverse_temperature * Q)`.
/// [`PriorUpdate::reverse_kl`] instead solves for a reciprocal weight. Use the
/// acting player's score. By default report the ordinary expected return
/// for each player. [`PriorValue`] can include the relative entropy cost.
/// Visits have no additional effect. Mask actions
/// first and pass priors in the same order as the remaining branches.
///
/// An inverse temperature of zero conditions the prior on its support.
/// Pass a [`PriorUpdate`] to limit the change in relative entropy.
/// With the default divergence, uniform priors give
/// [`super::Rule::Boltzmann`] for positive temperatures.
///
/// # Errors
///
/// Requires a known player, finite utilities, a finite nonnegative inverse
/// temperature and one finite nonnegative prior per branch. At least one
/// prior must be positive.
pub fn prior_targets<A, U: Utility>(
    player: Player,
    branches: impl IntoIterator<Item = Branch<A, U>>,
    priors: &[f64],
    update: impl Into<PriorUpdate>,
) -> Result<TrainingTargets<A, U>, Error> {
    if player >= U::PLAYERS {
        return Err(Error::NoDecision);
    }
    let update = update.into();
    update.check_parameters()?;
    if priors.iter().any(|&p| p < 0. || !p.is_finite()) {
        return Err(Error::InvalidRule);
    }
    super::BranchRule::Prior(update).branch_labels(player, branches, Some(priors))
}

// Invalid probabilities take precedence over a non-finite payoff.
// Zero-probability payoffs must also be finite.
pub(super) fn check_inputs<U: Utility>(
    priors: &[f64],
    mut values: impl Iterator<Item = U>,
) -> Result<(), Error> {
    if priors.iter().any(|&p| p < 0. || !p.is_finite()) {
        return Err(Error::InvalidRule);
    }
    if !values.all(finite) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

// All three forms (tree edges, action scores and scalar rows) share the
// same distribution, KL reference, summation order and value objective.
pub(super) fn project<U: Utility>(
    player: Player,
    scores: impl Iterator<Item = f64> + Clone,
    critic: impl Iterator<Item = U> + Clone,
    priors: &[f64],
    update: PriorUpdate,
    weights: &mut [f64],
) -> Result<(U, PolicyCost), Error> {
    update
        .value
        .check(usize::from(U::PLAYERS), U::fixed_sum().is_some())?;
    let rows = priors.iter().copied().zip(scores);
    let charge = update.write_and_cost(priors, weights, rows)?;
    priced_mean(player, critic, weights, charge, |v, _| v)
}

impl PriorUpdate {
    // The root checks its objective and inputs once. Traversals check
    // the objective for all players up front and use stored model masses.
    // Unconstrained forward KL with no charge reads each normal model
    // weight for the last time when it writes the new policy.
    pub(super) fn project_retained<U: Utility>(
        self,
        player: Player,
        values: impl Iterator<Item = U> + Clone,
        weights: &mut [f64],
        scratch: &mut Vec<f64>,
        guard: impl FnOnce(U, &[f64]) -> U,
    ) -> Result<(U, PolicyCost), Error> {
        let scores = values.clone().map(|v| v.of(player));
        let scale = self.coefficient();
        if (scale == 0. || self.max_kl.is_none()) && !self.charges() {
            if self.direction == KlDirection::PriorToPolicy {
                reverse::project_retained(scores, scale, weights, scratch)?;
                return priced_mean(player, values, weights, value::Cost::default(), guard);
            }
            // Discover any exceptional dynamic range while reducing
            // the supported scores. Keep the row intact until then.
            let mut wide = false;
            let supported = weights.iter().zip(scores.clone()).filter_map(|(&p, q)| {
                wide |= wide_weight(p);
                (p > 0.).then_some(q)
            });
            let top = prior_peak(supported, scale).ok_or(Error::NoDecision)?;
            if !wide {
                let mut sum = 0.;
                for (w, q) in weights.iter_mut().zip(scores) {
                    *w = top.mass(*w, q, scale);
                    sum += *w;
                }
                top.normalize(weights, sum);
                return priced_mean(player, values, weights, value::Cost::default(), guard);
            }
        }
        // The constrained, priced and wide-range solvers can revisit
        // the prior. Reuse one scratch column across the traversal.
        let charge = super::_scores::with_policy_in(weights.len(), scratch, |priors| {
            priors.copy_from_slice(weights);
            self.write_and_cost(priors, weights, priors.iter().copied().zip(scores))
        })?;
        priced_mean(player, values, weights, charge, guard)
    }
}

// Apply any tree-specific guard to the expectation before the actor's
// charge or a transfer credit moves the return outside that interval.
fn priced_mean<U: Utility>(
    player: Player,
    critic: impl Iterator<Item = U> + Clone,
    weights: &[f64],
    charge: value::Cost,
    guard: impl FnOnce(U, &[f64]) -> U,
) -> Result<(U, PolicyCost), Error> {
    let cost = PolicyCost::new(usize::from(player), charge);
    // A frozen selector pays the same KL price even if the critic has a
    // smaller range, or is constant on the selected actions.
    let mean = policy_mean(weights.iter().copied().zip(critic));
    Ok((cost.apply(guard(mean, weights))?, cost))
}

#[cfg(test)]
mod tests;
