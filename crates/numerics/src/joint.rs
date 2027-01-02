//! Back up a fixed action draw followed by a chance node. Do not form the joint probability before multiplying by the return. The two weights can underflow even when the contribution fits in binary64.

use crate::binary::{
    BranchProducts,
    average::{conditional_mean, joint::ChanceMass},
};
use crate::needs_exact;

/// An affine scalar backup. A zero discount ignores even a non-finite continuation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub reward: f64,
    pub discount: f64,
}

impl Edge {
    #[inline]
    pub fn apply(self, child: f64) -> f64 {
        if self.discount == 0. {
            self.reward
        } else {
            self.discount.mul_add(child, self.reward)
        }
    }
}

/// Chance probability, edge, and continuation of one outcome.
pub type Outcome = (f64, Edge, f64);

/// Back up a validated action law, retaining each factor until after multiplication.
pub fn mean<I: Iterator<Item = Outcome> + Clone>(
    rows: impl Iterator<Item = (f64, I)> + Clone,
    target: f64,
) -> Option<f64> {
    let mut sum = 0.;
    let mut magnitude = 0.;
    let mut count = 0;
    let mut first = 0.;
    let mut equal = true;
    let mut tiny = false;
    for (raw, outcomes) in rows.clone() {
        let p = if target == 1. { raw } else { raw / target };
        tiny |= target != 1. && p.abs() < f64::MIN_POSITIVE;
        let mut action = 0.;
        let mut size = 0.;
        for (w, edge, next) in outcomes {
            let future = if edge.discount == 0. { 0. } else { next };
            let q = edge.apply(future);
            if !q.is_finite() {
                return None;
            }
            if count == 0 {
                first = q;
            }
            equal &= q == first;
            action += w * q;
            size += w * (edge.reward.abs() + (edge.discount * future).abs());
            count += 1;
        }
        sum += p * action;
        magnitude += p.abs() * size;
    }
    if equal {
        return Some(first);
    }
    if !tiny && !needs_exact(sum, magnitude, count) {
        return sum.is_finite().then_some(sum);
    }
    if let Some(value) = exact::<_, false>(rows.clone(), target) {
        return Some(value);
    }
    // Every branch already passed the finite check. Rounding an accepted unit mass slightly high can push a sum beyond MAX.
    // Recover the denominator of each law before rounding its mean.
    let value = conditional_mean(rows.map(|(p, children)| {
        let q = conditional_mean(children.map(|(w, edge, next)| (w, edge.apply(next))));
        (p, q)
    }));
    value.is_finite().then_some(value)
}

/// Recompute a difference when the compensated fast path loses precision.
/// Positive weights encode the target and negative weights the baseline.
#[cold]
pub fn difference<I: Iterator<Item = Outcome> + Clone>(
    rows: impl Iterator<Item = (f64, I)> + Clone,
) -> Option<f64> {
    exact::<_, true>(rows, 1.)
}

#[cold]
fn exact<I: Iterator<Item = Outcome> + Clone, const DIFFERENCE: bool>(
    rows: impl Iterator<Item = (f64, I)> + Clone,
    target_mass: f64,
) -> Option<f64> {
    // Match the root's dot product when the policy mass rounds to one.
    // A difference needs both exact divisors to cancel a common offset, except when both choices are deterministic.
    if (!DIFFERENCE && target_mass == 1.) || rows.clone().all(|(p, _)| p.abs() == 1.) {
        let mut sum = BranchProducts::zero();
        accumulate::<_, DIFFERENCE>(&mut sum, rows)?;
        let value = sum.value();
        return value.is_finite().then_some(value);
    }
    conditional::<_, DIFFERENCE>(rows)
}

// Keep the larger quotient buffers off the ordinary and deterministic paths. Subtract the two conditional expectations before rounding either.
#[cold]
#[inline(never)]
fn conditional<I: Iterator<Item = Outcome> + Clone, const DIFFERENCE: bool>(
    rows: impl Iterator<Item = (f64, I)> + Clone,
) -> Option<f64> {
    use crate::binary::average::joint::Law;

    let law = |negative| {
        let terms = rows
            .clone()
            .filter(|(p, _)| (*p < 0.) == negative)
            .map(|(p, children)| (p.abs(), children));
        let mut sum = BranchProducts::zero();
        accumulate::<_, DIFFERENCE>(&mut sum, terms.clone())?;
        Some(Law::new(sum, terms.map(|(p, _)| p)))
    };
    let target = law(false)?;
    if DIFFERENCE {
        target.difference(&law(true)?)
    } else {
        target.value()
    }
}

#[inline]
fn accumulate<I: Iterator<Item = Outcome> + Clone, const DIFFERENCE: bool>(
    sum: &mut BranchProducts,
    rows: impl Iterator<Item = (f64, I)>,
) -> Option<()> {
    for (p, outcomes) in rows {
        // In an advantage, two actions can reach the same future via different chance laws. The missing bit in three copies of 1/3 would charge only one of them for that future. Divide the whole branch sum, keeping reward and continuation together.
        if DIFFERENCE && let Some(mass) = ChanceMass::nonunit(outcomes.clone().map(|x| x.0)) {
            let mut action = BranchProducts::zero();
            add_action(&mut action, p, outcomes)?;
            mass.combine(action, sum);
        } else {
            add_action(sum, p, outcomes)?;
        }
    }
    Some(())
}

fn add_action(
    sum: &mut BranchProducts,
    p: f64,
    outcomes: impl Iterator<Item = Outcome>,
) -> Option<()> {
    for (w, edge, next) in outcomes {
        if !edge.reward.is_finite() || (edge.discount != 0. && !next.is_finite()) {
            return None;
        }
        sum.term([p, w, 1., edge.reward]);
        if edge.discount != 0. {
            sum.term([p, w, edge.discount, next]);
        }
    }
    Some(())
}

// Verify a reduction to one reward plus a common continuation. Both identities must hold in the given binary weights. Rounding a nonunit mass to one can amplify the error when the continuation is large.
pub fn exact_reward(
    actions: impl Iterator<Item = f64>,
    parts: impl Iterator<Item = (f64, f64, f64)>,
    candidate: f64,
) -> bool {
    let mut mass = crate::binary::Products::zero();
    let mut rewards = BranchProducts::zero();
    for (action, chance, reward) in parts {
        mass.add(action, chance);
        rewards.term([action, chance, reward, 1.]);
    }
    // The raw policy need only be *near* unit mass. A shared successor requires total outcome mass equal to that same action mass.
    for action in actions {
        mass.add(-action, 1.);
        rewards.term([-candidate, action, 1., 1.]);
    }
    mass.sign().is_eq() && rewards.sign().is_eq()
}

#[cfg(test)]
mod conditional {
    use super::*;
    use crate::binary::average::joint::Law;

    fn law(rows: &[(f64, &[Outcome])]) -> Option<Law> {
        let mut products = BranchProducts::zero();
        accumulate::<_, true>(
            &mut products,
            rows.iter().map(|&(p, r)| (p, r.iter().copied())),
        )?;
        Some(Law::new(products, rows.iter().map(|&(p, _)| p)))
    }

    fn value(rows: &[(f64, &[Outcome])]) -> Option<f64> {
        law(rows)?.value()
    }

    fn reward(p: f64, reward: f64) -> Outcome {
        (
            p,
            Edge {
                reward,
                discount: 0.,
            },
            0.,
        )
    }

    #[test]
    fn condition_after_combining_actions_and_chance_outcomes() {
        let b = 2_f64.powi(54);
        let e = f64::EPSILON;
        for s in [-1., 1.] {
            let first = [reward(0.5, -2. * s * b), reward(0.5, s)];
            let second = [reward(1., 5. * s * b)];
            let last = [reward(1., 0.)];
            let mut rows: [_; 3] = [
                (0.625, first.as_slice()),
                (0.125, second.as_slice()),
                (0.25 + e, last.as_slice()),
            ];
            for _ in 0..rows.len() {
                assert_eq!(value(&rows), Some(s * 0.3125 / (1. + e)));
                rows.rotate_left(1);
            }
        }
    }

    #[test]
    fn quotient_precedes_underflow_and_overflow() {
        let e = f64::EPSILON;
        let tiny = f64::from_bits(1);
        let zero = [reward(1., 0.)];
        let t = [reward(1., tiny)];
        let m = [reward(1., f64::MAX)];
        assert_eq!(value(&[(0.5, &t), (0.5 - e, &zero)]), Some(tiny));
        assert_eq!(value(&[(0.5, &t), (0.5 + e, &zero)]), Some(0.));
        assert_eq!(value(&[(0.5, &m), (0.5 + e, &m)]), Some(f64::MAX));
    }

    #[test]
    fn mixed_advantage_keeps_the_unrounded_common_future() {
        let e = f64::EPSILON;
        let b = 2_f64.powi(54);
        let next = |reward| {
            (
                1.,
                Edge {
                    reward,
                    discount: 1.,
                },
                b,
            )
        };
        let base = [next(0.)];
        let loss = [next(-0.5)];
        let old = law(&[(0.5, &base), (0.5 - e, &base)]).unwrap();
        let new = law(&[(0.625, &loss), (0.125, &base), (0.25 + e, &base)]).unwrap();
        let expected = -0.3125 / (1. + e);
        assert_eq!(new.difference(&old), Some(expected));
        assert_eq!(old.difference(&new), Some(-expected));
        assert_eq!(new.difference(&new), Some(0.));
        assert_eq!(new.value(), Some(b));
        assert_eq!(old.value(), Some(b));
    }

    #[test]
    fn differencing_can_precede_an_overflowing_counterfactual() {
        let max = f64::MAX;
        let future = [(
            1.,
            Edge {
                reward: max,
                discount: 1.,
            },
            max,
        )];
        let one = [reward(1., max)];
        let minus_one = [reward(1., -max)];
        let new = law(&[(1., &future)]).unwrap();
        let old = law(&[(1., &one)]).unwrap();
        assert_eq!(new.difference(&old), Some(max));
        assert_eq!(old.difference(&law(&[(1., &minus_one)]).unwrap()), None);
        assert_eq!(new.value(), None);
    }
}
