//! Account for the cost of changing policies in the decision's value.

use super::{Error, PriorUpdate};
use crate::root::_loss::Reference;

/// How to value the policy in [`super::prior_targets`] or a tree readout.
///
/// For inverse temperature `beta > 0`, write `p` for the prior conditioned
/// on the eligible actions. The selected policy `pi` maximizes
/// `E_pi[Q] - penalty / beta` subject to any KL cap. The direction of
/// the penalty is [`super::KlDirection`]. A cap may lower
/// the coefficient used for selecting actions. The cost always uses the
/// **original** beta. Zero beta or zero budget returns the prior for free.
///
/// With `KL(pi || p)` and no cap this equals `log(sum p*exp(beta*Q))/beta`.
/// For a fixed prior and support this value is monotone and 1-Lipschitz
/// in the maximum norm. Changing the set of visited actions changes that
/// support. The bound does not imply that more simulations improve play.
///
/// ```
/// use arbolearn::root::{Branch, PriorUpdate, PriorValue, prior_targets};
/// let arms = [Branch::new('a', 0.), Branch::new('b', 1.)];
/// let beta = 3_f64.ln();
/// let update = PriorUpdate::new(beta).with_value(PriorValue::Soft);
/// let labels = prior_targets(0, arms, &[1., 1.], update)?;
/// assert!((labels.policy[1].1 - 0.75).abs() < 1e-14);
/// assert!((labels.value.unwrap() - 2_f64.ln() / beta).abs() < 1e-14);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PriorValue {
    /// Report ordinary expected returns under the selected policy.
    #[default]
    Expected,
    /// Charge only the actor. Use for scalar or general-sum rewards.
    Soft,
    /// Charge the actor and credit the other player. Requires exactly
    /// two players. Use this for [`crate::utility::ZeroSum`] and its
    /// two-coordinate dense equivalent to preserve the sum.
    Transfer,
}

impl PriorValue {
    pub(in crate::root) fn check(self, players: usize, fixed_sum: bool) -> Result<(), Error> {
        match self {
            Self::Soft if fixed_sum => Err(Error::InvalidRule),
            Self::Transfer if players != 2 => Err(Error::InvalidRule),
            _ => Ok(()),
        }
    }
}

/// A decision's KL charge for state-return estimators. The same
/// charge applies to every action sampled from this decision. The
/// selector determines the charge even when a separate critic supplies
/// the payoffs. Use the default for a decision with no regularizer.
///
/// A branch Q excludes this charge. Its continuation already includes
/// the charges at future decisions. The state value includes both.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PolicyCost {
    player: usize,
    cost: Cost,
}

impl PolicyCost {
    pub(super) fn new(player: usize, cost: Cost) -> Self {
        if cost.is_zero() {
            Self::default()
        } else {
            Self { player, cost }
        }
    }

    /// Reconstruct the root charge reported by an accelerator. A charge
    /// larger than `f64::MAX` can be stored as two equal finite units.
    /// [`Self::apply`] checks the actor against the reward coordinates.
    ///
    /// # Errors
    ///
    /// Requires a finite, nonnegative unit and a regularized objective
    /// for every positive charge.
    pub fn from_units(
        player: usize,
        objective: PriorValue,
        amount: f64,
        doubled: bool,
    ) -> Result<Self, Error> {
        if !amount.is_finite() || amount < 0. || (amount > 0. && objective == PriorValue::Expected)
        {
            return Err(Error::InvalidRule);
        }
        Ok(Self::new(
            player,
            Cost {
                amount,
                doubled,
                transfer: objective == PriorValue::Transfer,
            },
        ))
    }

    /// The coordinate charged. A scalar projection uses coordinate zero,
    /// including for a credit. A zero cost has no affected coordinate.
    pub fn actor(self) -> Option<usize> {
        (!self.is_zero()).then_some(self.player)
    }

    /// Whether the other player is credited with the same amount.
    pub fn is_transfer(self) -> bool {
        self.cost.transfer
    }

    /// The amount to charge and whether to count that amount twice.
    /// This representation also covers two finite terms whose sum overflows.
    /// A scalar projection of a transfer credit has a negative amount.
    pub fn units(self) -> (f64, bool) {
        (self.cost.amount, self.cost.doubled)
    }

    /// Whether the sampled reward can be used unchanged.
    pub fn is_zero(self) -> bool {
        self.cost.is_zero()
    }

    /// Project to a scalar evaluator reading one player's rewards. A soft
    /// charge affects only the actor. For a transfer, the other player's
    /// projected charge is negative so replay credits the original amount.
    ///
    /// # Errors
    ///
    /// Requires a valid player and charge in the original coordinate system.
    pub fn for_player(self, players: usize, player: usize) -> Result<Self, Error> {
        if player >= players || self.player >= players {
            return Err(Error::NoDecision);
        }
        if self.is_transfer() && players != 2 {
            return Err(Error::InvalidRule);
        }
        if player != self.player && !self.is_transfer() {
            return Ok(Self::default());
        }
        let mut cost = self.cost;
        cost.transfer = false;
        if player != self.player {
            cost.amount = -cost.amount;
        }
        Ok(Self::new(0, cost))
    }

    /// Apply this charge to the current reward in the original player
    /// coordinates. For a transfer the opponent receives the same amount.
    ///
    /// # Errors
    ///
    /// Rejects incompatible utility types and non-finite inputs or results.
    pub fn apply<U: crate::utility::Utility>(self, reward: U) -> Result<U, Error> {
        if !super::finite(reward) {
            return Err(Error::NonFinite);
        }
        if self.is_zero() {
            return Ok(reward);
        }
        self.check::<U>()?;
        let value =
            U::from_coordinates(|p| self.cost.apply(reward.of(p), usize::from(p) == self.player));
        super::finite(value)
            .then_some(value)
            .ok_or(Error::NonFinite)
    }

    fn check<U: crate::utility::Utility>(self) -> Result<(), Error> {
        if self.player >= usize::from(U::PLAYERS) {
            return Err(Error::NoDecision);
        }
        let mode = if self.cost.transfer {
            PriorValue::Transfer
        } else {
            PriorValue::Soft
        };
        mode.check(usize::from(U::PLAYERS), U::fixed_sum().is_some())
    }

    // Carry a signed term separately to avoid losing a small difference
    // on a path with a large baseline. Two equal halves may be needed.
    #[cfg(feature = "rl")]
    pub(crate) fn term<U: crate::utility::Utility>(self) -> Result<(U, bool), Error> {
        self.check::<U>()?;
        let unit = Cost {
            doubled: false,
            ..self.cost
        };
        Ok((
            U::from_coordinates(|p| unit.apply(0., usize::from(p) == self.player)),
            self.cost.doubled,
        ))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Cost {
    amount: f64,
    doubled: bool,
    transfer: bool,
}

impl Cost {
    pub(super) fn is_zero(self) -> bool {
        self.amount == 0.
    }

    pub(super) fn apply(self, raw: f64, actor: bool) -> f64 {
        let change = if actor {
            -self.amount
        } else if self.transfer {
            self.amount
        } else {
            return raw;
        };
        if self.doubled {
            2. * (0.5 * raw + change)
        } else {
            raw + change
        }
    }
}

impl PriorUpdate {
    /// Whether a valid update can charge for changing the prior.
    /// Equal scores or a single available action can still give zero cost.
    pub fn charges(self) -> bool {
        self.value != PriorValue::Expected
            && self.inverse_temperature > 0.
            && self.max_kl != Some(0.)
    }

    // KL at the final feasible policy, never at an intermediate trial.
    pub(super) fn write_and_cost(
        self,
        priors: &[f64],
        weights: &mut [f64],
        rows: impl Iterator<Item = (f64, f64)> + Clone,
    ) -> Result<Cost, Error> {
        // The projection, any capped trials and the price all use the
        // same positive support. Zero-mass padding cannot widen the range.
        let values = rows.clone().filter_map(|(p, q)| (p > 0.).then_some(q));
        let Some(top) = super::prior_peak(values, self.coefficient()) else {
            weights.fill(0.);
            return Err(Error::NoDecision);
        };
        let measured = self.write(priors, weights, rows, top)?;
        let (lo, hi) = (top.tail, top.value);
        if !self.charges() || lo == hi {
            return Ok(Cost::default());
        }
        let kl = match measured {
            Some(kl) => kl,
            None => self.direction.penalty(&Reference::new(priors)?, weights),
        };
        let beta = self.inverse_temperature;
        // Integrating d(KL)/db = b Var_b(Q) from zero to b <= beta
        // bounds the cost by beta * range² / 8. This guard matters if
        // rounding of a nearly unchanged prior dominates the measured KL.
        // Multiply beta first so the square cannot underflow on its own.
        let half = if (hi - lo).is_finite() {
            (hi - lo) * 0.5
        } else {
            0.5 * hi - 0.5 * lo
        };
        let factor = match self.direction {
            super::KlDirection::PolicyToPrior => (beta * half).min(4.) * 0.5,
            // Optimality versus the prior gives KL/beta <= range * TV.
            // Pinsker then gives KL/beta <= beta * range² / 2. Also TV <= 1.
            super::KlDirection::PriorToPolicy => (beta * half).min(1.) * 2.,
        };
        let cost = (kl / beta).min(factor * half);
        // The cost can exceed MAX while both the expected and the soft
        // values fit. In that case keep half until after cancellation.
        let doubled = !cost.is_finite();
        let amount = if doubled {
            ((0.5 * kl) / beta).min(0.5 * factor * half)
        } else {
            cost
        };
        Ok(Cost {
            amount,
            doubled,
            transfer: self.value == PriorValue::Transfer,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        root::{Branch, prior_targets},
        utility::{GeneralSum, Utility, ZeroSum},
    };

    #[test]
    fn scalar_charge_equals_one_coordinate_of_the_joint_update() -> Result<(), Error> {
        for actor in [0, 1] {
            for (unit, doubled) in [(1., false), (0.75 * f64::MAX, true)] {
                let reward = if actor == 0 {
                    ZeroSum(f64::MAX)
                } else {
                    ZeroSum(-f64::MAX)
                };
                let cost = PolicyCost::from_units(actor, PriorValue::Transfer, unit, doubled)?;
                let both = cost.apply(reward)?;
                for i in [0, 1] {
                    let scalar = cost.for_player(2, i)?;
                    assert_eq!(
                        scalar.units(),
                        (if i == actor { unit } else { -unit }, doubled)
                    );
                    assert_eq!(scalar.apply(reward.of(i as u8))?, both.of(i as u8));
                }
                assert!(cost.for_player(3, 0).is_err());
                assert!(cost.for_player(2, 2).is_err());
            }
        }
        let soft = PolicyCost::from_units(1, PriorValue::Soft, 4., false)?;
        assert_eq!(soft.for_player(3, 1)?.apply(7.)?, 3.);
        assert!(soft.for_player(3, 2)?.is_zero());
        assert!(soft.for_player(1, 0).is_err());
        Ok(())
    }

    fn soft(beta: f64) -> PriorUpdate {
        PriorUpdate::new(beta).with_value(PriorValue::Soft)
    }

    fn scalar(q: [f64; 2], p: [f64; 2], update: PriorUpdate) -> f64 {
        let branches = [Branch::new(0, q[0]), Branch::new(1, q[1])];
        prior_targets(0, branches, &p, update)
            .unwrap()
            .value
            .unwrap()
    }

    #[test]
    fn price_matches_a_fresh_measurement_on_the_final_visited_support() -> Result<(), Error> {
        for n in [3, 64, 65, 129] {
            let q: Vec<_> = (0..n).map(|i| i as f64 / n as f64).collect();
            let visits: Vec<_> = (0..n).map(|i| u32::from(i % 5 != 1)).collect();
            let p: Vec<_> = (0..n).map(|i| 1. + (i * 19 % 47) as f64).collect();
            let mut masked = p.clone();
            let mut base = p;
            for ((v, raw), weight) in visits.iter().zip(&mut masked).zip(&mut base) {
                if *v == 0 {
                    *weight = 0.;
                    *raw = f64::NAN;
                }
            }
            let prior = Reference::new(&base)?;
            for step in [PriorUpdate::new(5.), PriorUpdate::reverse_kl(5.)] {
                for cap in [1e-15, 0.04, 10.] {
                    let rule = step.with_value(PriorValue::Soft).with_max_kl(cap);
                    let mut policy = vec![0.; n];
                    let cost = rule.write_visited_with_cost(
                        0,
                        &q,
                        &visits,
                        &masked,
                        &mut policy,
                        &mut [0.],
                    )?;
                    let kl = step.direction.penalty(&prior, &policy);
                    assert!(kl <= cap);
                    assert_eq!(cost.units(), (kl / step.inverse_temperature, false));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn log_partition_and_constrained_objective_have_the_same_policy_as_the_update() {
        let p = [0.75, 0.25];
        let q = [-1., 1.];
        for beta in [0.1_f64, 1., 10., 100., 500.] {
            let expected = (p[0] * (-beta).exp() + p[1] * beta.exp()).ln() / beta;
            assert!((scalar(q, p, soft(beta)) - expected).abs() < 1e-13);
        }
        let cap = 0.5 * (4_f64 / 3.).ln();
        for beta in [1., 10., f64::MAX] {
            let update = soft(beta).with_max_kl(cap);
            let uncharged = scalar(q, p, update.with_value(PriorValue::Expected));
            assert!(uncharged.abs() < 1e-9);
            assert!((scalar(q, p, update) + cap / beta).abs() < 1e-9);
        }
        assert_eq!(scalar(q, p, soft(0.)), -0.5);
        assert_eq!(scalar(q, p, soft(f64::MAX).with_max_kl(0.)), -0.5);
    }

    #[test]
    fn conditional_soft_value_is_monotone_and_nonexpanding() {
        // Boltzmann policy evaluation alone decreases here.
        let q = [-3., 0.];
        let r = [-2., 0.];
        let update = PriorUpdate::new(1.);
        assert!(scalar(q, [1.; 2], update) > scalar(r, [1.; 2], update));
        for cap in [None, Some(0.), Some(0.02), Some(0.5)] {
            for beta in [0., 0.001, 1., 5., 1e9] {
                let mut u = soft(beta);
                u.max_kl = cap;
                for p in [[1., 1.], [0., 1.], [9., 1.]] {
                    let old = scalar(q, p, u);
                    let new = scalar(r, p, u);
                    assert!((-1e-10..=1. + 1e-10).contains(&(new - old)));
                    assert!((scalar([2., 5.], p, u) - old - 5.).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn price_handles_tiny_temperatures_and_values_near_both_finite_limits() {
        let p = [6., 21.];
        assert_eq!(scalar([0., 1.], p, soft(1e-40)), 21. / 27.);
        assert_eq!(scalar([0.4; 2], p, soft(1e-300)), 0.4);
        let unit = scalar([0., 1.], p, soft(1.));
        let small = scalar([0., 1e-200], p, soft(1e200));
        assert!((small * 1e200 - unit).abs() < 1e-14);
        let tiny = f64::from_bits(1);
        let max = f64::MAX;
        let huge = scalar([-max, max], [1., tiny], soft(380. / max));
        let expected = 1. + (tiny.ln() + (-760. - tiny.ln()).exp().ln_1p()) / 380.;
        assert!((huge / max - expected).abs() < 1e-13);
    }

    #[test]
    fn transfer_preserves_both_actors_and_unvisited_padding() {
        let b = 3_f64.ln();
        let v = 2_f64.ln() / b;
        let u = soft(b).with_value(PriorValue::Transfer);
        for actor in [0, 1] {
            let sign = if actor == 0 { 1. } else { -1. };
            let arms = [
                Branch::new('a', ZeroSum(0.)),
                Branch::new('b', ZeroSum(sign)),
            ];
            let result = prior_targets(actor, arms, &[1., 1.], u).unwrap();
            assert!((result.value.unwrap().0 - sign * v).abs() < 1e-14);
            assert_eq!(
                prior_targets(actor, arms, &[1., 1.], soft(b)),
                Err(Error::InvalidRule)
            );
            let mut value = [0.; 2];
            let mut policy = [0.; 3];
            u.write_visited_targets(
                usize::from(actor),
                &[0., 0., f64::NAN, f64::NAN, sign, -sign],
                &[1, 0, 1],
                &[1., f64::INFINITY, 1.],
                &mut policy,
                &mut value,
            )
            .unwrap();
            assert_eq!(policy[1], 0.);
            assert_eq!(value[0], -value[1]);
            assert!((value[0] - sign * v).abs() < 1e-14);
        }
        let arms = [
            Branch::new(1, GeneralSum([4., 0.])),
            Branch::new(2, GeneralSum([4., 1.])),
        ];
        let other = |rule| {
            prior_targets(1, arms, &[1.; 2], rule)
                .unwrap()
                .value
                .unwrap()
                .0
        };
        assert_eq!(other(soft(b))[0], 4.);
        assert!((other(soft(b))[1] - v).abs() < 1e-14);
        assert!((other(u)[0] - (4. + 0.75 - v)).abs() < 1e-14);
        assert_eq!(
            prior_targets(0, [Branch::new(0, 0.)], &[1.], u),
            Err(Error::InvalidRule)
        );
    }
}
