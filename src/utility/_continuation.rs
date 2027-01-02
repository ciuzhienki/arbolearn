//! Retain the rounding error between successive applications of [`Backup`].

use super::{Backup, Utility};

mod _discount;
use _discount::Discount;

/// A continuation for a reverse pass over a path. Each player carries one extra floating-point number so an intermediate rounding need not erase a later reward. Reading [`Self::value`] leaves this correction intact. This still uses finite precision.
///
/// Start at the final prediction and prepend each edge once. As for [`Backup::apply`], supply finite data and check the resulting value if the path may overflow.
///
/// ```
/// use arbolearn::utility::{Backup,Continuation};
/// let m = 2f64.powi(54);
/// let edge = |reward| Backup {reward, discount:1.};
/// let middle = Continuation::new(1.).prepend(edge(m));
/// assert_eq!(middle.value(), m);
/// assert_eq!(middle.prepend(edge(-m)).value(), 1.);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Continuation<R = f64> {
    pub(crate) high: R,
    pub(crate) low: R,
}

impl<R: Utility> Continuation<R> {
    /// Start at a known terminal payoff or bootstrap.
    #[inline]
    pub fn new(value: R) -> Self {
        Self {
            high: value,
            low: R::zero(),
        }
    }

    /// The rounded value at this point on the path.
    #[inline]
    pub fn value(self) -> R {
        self.high
    }

    /// Include one earlier search edge. A zero discount resets both parts.
    /// Each coordinate without a correction rounds once as in [`Backup::apply`].
    /// The correction for the next edge is itself an `f64` per player.
    /// A residual smaller than the subnormal grid can round to zero.
    #[inline]
    pub fn prepend(self, edge: Backup<R>) -> Self {
        if edge.discount == 0. {
            return Self::new(edge.reward);
        }
        if self.low == R::zero() {
            return Self::from_leaf(edge, self.high);
        }
        let result = Self::new(edge.reward).plus(self.scale(edge.discount));
        // Another player's correction must not change this player's rounding.
        let clean = |p| self.low.of(p) == 0.;
        if R::PLAYERS > 1 && (0..R::PLAYERS).any(clean) {
            return result.replace_where(Self::from_leaf(edge, self.high), clean);
        }
        result
    }

    // Rounding the product before adding the reward can turn a strict
    // win into an exact tie. Keep the fused result as high.
    #[inline]
    fn from_leaf(edge: Backup<R>, value: R) -> Self {
        let high = edge.apply(value);
        let low = edge.td_error(high, value);
        Self { high, low }
    }

    // Back up a checked path in reverse. Callers supply edges in play
    // order, with a place to record each return or other local data.
    // Only write to scratch storage until the whole path succeeds.
    // The unrounded continuation crosses the tree / rollout boundary.
    #[inline]
    #[cfg(any(feature = "rl", feature = "search", test))]
    pub(crate) fn back_up<T>(
        mut self,
        path: impl DoubleEndedIterator<Item = (T, Backup<R>)>,
        mut record: impl FnMut(T, R),
    ) -> Option<Self> {
        if !super::finite(self.value()) {
            return None;
        }
        for (slot, edge) in path.rev() {
            self = self.prepend(edge);
            let value = self.value();
            if !super::finite(value) {
                return None;
            }
            record(slot, value);
        }
        Some(self)
    }

    // TwoSum per coordinate. The leading term does not need to be larger than the second term, even immediately after cancellation.
    #[inline]
    pub(crate) fn sum(a: R, b: R) -> Self {
        let high = a.plus_scaled(b, 1.);
        let low = R::from_coordinates(|p| {
            let (x, y, s) = (a.of(p), b.of(p), high.of(p));
            let v = s - x;
            (x - (s - v)) + (y - v)
        });
        Self { high, low }
    }

    #[inline]
    pub(crate) fn plus(self, other: Self) -> Self {
        let result = self.add_parts(other);
        if (0..R::PLAYERS).all(|p| result.high.of(p).is_finite()) {
            return result;
        }
        self.recover(other, result)
    }

    // The two high words can round to infinity even though including the low words first would give MAX. Only rescale the affected coordinates.
    #[cold]
    fn recover(self, other: Self, result: Self) -> Self {
        let half = |x: Self| Self {
            high: x.high.scaled(0.5),
            low: x.low.scaled(0.5),
        };
        let value = half(self).add_parts(half(other));
        result.repair_with(Self {
            high: value.high.scaled(2.),
            low: value.low.scaled(2.),
        })
    }

    pub(crate) fn repair_with(self, fallback: Self) -> Self {
        self.replace_where(fallback, |p| !self.high.of(p).is_finite())
    }

    // Selecting only the rounded value would lose the residual on the next edge.
    pub(crate) fn replace_where(
        self,
        other: Self,
        replace: impl Fn(super::Player) -> bool,
    ) -> Self {
        let choose =
            |a: R, b: R| R::from_coordinates(|p| if replace(p) { b.of(p) } else { a.of(p) });
        Self {
            high: choose(self.high, other.high),
            low: choose(self.low, other.low),
        }
    }

    // The intercept r + d * (v - c * q) occurs in both a materialized
    // branch and a trace backup. Preserve both words until the caller
    // has included the incoming reward and any remaining continuation.
    #[inline]
    pub(crate) fn intercept(edge: Backup<R>, v: R, q: R, c: f64) -> Self {
        let delta = Self::new(v).plus(Self::new(q).scale(-c));
        let result = delta.prepend(edge);
        if (0..R::PLAYERS).all(|p| delta.high.of(p).is_finite()) {
            return result;
        }
        result.replace_where(Self::wide_intercept(edge, v, q, c), |p| {
            !delta.high.of(p).is_finite()
        })
    }

    #[cold]
    fn wide_intercept(edge: Backup<R>, v: R, q: R, c: f64) -> Self {
        // The difference fits in half units. A single rounded FMA here
        // can still erase the entire answer after cancellation with r.
        let half = Self::new(v.scaled(0.5)).plus(Self::new(q.scaled(0.5)).scale(-c));
        if edge.discount <= 0.5 {
            // Double the discount first, even at its smallest nonzero value.
            half.prepend(Backup {
                discount: 2. * edge.discount,
                ..edge
            })
        } else {
            // Keep the product bounded until the reward is included.
            half.prepend(Backup {
                reward: edge.reward.scaled(0.5),
                ..edge
            })
            .scale(2.)
        }
    }

    #[inline]
    fn add_parts(self, other: Self) -> Self {
        let top = Self::sum(self.high, other.high);
        let tail = self.low.plus_scaled(other.low, 1.);
        Self::sum(top.high, top.low.plus_scaled(tail, 1.))
    }

    #[cfg(any(feature = "learning", feature = "search"))]
    pub(crate) fn weighted_parts(self, base: R, w: f64) -> Self {
        // Opposite extremes can overflow the difference. Keep 1-w as a pair too.
        let keep = 1. - w;
        let mut start = Self::new(base).scale(keep);
        // A second rounding of the low word can change the surviving
        // reward after cancellation. Match the device's fused correction.
        let residual = (1. - keep) - w;
        start.low = R::from_coordinates(|p| base.of(p).mul_add(residual, start.low.of(p)));
        start.plus(self.scale(w))
    }

    #[inline]
    pub(crate) fn scale(self, w: f64) -> Self {
        if w == 1. {
            return self;
        }
        if w == 0. {
            return Self::new(R::zero());
        }
        let high = self.high.scaled(w);
        // A rounded low-word product can erase the remaining value
        // when it cancels the high-word product's rounding error.
        let low = R::from_coordinates(|p| {
            let error = self.high.of(p).mul_add(w, -high.of(p));
            self.low.of(p).mul_add(w, error)
        });
        Self { high, low }
    }
}

/// Collapse a stream of edges in the order they arrive, retaining a rounding correction for each player's accumulated reward.
///
/// This is the forward counterpart to [`Continuation`]. Use it when simulating a forced sequence, combining a decision with following chance outcomes, or repeating an action. The prefix keeps very small positive discount products scaled so a large later reward can still contribute. Calling [`Self::edge`] reads the rounded result without consuming the correction. The returned `f64` discount can underflow to zero even when [`Self::apply`] still depends on the final payoff. Use a reverse pass when the whole trajectory is already available.
///
/// ```
/// use arbolearn::utility::{Backup, Prefix};
/// let edge = |reward| Backup { reward, discount: 1. };
/// let m = 2f64.powi(54);
/// let path = Prefix::new().append(edge(m)).append(edge(1.));
/// assert_eq!(path.edge().reward, m);
/// assert_eq!(path.apply(-m), 1.);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Prefix<R = f64> {
    reward: Continuation<R>,
    discount: Discount,
}

impl<R: Utility> Default for Prefix<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: Utility> Prefix<R> {
    /// The empty path.
    #[inline]
    pub fn new() -> Self {
        Self {
            reward: Continuation::new(R::zero()),
            discount: Discount::ONE,
        }
    }

    /// Append a finite reward and its discount. A closed path ignores all following edges.
    #[inline]
    pub fn append(mut self, edge: Backup<R>) -> Self {
        self.add_reward(edge.reward);
        self.discount_by(edge.discount);
        self
    }

    #[inline]
    pub(crate) fn add_reward(&mut self, reward: R) {
        self.reward = self.join(Continuation::new(reward));
    }

    #[inline]
    pub(crate) fn discount_by(&mut self, factor: f64) {
        self.discount = self.discount.times(factor);
    }

    #[inline]
    pub(crate) fn is_closed(&self) -> bool {
        self.discount.is_zero()
    }

    #[inline]
    pub(crate) fn scaled_discount(&self, factor: f64) -> f64 {
        self.discount.scaled(factor)
    }

    // Join two contiguous blocks without rounding the second reward at their boundary.
    #[cfg(any(feature = "rl", test))]
    #[inline]
    pub(crate) fn then(self, tail: Self) -> Self {
        Self {
            reward: self.join(tail.reward),
            discount: self.discount.then(tail.discount),
        }
    }

    /// Join this prefix to a path already evaluated from the other end. Keep both rounding corrections until the caller asks for a value.
    #[inline]
    pub fn join(self, suffix: Continuation<R>) -> Continuation<R> {
        if self.is_closed() {
            self.reward
        } else {
            self.reward.plus(self.discount.apply(suffix))
        }
    }

    /// Read a path as one edge, as in [`Backup::then`].
    #[inline]
    pub fn edge(self) -> Backup<R> {
        Backup {
            reward: self.reward.value(),
            discount: self.scaled_discount(1.),
        }
    }

    /// Include a final payoff before rounding the reward.
    #[inline]
    pub fn apply(self, value: R) -> R {
        self.join(Continuation::new(value)).value()
    }
}

#[cfg(test)]
mod _tests {
    use super::*;
    use crate::utility::GeneralSum;

    #[test]
    fn a_leaf_rounds_once_and_carries_the_residual_to_its_parent() {
        let half = 2f64.powi(-53);
        let tiny = f64::from_bits(1);
        for sign in [1., -1.] {
            // The exact product is just above half an ulp at 1. Rounding
            // the product and then its correction would leave a tie.
            let edge = Backup {
                reward: sign,
                discount: 1f64.next_down(),
            };
            let child = sign * half.next_up();
            let total = Continuation::new(child).prepend(edge);
            assert_eq!(total.value(), sign * 1f64.next_up());
            let cancel = Backup {
                reward: -total.value(),
                discount: 1.,
            };
            assert_eq!(total.prepend(cancel).value(), sign * (-half).next_up());

            // 1.5 units rounds to two. The residual half-unit cannot
            // itself be represented, even in the correction word.
            let edge = Backup {
                reward: sign * tiny,
                discount: 0.5,
            };
            let total = Continuation::new(sign * tiny).prepend(edge);
            assert_eq!(total.value(), sign * 2. * tiny);
            assert_eq!(total.low, 0.);
        }
    }

    #[test]
    fn a_finite_leaf_keeps_its_correction_at_the_overflow_boundary() {
        let m = f64::MAX;
        let gap = m - m.next_down();
        // Either the error transform's second subtraction or the
        // initial reward-minus-value subtraction would overflow.
        for (r, discount, high, low) in [
            (1.5 * gap, 1. - f64::EPSILON, m, (f64::EPSILON - 0.5) * gap),
            (-1.5 * gap, 1., m.next_down(), -0.5 * gap),
        ] {
            let edge = Backup {
                reward: GeneralSum([r, -r]),
                discount,
            };
            let total = Continuation::new(GeneralSum([m, -m])).prepend(edge);
            assert_eq!(total.value(), GeneralSum([high, -high]));
            assert_eq!(total.low, GeneralSum([low, -low]));
        }
    }

    #[test]
    fn backup_keeps_the_correction_at_a_join_and_rejects_an_overflowing_suffix() {
        let m = 2f64.powi(54);
        let edge = |reward| Backup {
            reward,
            discount: 1.,
        };
        let path = [edge(-m), edge(m)];
        let mut scores = Vec::new();
        let leaf = Continuation::new(1.);
        let result = leaf.back_up(path.into_iter().enumerate(), |i, x| scores.push((i, x)));
        assert_eq!(scores, [(1, m), (0, 1.)]);
        let suffix = leaf.back_up(std::iter::once(((), edge(m))), |(), _| {});
        assert_eq!(suffix.map(|tail| tail.prepend(edge(-m))), result);
        let invalid = [
            Backup {
                reward: 1.,
                discount: 0.,
            },
            edge(f64::MAX),
            edge(f64::MAX),
        ];
        scores.clear();
        assert!(
            leaf.back_up(invalid.into_iter().enumerate(), |i, x| scores.push((i, x)))
                .is_none()
        );
        assert_eq!(scores, [(2, f64::MAX)]);
        assert!(
            Continuation::new(f64::NAN)
                .back_up(std::iter::empty(), |(), _| {})
                .is_none()
        );
    }

    #[test]
    fn a_discount_preserves_cancellation_between_the_two_product_terms() {
        let e = f64::EPSILON;
        let suffix = Continuation::new(1. + e).plus(Continuation::new(e / 3.));
        let edge = Backup {
            reward: -(0.75 + e),
            discount: 0.75,
        };
        assert_eq!(suffix.prepend(edge).value(), -2f64.powi(-108));
    }

    #[test]
    fn forward_and_backward_folds_agree_across_terminal_cuts() {
        let m = 2f64.powi(54);
        let steps = [
            Backup {
                reward: GeneralSum([m, -m]),
                discount: 0.5,
            },
            Backup {
                reward: GeneralSum([1., 2.]),
                discount: 0.5,
            },
            Backup {
                reward: GeneralSum([-4. * m, 4. * m]),
                discount: 0.,
            },
            Backup {
                reward: GeneralSum([4., 8.]),
                discount: 1.,
            },
        ];
        let end = GeneralSum([1., -1.]);
        let mut prefix = Prefix::default();
        for (i, &edge) in steps.iter().enumerate() {
            assert_eq!(prefix.edge().discount, [1., 0.5, 0.25, 0.][i]);
            let rest = steps[i..]
                .iter()
                .rev()
                .fold(Continuation::new(end), |v, &e| v.prepend(e));
            // A rounded suffix need not retain its low terms. Joining both pairs keeps the entire path.
            assert_eq!(prefix.join(rest).value(), GeneralSum([0.5, 1.]));
            prefix = prefix.append(edge);
        }
        assert_eq!(prefix.edge().discount, 0.);
        assert_eq!(
            prefix.apply(GeneralSum([f64::NAN; 2])),
            GeneralSum([0.5, 1.])
        );
    }
}

#[test]
fn recovery_preserves_small_values_in_other_coordinates() {
    use super::GeneralSum;
    let v = (3. * 2f64.powi(51) + 1.) * 2f64.powi(971);
    let r = (7. * 2f64.powi(50) - 3.) * 2f64.powi(970);
    let tiny = f64::from_bits(1);
    let next = Continuation::new(GeneralSum([v, -v, 0.]));
    let edge = Backup {
        reward: GeneralSum([r, -r, tiny]),
        discount: 0.75,
    };
    assert_eq!(
        next.prepend(edge).value(),
        GeneralSum([f64::MAX, -f64::MAX, tiny])
    );
}
