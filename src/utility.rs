//! Scalar and vector rewards in fixed player coordinates, shared by interaction and planning.

use std::fmt::Debug;

mod _continuation;
mod _interval;
pub use _continuation::{Continuation, Prefix};

#[cfg(any(feature = "learning", feature = "search", test))]
#[inline]
pub(crate) fn finite<U: Utility>(value: U) -> bool {
    (0..U::PLAYERS).all(|p| value.of(p).is_finite())
}

/// The index of a player, from zero.
pub type Player = u8;

/// A vector of utilities in the coordinates of the players, not of the player to move.
///
/// The search averages utilities, so the type supports scaling and addition; a decision node of player `p` reads coordinate `p`.
pub trait Utility: Copy + Debug + PartialEq {
    /// The number of players, the coordinates that [`Utility::of`] reads.
    const PLAYERS: Player;
    /// The zero vector.
    fn zero() -> Self;
    /// The utility of player `p`.
    fn of(&self, p: Player) -> f64;
    /// The vector whose coordinate `p` is `f(p)`. A type that stores fewer coordinates than it has players, as [`ZeroSum`] stores one, reads only those it stores; the search calls it with coordinates that already respect [`Utility::fixed_sum`].
    fn from_coordinates(f: impl Fn(Player) -> f64) -> Self;
    /// The sum of the coordinates when the type itself fixes it, as [`ZeroSum`] fixes zero; `None`, the default, for a type that does not. A game whose utilities sum to a constant without the type fixing it declares the sum with `Game::constant_sum`.
    fn fixed_sum() -> Option<f64> {
        None
    }
    /// Read independent predictions in player order. When the utility
    /// type fixes a sum, project all predictions onto that hyperplane
    /// before discarding redundant coordinates. `predict` must return the
    /// same finite score each time it is asked for a player.
    ///
    /// ```
    /// use arbolearn::utility::{Utility, ZeroSum, GeneralSum};
    /// let score = |p| if p == 0 { 3. } else { -1. };
    /// assert_eq!(ZeroSum::from_estimates(score), ZeroSum(2.));
    /// assert_eq!(GeneralSum::<2>::from_estimates(score), GeneralSum([3., -1.]));
    /// ```
    fn from_estimates(predict: impl Fn(Player) -> f64) -> Self {
        let shift = Self::fixed_sum().map_or(0., |sum| {
            let n = f64::from(Self::PLAYERS);
            sum / n - (0..Self::PLAYERS).map(|p| predict(p) / n).sum::<f64>()
        });
        Self::from_coordinates(|p| predict(p) + shift)
    }
    /// `self + weight * other`.
    #[must_use]
    fn plus_scaled(self, other: Self, weight: f64) -> Self;
    /// `self * weight`.
    #[must_use]
    fn scaled(self, weight: f64) -> Self;
}

/// One action under a target policy, in the original reward units. All three quantities must come from the same snapshot. At a search root the target is the improved policy, even when the caller plays a different action.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActionEstimate<U = f64> {
    /// Expected value under the target policy.
    pub value: U,
    /// Value of the specified action.
    pub q: U,
    /// Probability of this action under the target policy.
    pub probability: f64,
}

impl<U: Utility> ActionEstimate<U> {
    /// A cutoff with a state value and no further recorded action.
    pub fn bootstrap(value: U) -> Self {
        Self {
            value,
            q: U::zero(),
            probability: 0.,
        }
    }
}

/// An edge, or a path collapsed to one edge, in fixed player coordinates.
///
/// A search backs up a child value with the same operation as a temporal-difference target.
/// The discount includes every factor that applies to this edge. Algorithms validate their inputs before use. These arithmetic operations assume finite rewards and discounts in `[0, 1]`.
///
/// ```
/// use arbolearn::utility::Backup;
/// let first = Backup { reward: 2.0, discount: 0.5 };
/// let second = Backup { reward: -1.0, discount: 0.25 };
/// let path = first.then(second);
/// assert_eq!(path.apply(4.0), first.apply(second.apply(4.0)));
/// assert_eq!(path.apply(4.0), 2.0);
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Backup<U> {
    pub reward: U,
    pub discount: f64,
}

impl<U: Utility> Backup<U> {
    // Validate the raw transition before termination, time limits or
    // a zero agent discount can hide a malformed task discount. Leave
    // successor validation to the caller. Some samplers never evaluate
    // a successor after a zero-discount edge.
    #[cfg(any(feature = "rl", feature = "search"))]
    #[inline]
    pub(crate) fn check_edge<E>(self, invalid_discount: E, invalid_reward: E) -> Result<(), E> {
        self.check_edge_range(invalid_discount, invalid_reward)
            .map(|_| ())
    }

    /// The empty path. A terminal edge instead has zero discount.
    pub fn identity() -> Self {
        Self {
            reward: U::zero(),
            discount: 1.0,
        }
    }

    /// Choose a reward so that applying this backup to `estimate` yields `target` up to rounding. A later prediction contributes only its discounted change from `estimate`. For example, use the known mean of a chance node as the target for every outcome.
    ///
    /// ```
    /// use arbolearn::utility::Backup;
    /// let edge = Backup::from_target(2., 10., 0.5);
    /// assert_eq!(edge.apply(10.), 2.);
    /// assert_eq!(edge.apply(16.), 5.);
    /// ```
    #[inline]
    pub fn from_target(target: U, estimate: U, discount: f64) -> Self {
        let reward = if discount == 0. {
            target
        } else {
            U::from_coordinates(|p| {
                let (v, q) = (target.of(p), estimate.of(p));
                if v == q {
                    (1. - discount) * v
                } else {
                    (-discount).mul_add(q, v)
                }
            })
        };
        Self { reward, discount }
    }

    /// Continue through a branch with [`Self::from_target`]. This gives `r + d (target + weight (child - estimate))`. Compose before rounding an overflowing difference when the incoming discount or reward can still bring the result into range.
    ///
    /// ```
    /// use arbolearn::utility::Backup;
    /// let step = Backup { reward: 0., discount: 0.25 };
    /// let edge = step.then_target(f64::MAX, -f64::MAX, 1.);
    /// assert_eq!(edge.reward, f64::MAX / 2.);
    /// ```
    #[inline]
    pub fn then_target(self, target: U, estimate: U, weight: f64) -> Self {
        if self.discount == 0. {
            return self;
        }
        let correction = Self::from_target(target, estimate, weight);
        let mut edge = self.then(correction);
        // A rounded correction can erase the residual when it cancels
        // the incoming reward. Keep the ordinary path for additive rewards.
        let refine = |p| {
            let result = edge.reward.of(p);
            !result.is_finite() || result.abs() < self.reward.of(p).abs()
        };
        if weight != 0. && (0..U::PLAYERS).any(refine) {
            edge.reward = U::from_coordinates(|p| {
                if !refine(p) {
                    return edge.reward.of(p);
                }
                let (r, d) = (self.reward.of(p), self.discount);
                let (v, q) = (target.of(p), estimate.of(p));
                Continuation::intercept(
                    Backup {
                        reward: r,
                        discount: d,
                    },
                    v,
                    q,
                    weight,
                )
                .value()
            });
        }
        edge
    }

    /// Return `reward + discount * child` with one rounding per coordinate.
    /// A zero discount drops the child, including a missing terminal estimate.
    /// Use [`Backup::enclose`] for outward rounding of proof bounds.
    ///
    /// A separate multiply and add can turn a small loss into a tie.
    ///
    /// ```
    /// use arbolearn::utility::Backup;
    /// let eps = f64::EPSILON;
    /// let edge = Backup { reward: -1., discount: 1. - eps };
    /// assert_eq!(edge.apply(1. + eps), -(eps * eps));
    /// assert_eq!(edge.then(Backup { reward: 1. + eps, discount: 0. }).reward, -(eps * eps));
    /// ```
    #[inline]
    pub fn apply(self, child: U) -> U {
        if self.discount == 0.0 {
            self.reward
        } else {
            U::from_coordinates(|p| self.discount.mul_add(child.of(p), self.reward.of(p)))
        }
    }

    /// Express this backup relative to fixed potentials at both ends. Apply the result to `child - next` to obtain the original return minus `current`. Closed edges ignore `next`. Use a zero potential for an actual terminal and include any potential at a time limit in the bootstrap.
    ///
    /// ```
    /// use arbolearn::utility::Backup;
    /// let edge = Backup { reward: 2., discount: 0.5 };
    /// let (current, next) = (7., 3.);
    /// assert_eq!(edge.shaped(current, next).apply(9. - next), edge.apply(9.) - current);
    /// ```
    #[inline]
    pub fn shaped(self, current: U, next: U) -> Self {
        Self {
            reward: self.td_error(current, next),
            ..self
        }
    }

    /// One temporal-difference error, `reward + discount * next - current`.
    /// Both estimates use the same player order as this edge. A zero
    /// discount ignores the successor, including an unavailable terminal
    /// prediction. This is the reward of [`Self::shaped`].
    ///
    /// ```
    /// use arbolearn::utility::Backup;
    /// let edge = Backup { reward: 2., discount: 0.5 };
    /// assert_eq!(edge.td_error(7., 3.), -3.5);
    /// ```
    #[inline]
    pub fn td_error(self, current: U, next: U) -> U {
        let discount = self.discount;
        if discount == 0. {
            return self.reward.plus_scaled(current, -1.);
        }
        U::from_coordinates(|p| {
            let (r, v, child) = (self.reward.of(p), current.of(p), next.of(p));
            // FastTwoSum subtracts the larger magnitude first when
            // recovering the rounding error. Subtracting r unconditionally
            // can overflow even for a finite r - v near f64::MAX.
            let swap = r.abs() < v.abs();
            let large = std::hint::select_unpredictable(swap, -v, r);
            let small = std::hint::select_unpredictable(swap, r, -v);
            let high = large + small;
            let low = small - (high - large);
            // If the sum overflows, cancel the larger term against the child.
            let finite = high.is_finite();
            let start = std::hint::select_unpredictable(finite, high, large);
            let end = std::hint::select_unpredictable(finite, low, small);
            discount.mul_add(child, start) + end
        })
    }

    /// Append the next edge in chronological order. Composition is associative up to rounding.
    #[inline]
    pub fn then(self, next: Self) -> Self {
        Self {
            reward: self.apply(next.reward),
            discount: self.discount * next.discount,
        }
    }
}

/// A scalar reward or value for single-agent control.
impl Utility for f64 {
    const PLAYERS: Player = 1;

    fn zero() -> Self {
        0.0
    }

    fn of(&self, p: Player) -> f64 {
        if p == 0 { *self } else { 0.0 }
    }

    fn from_coordinates(f: impl Fn(Player) -> f64) -> Self {
        f(0)
    }

    fn plus_scaled(self, other: Self, weight: f64) -> Self {
        self + weight * other
    }

    fn scaled(self, weight: f64) -> Self {
        self * weight
    }
}

/// The utility of two players whose utilities sum to zero, stored as the utility of player 0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZeroSum(pub f64);

impl Utility for ZeroSum {
    const PLAYERS: Player = 2;

    fn zero() -> Self {
        Self(0.0)
    }

    fn of(&self, p: Player) -> f64 {
        if p == 0 { self.0 } else { -self.0 }
    }

    fn from_coordinates(f: impl Fn(Player) -> f64) -> Self {
        Self(f(0))
    }

    fn fixed_sum() -> Option<f64> {
        Some(0.0)
    }

    fn plus_scaled(self, other: Self, weight: f64) -> Self {
        Self(self.0 + weight * other.0)
    }

    fn scaled(self, weight: f64) -> Self {
        Self(self.0 * weight)
    }
}

/// The utilities of `N` players with any sum, one coordinate each. The number of players must be in `1..=255` to fit a nonzero [`Player`] count.
///
/// ```compile_fail,E0080
/// use arbolearn::utility::{GeneralSum, Utility};
/// const COUNT: u8 = GeneralSum::<256>::PLAYERS;
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeneralSum<const N: usize>(pub [f64; N]);

impl<const N: usize> Utility for GeneralSum<N> {
    #[allow(clippy::cast_possible_truncation)]
    const PLAYERS: Player = {
        assert!(
            N > 0 && N <= Player::MAX as usize,
            "expected 1 to 255 players"
        );
        N as Player
    };

    fn zero() -> Self {
        Self([0.0; N])
    }

    fn of(&self, p: Player) -> f64 {
        self.0.get(usize::from(p)).copied().unwrap_or(0.0)
    }

    fn from_coordinates(f: impl Fn(Player) -> f64) -> Self {
        #[allow(clippy::cast_possible_truncation)]
        Self(std::array::from_fn(|p| f(p as Player)))
    }

    fn plus_scaled(self, other: Self, weight: f64) -> Self {
        let mut sum = self.0;
        for (s, o) in sum.iter_mut().zip(other.0) {
            *s += weight * o;
        }
        Self(sum)
    }

    fn scaled(self, weight: f64) -> Self {
        Self(self.0.map(|x| x * weight))
    }
}

// The same forward-view interpolation applies to a sampled path and to a
// policy evaluated on all visited children of a decision. Callers validate
// the weight once per trajectory or tree.
#[cfg(any(feature = "learning", feature = "search"))]
#[inline]
pub(crate) fn interpolate<R: Utility>(estimate: R, later: R, weight: f64) -> R {
    if weight == 0. {
        return estimate;
    }
    if weight == 1. {
        return later;
    }
    R::from_coordinates(|p| {
        let (a, b) = (estimate.of(p), later.of(p));
        // Start at the more heavily weighted endpoint. Near unit weight, adding a difference of order |a| back to a can erase the reward.
        let delta = b - a;
        if !delta.is_finite() {
            Continuation::new(b).weighted_parts(a, weight).value()
        } else if weight > 0.5 {
            (1. - weight).mul_add(a - b, b)
        } else {
            weight.mul_add(delta, a)
        }
    })
}

#[cfg(test)]
mod tests;
