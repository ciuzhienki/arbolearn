//! Closed finite binary64 intervals. Every caller checks scalar inputs first.

use super::{Error, Result};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

impl Interval {
    pub(super) const ZERO: Self = Self::point(0.);
    pub(super) const ONE: Self = Self::point(1.);

    pub(super) const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    pub(crate) fn checked(lo: f64, hi: f64) -> Result<Self> {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(Error::Range);
        }
        Ok(Self { lo, hi })
    }

    fn outward(lo: f64, hi: f64) -> Result<Self> {
        if !lo.is_finite() || !hi.is_finite() {
            return Err(Error::Range);
        }
        Self::checked(lo.next_down(), hi.next_up())
    }

    pub(super) fn restrict(self, lo: f64, hi: f64) -> Result<Self> {
        Self::checked(self.lo.max(lo), self.hi.min(hi))
    }

    pub(super) fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    pub(super) fn abs(self) -> Self {
        Self {
            lo: self.lo.max(-self.hi).max(0.),
            hi: self.hi.max(-self.lo),
        }
    }

    pub(crate) fn plus(self, other: Self) -> Result<Self> {
        if self == Self::ZERO {
            return Ok(other);
        }
        if other == Self::ZERO {
            return Ok(self);
        }
        if self.lo == self.hi && other.lo == other.hi && self.lo == -other.lo {
            return Ok(Self::ZERO);
        }
        Self::outward(self.lo + other.lo, self.hi + other.hi)
    }

    pub(super) fn minus(self, other: Self) -> Result<Self> {
        self.plus(other.neg())
    }

    pub(super) fn diff(a: f64, b: f64) -> Result<Self> {
        Self::point(a).minus(Self::point(b))
    }

    pub(crate) fn times(self, other: Self) -> Result<Self> {
        if self == Self::ZERO || other == Self::ZERO {
            return Ok(Self::ZERO);
        }
        if self == Self::ONE {
            return Ok(other);
        }
        if other == Self::ONE {
            return Ok(self);
        }
        let a = self.lo * other.lo;
        let b = self.lo * other.hi;
        let c = self.hi * other.lo;
        let d = self.hi * other.hi;
        Self::outward(a.min(b).min(c.min(d)), a.max(b).max(c.max(d)))
    }

    pub(crate) fn over(self, positive: Self) -> Result<Self> {
        if positive.lo <= 0. {
            return Err(Error::Range);
        }
        if self == Self::ZERO || positive == Self::ONE {
            return Ok(self);
        }
        let lo = self.lo
            / if self.lo < 0. {
                positive.lo
            } else {
                positive.hi
            };
        let hi = self.hi
            / if self.hi < 0. {
                positive.hi
            } else {
                positive.lo
            };
        Self::outward(lo, hi)
    }

    pub(super) fn square(self) -> Result<Self> {
        let m = self.abs();
        m.times(m)?.restrict(0., f64::MAX)
    }

    pub(super) fn max(self, other: Self) -> Self {
        Self {
            lo: self.lo.max(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    // Minimize or maximize over a single probability p. Both endpoints preserve a common value exactly.
    pub(crate) fn mix(self, a: Self, b: Self) -> Result<Self> {
        fn endpoint(p: f64, x: f64, y: f64, upper: bool) -> Result<f64> {
            if x == y || p == 0. {
                return Ok(x);
            }
            if p == 1. {
                return Ok(y);
            }
            let mid = (-p).mul_add(x, x);
            let mid = if upper {
                mid.next_up().min(x.max(0.))
            } else {
                mid.next_down().max(x.min(0.))
            };
            let z = p.mul_add(y, mid);
            if !z.is_finite() {
                return Err(Error::Range);
            }
            Ok(if upper {
                z.next_up().min(x.max(y))
            } else {
                z.next_down().max(x.min(y))
            })
        }
        if self.lo < 0. || self.hi > 1. {
            return Err(Error::Range);
        }
        let p = if a.lo <= b.lo { self.lo } else { self.hi };
        let q = if a.hi <= b.hi { self.hi } else { self.lo };
        Self::checked(
            endpoint(p, a.lo, b.lo, false)?,
            endpoint(q, a.hi, b.hi, true)?,
        )
    }
}
