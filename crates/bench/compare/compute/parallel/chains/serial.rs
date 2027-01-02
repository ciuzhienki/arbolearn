//! Reverse-KL control with two states and actions. Propagate the raw payoff.

#[derive(Debug, Copy, Clone)]
#[repr(C)]
pub struct Row {
    /// Prior mass of action 1. Both actions must have positive mass.
    pub p: f64,
    pub penalty: f64,
    pub reward: [f64; 2],
    /// Probability of successor state 1 under each action.
    pub next: [f64; 2],
}

#[derive(Debug, Copy, Clone, Default, PartialEq)]
#[repr(C)]
pub struct Decision {
    /// Policy mass of action 1.
    pub probability: f64,
    pub value: f64,
    /// Q[1] - Q[0]. The greedy action is 1 exactly when this is positive.
    pub gap: f64,
    pub greedy: u8,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Error {
    Shape,
    Domain,
    Range,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Arithmetic {
    Prepared,
    Scaled,
    RepeatedScaled,
}

// Adjacent states have adjacent coefficients. Two state solves fit in a
// packed f64 operation without gathering fields out of separate row records.
#[derive(Copy, Clone)]
#[repr(C, align(32))]
struct Layer {
    p: [f64; 2],
    price: [f64; 2],
    reward_gap: [f64; 2],
    transition_gap: [f64; 2],
    center: [f64; 2],
    radius2: [f64; 2],
    r: f64,
    a: f64,
    dr: f64,
    da: f64,
}

pub struct Chain<'a> {
    input: &'a [[Row; 2]],
    fast: Vec<Layer>,
    span: f64,
}

// Conservative dispatch range for the unscaled binary64 discriminant.
// It is not an accuracy certificate. The separate oracle checks rounding.
const LIMIT: f64 = 16_777_216.0;
const MIN_PRIOR: f64 = 1.0 / 1_048_576.0;
const RELATIVE_FLOOR: f64 = 1.0 / 68_719_476_736.0; // 2^-36

impl Row {
    fn validate(self) -> Result<(), Error> {
        if self.p > 0.0
            && self.p < 1.0
            && self.penalty > 0.0
            && self.penalty.is_finite()
            && self.reward.iter().all(|x| x.is_finite())
            && self.next.iter().all(|x| (0.0..=1.0).contains(x))
        {
            Ok(())
        } else {
            Err(Error::Domain)
        }
    }

    fn fits(self) -> bool {
        (MIN_PRIOR..=1.0 - MIN_PRIOR).contains(&self.p)
            && (1.0 / LIMIT..=256.0).contains(&self.penalty)
            && self.reward.iter().all(|v| v.abs() <= LIMIT)
    }
}

impl<'a> Chain<'a> {
    pub fn new(input: &'a [[Row; 2]]) -> Result<Self, Error> {
        if input.is_empty() {
            return Err(Error::Shape);
        }
        let mut available = true;
        let mut span = 0.;
        for pair in input {
            for row in pair {
                row.validate()?;
                available &= row.fits();
            }
            let [[a, b], [c, d]] = pair.map(|row| row.reward);
            span += a.max(b).max(c).max(d) - a.min(b).min(c).min(d);
        }
        let fast = if available && span <= LIMIT {
            input
                .iter()
                .map(|&pair| Layer {
                    p: pair.map(|u| u.p),
                    price: pair.map(|u| u.penalty),
                    reward_gap: pair.map(|u| u.reward[1] - u.reward[0]),
                    transition_gap: pair.map(|u| u.next[1] - u.next[0]),
                    center: pair.map(|u| u.penalty * (2. * u.p - 1.)),
                    radius2: pair.map(|u| 4. * u.penalty * u.penalty * u.p * (1. - u.p)),
                    r: pair[0].reward[0],
                    a: pair[0].next[0],
                    dr: pair[1].reward[0] - pair[0].reward[0],
                    da: pair[1].next[0] - pair[0].next[0],
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self { input, fast, span })
    }

    /// Output has no terminal row. Discard the destination on any error.
    pub fn solve(
        &self,
        terminal: [f64; 2],
        out: &mut [[Decision; 2]],
    ) -> Result<Arithmetic, Error> {
        let (c, x) = start(terminal, out.len(), self.input.len())?;
        if self.fast.is_empty() || x.abs() + self.span > LIMIT || c.abs() > LIMIT {
            self.scaled(c, x, out)?;
            Ok(Arithmetic::Scaled)
        } else if self.prepared(c, x, out)? {
            Ok(Arithmetic::Prepared)
        } else {
            // The fast path detects a potentially lost relative update.
            // Report its cost separately instead of concealing the second pass.
            self.scaled(c, x, out)?;
            Ok(Arithmetic::RepeatedScaled)
        }
    }

    /// Always run the scaled recurrence, for numerical comparisons.
    pub fn solve_scaled(&self, terminal: [f64; 2], out: &mut [[Decision; 2]]) -> Result<(), Error> {
        let (c, x) = start(terminal, out.len(), self.input.len())?;
        self.scaled(c, x, out)
    }

    fn prepared(&self, mut c: f64, mut x: f64, out: &mut [[Decision; 2]]) -> Result<bool, Error> {
        let mut ill = false;
        for (data, target) in self.fast.iter().zip(out).rev() {
            let left = data.local(0, x);
            let right = data.local(1, x);
            ill |= left.cancels(data.price[0], data.reward_gap[0])
                | right.cancels(data.price[1], data.reward_gap[1]);
            // The common offset is never an input to the next difference.
            let correction = right.shift - left.shift;
            let delta = data.da.mul_add(x, data.dr) + correction;
            let base = (c + data.r) + data.a.mul_add(x, left.shift);
            let other = base + delta;
            // A rounded coefficient or payoff may hide a small strict decision.
            ill |= (delta.abs() < RELATIVE_FLOOR * (data.dr.abs() + correction.abs()))
                | (base.abs() < RELATIVE_FLOOR * (c.abs() + data.r.abs() + left.shift.abs()))
                | (other.abs() < RELATIVE_FLOOR * base.abs());
            *target = [left.finish(base), right.finish(other)];
            if !base.is_finite() || !other.is_finite() {
                return Err(Error::Range);
            }
            c = base;
            x = delta;
        }
        Ok(!ill)
    }

    fn scaled(&self, c: f64, mut x: f64, out: &mut [[Decision; 2]]) -> Result<(), Error> {
        let mut offset = Offset(c, 0.);
        for (pair, target) in self.input.iter().zip(out).rev() {
            let (left, i) = stable(pair[0], x)?;
            let (right, j) = stable(pair[1], x)?;
            let delta = Offset::difference(
                [pair[0].reward[i], pair[1].reward[j]],
                [pair[0].next[i], pair[1].next[j]],
                x,
            )
            .add(right.shift)
            .add(-left.shift)
            .0;
            let base = offset
                .add(pair[0].reward[i])
                .product(pair[0].next[i], x)
                .add(left.shift);
            let other = offset
                .add(pair[1].reward[j])
                .product(pair[1].next[j], x)
                .add(right.shift);
            if !delta.is_finite() || !base.0.is_finite() || !other.0.is_finite() {
                return Err(Error::Range);
            }
            *target = [left.finish(base.0), right.finish(other.0)];
            offset = base;
            x = delta;
        }
        Ok(())
    }
}

// Compensate cancellation in the scaled path, including a common payoff
// whose low part can become visible after a much later opposing reward.
#[derive(Clone, Copy)]
struct Offset(f64, f64);

impl Offset {
    fn sum(x: f64, y: f64) -> Self {
        let total = x + y;
        let part = total - x;
        Self(total, (x - (total - part)) + (y - part))
    }

    fn add(self, term: f64) -> Self {
        let Self(main, low) = Self::sum(self.0, term);
        Self::sum(main, self.1 + low)
    }

    fn product(self, weight: f64, x: f64) -> Self {
        let v = weight * x;
        self.add(v).add(weight.mul_add(x, -v))
    }

    fn difference(reward: [f64; 2], next: [f64; 2], x: f64) -> Self {
        let Self(da, tail) = Self::sum(next[1], -next[0]);
        Self::sum(reward[1], -reward[0])
            .product(da, x)
            .product(tail, x)
    }
}

fn start(terminal: [f64; 2], actual: usize, expected: usize) -> Result<(f64, f64), Error> {
    if actual != expected {
        return Err(Error::Shape);
    }
    if !terminal.iter().all(|x| x.is_finite()) {
        return Err(Error::Domain);
    }
    let delta = terminal[1] - terminal[0];
    if !delta.is_finite() {
        return Err(Error::Range);
    }
    Ok((terminal[0], delta))
}

#[derive(Copy, Clone)]
struct Local {
    gap: f64,
    probability: f64,
    shift: f64,
}

impl Local {
    #[inline(always)]
    fn cancels(self, price: f64, immediate_gap: f64) -> bool {
        (self.probability > 1.)
            | (self.probability < 0.)
            | (self.gap.abs() < RELATIVE_FLOOR * immediate_gap.abs())
            | ((self.gap != 0.) & (self.shift.abs() < RELATIVE_FLOOR * (self.gap.abs() + price)))
    }

    #[inline(always)]
    fn finish(self, value: f64) -> Decision {
        Decision {
            probability: self.probability,
            value,
            gap: self.gap,
            greedy: u8::from(self.gap > 0.),
        }
    }
}

impl Layer {
    // F - Q0 = (g - lambda + d)/2. Only the delivered probability needs a
    // division. At a tie force the exact identity independently of d's rounding.
    #[inline(always)]
    fn local(self, i: usize, x: f64) -> Local {
        let g = self.transition_gap[i].mul_add(x, self.reward_gap[i]);
        let center = g + self.center[i];
        let d = center.mul_add(center, self.radius2[i]).sqrt();
        let high = g - self.price[i];
        let shift = 0.5 * (d + high);
        let (numerator, denominator) = if high > 0. {
            (shift, g)
        } else {
            (2. * self.price[i] * self.p[i], d - high)
        };
        let probability = if g == 0. {
            self.p[i]
        } else {
            numerator / denominator
        };
        Local {
            gap: g,
            probability,
            shift: if g == 0. { 0. } else { shift },
        }
    }
}

// Scale before products. Carry the smaller correction relative to the
// posterior's heavier action. This remains meaningful even when a returned
// probability rounds to 0 or 1. A tie always uses action zero as its anchor.
fn stable(row: Row, x: f64) -> Result<(Local, usize), Error> {
    let g = Offset::difference(row.reward, row.next, x).0;
    if !g.is_finite() {
        return Err(Error::Range);
    }
    if g == 0. {
        return Ok((
            Local {
                gap: g,
                probability: row.p,
                shift: 0.,
            },
            0,
        ));
    }
    let higher = usize::from(g > 0.);
    let (p, q) = if higher == 1 {
        (row.p, 1. - row.p)
    } else {
        (1. - row.p, row.p)
    };
    let gap = g.abs();
    let price = row.penalty;
    let scale = gap.max(price);
    let a = gap / scale;
    let b = price / scale;
    let h = (gap - price) / scale;
    let d = h.hypot(2. * p.sqrt() * (a * b).sqrt());
    let win = if gap <= price {
        2. * p / (d - h)
    } else {
        0.5 * (d + h)
    };
    let ratio = 2. / (a + b + d);
    let probability = if higher == 1 { win } else { b * ratio * q };
    if !probability.is_finite() || probability < 0. || probability > 1. + 4. * f64::EPSILON {
        return Err(Error::Range);
    }
    let (anchor, shift) = if win >= 0.5 {
        (higher, -(gap.min(price) * ratio) * q)
    } else {
        (1 - higher, gap * win)
    };
    Ok((
        Local {
            gap: g,
            probability: probability.min(1.),
            shift,
        },
        anchor,
    ))
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[path = "four.rs"]
pub mod four;
