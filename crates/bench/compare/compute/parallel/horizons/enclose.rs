//! Check delivered binary probabilities and values without solving the chain again.

use crate::serial::{Decision, Row};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Certificate {
    /// Upper bound on the maximum absolute error of the delivered values over all times and states.
    pub value: f64,
    /// Upper bound on the maximum absolute return difference between the exact and deployed policies.
    pub execution: f64,
    /// Upper bound on the maximum absolute error of the stored action score differences.
    pub gap: f64,
    /// Every delivered probability is within the real tolerance 1 / 100000.
    pub probability: bool,
    /// Number of state decisions without a proof of the saved greedy action.
    pub uncertain: usize,
}

#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}

fn up(x: f64) -> Option<f64> {
    let bound = x.next_up();
    (x.is_finite() && bound.is_finite()).then_some(bound)
}

impl Interval {
    // Callers validate all scalar inputs before forming singletons.
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    fn cover(low: f64, high: f64) -> Option<Self> {
        let lo = low.next_down();
        let hi = up(high)?;
        (low.is_finite() && lo.is_finite() && lo <= hi).then_some(Self { lo, hi })
    }

    fn difference(a: f64, b: f64) -> Option<Self> {
        if a == b {
            Some(Self::point(0.))
        } else {
            Self::cover(a - b, a - b)
        }
    }

    fn negative(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    fn add(self, b: Self) -> Option<Self> {
        Self::cover(self.lo + b.lo, self.hi + b.hi)
    }

    fn subtract(self, b: Self) -> Option<Self> {
        Self::cover(self.lo - b.hi, self.hi - b.lo)
    }

    fn times(self, b: Self) -> Option<Self> {
        let [a, b, c, d] = [
            self.lo * b.lo,
            self.lo * b.hi,
            self.hi * b.lo,
            self.hi * b.hi,
        ];
        Self::cover(a.min(b).min(c.min(d)), a.max(b).max(c.max(d)))
    }

    fn scale(self, nonnegative: f64) -> Option<Self> {
        Self::cover(self.lo * nonnegative, self.hi * nonnegative)
    }

    fn divide(self, b: Self) -> Option<Self> {
        if b.lo <= 0. {
            return None;
        }
        let lo = self.lo / if self.lo < 0. { b.lo } else { b.hi };
        let hi = self.hi / if self.hi < 0. { b.hi } else { b.lo };
        Self::cover(lo, hi)
    }

    fn magnitude(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}

fn calibrated(row: Row, x: f64, gap: Interval) -> Option<bool> {
    // Move both test points inward. Outside the unit interval the corresponding inequality is automatic.
    let radius = (1.0_f64 / 100_000.).next_down();
    let lo = (x - radius).next_up();
    let hi = (x + radius).next_down();
    let mut ok = true;
    for (lower, y) in [(true, lo), (false, hi)] {
        if (lower && y <= 0.) || (!lower && y >= 1.) {
            continue;
        }
        let lhs = Interval::difference(y, row.p)?.scale(row.penalty)?;
        let rhs = Interval::difference(1., y)?.scale(y)?.times(gap)?;
        ok &= if lower {
            lhs.hi <= rhs.lo
        } else {
            lhs.lo >= rhs.hi
        };
    }
    Some(ok)
}

fn valid(row: Row, d: Decision) -> bool {
    row.p > 0.
        && row.p < 1.
        && row.penalty > 0.
        && row.penalty.is_finite()
        && row.reward.into_iter().all(f64::is_finite)
        && row.next.into_iter().all(|q| (0.0..=1.0).contains(&q))
        && d.probability > 0.
        && d.probability < 1.
        && d.value.is_finite()
        && d.gap.is_finite()
        && d.greedy <= 1
}

fn inspect(rows: &[[Row; 2]], terminal: [f64; 2], out: &[[Decision; 2]]) -> Option<Certificate> {
    if rows.is_empty() || rows.len() != out.len() || !terminal.into_iter().all(f64::is_finite) {
        return None;
    }
    let mut result = Certificate {
        value: 0.,
        execution: 0.,
        gap: 0.,
        probability: true,
        uncertain: 0,
    };
    let mut next = terminal;
    let mut k = 0.;
    for (model, decisions) in rows.iter().zip(out).rev() {
        let diff = Interval::difference(next[1], next[0])?;
        let future = Interval::cover(diff.lo - k, diff.hi + k)?;
        let mut errors = [[Interval::point(0.); 2]; 2];
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for s in 0..2 {
            let row = model[s];
            let d = decisions[s];
            if !valid(row, d) {
                return None;
            }
            let x = d.probability;
            let gain = Interval::difference(x, row.p)?.scale(row.penalty)?;
            // Subtract the common offset first. Invert the raw posterior using the exact complement 1 - x.
            let base = Interval::difference(d.value, next[0])?;
            let adjustment = [
                gain.negative().divide(Interval::difference(1., x)?)?,
                gain.divide(Interval::point(x))?,
            ];
            for (a, change) in adjustment.into_iter().enumerate() {
                let e = base
                    .subtract(Interval::point(row.reward[a]))?
                    .subtract(diff.scale(row.next[a])?)?
                    .add(change)?;
                errors[s][a] = e;
                low = low.min(e.lo);
                high = high.max(e.hi);
            }

            let tied = row.reward[0] == row.reward[1] && row.next[0] == row.next[1];
            let gap = if tied {
                Interval::point(0.)
            } else {
                let change = Interval::difference(row.next[1], row.next[0])?;
                Interval::difference(row.reward[1], row.reward[0])?.add(change.times(future)?)?
            };
            let aligned = if tied {
                d.greedy == 0 && d.gap == 0.
            } else if d.greedy == 1 {
                gap.lo > 0. && d.gap > 0.
            } else {
                gap.hi < 0. && d.gap < 0.
            };
            result.uncertain += usize::from(!aligned);
            result.gap = result
                .gap
                .max(gap.subtract(Interval::point(d.gap))?.magnitude());
            result.probability &= calibrated(row, x, gap)?;
        }

        result.value = up(result.value + low.abs().max(high.abs()))?;
        result.execution = up(result.execution + up(high - low)?)?;
        let mut bound = 0_f64;
        for a in 0..2 {
            for b in 0..2 {
                let e = errors[1][a].subtract(errors[0][b])?.magnitude();
                let q = Interval::difference(model[1].next[a], model[0].next[b])?.magnitude();
                bound = bound.max(up(q.mul_add(k, e))?);
            }
        }
        k = bound;
        next = decisions.map(|d| d.value);
    }
    Some(result)
}

/// Any invalid input or unbounded arithmetic result invalidates the entire certificate.
pub fn certify(rows: &[[Row; 2]], terminal: [f64; 2], out: &[[Decision; 2]]) -> Certificate {
    inspect(rows, terminal, out).unwrap_or(Certificate {
        value: f64::INFINITY,
        execution: f64::INFINITY,
        gap: f64::INFINITY,
        probability: false,
        uncertain: (2 * rows.len().max(out.len())).max(1),
    })
}
