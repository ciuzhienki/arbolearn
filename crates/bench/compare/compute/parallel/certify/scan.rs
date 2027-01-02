//! Two rounds of blocked suffix operations with checked outward rounding.

use crate::serial::{Decision, Row};
#[path = "bound.rs"]
mod bound;
use Interval as I;
pub use bound::Interval;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Error {
    Shape,
    Domain,
    Range,
}
type Result<T> = std::result::Result<T, Error>;

#[derive(Copy, Clone, Debug)]
pub struct State {
    pub j: I,
    pub z: I,
    pub v: I,
    pub w: I,
    /// Signed V minus J. A negative upper endpoint indicates higher deployed return.
    pub signed: I,
    /// W minus J for optimal control without a penalty.
    pub regret: I,
    pub gap: I,
    pub value_error: f64,
    pub gap_error: f64,
    pub greedy: bool,
    pub probability: bool,
}

#[derive(Debug)]
pub struct Certificate {
    pub states: Vec<[State; 2]>,
    pub value: f64,
    pub execution: f64,
    pub gap: f64,
    pub probability: bool,
    pub uncertain: usize,
}

#[derive(Clone, Copy)]
struct Map {
    r: [I; 2],
    q: [I; 2],
}
type Pair = [Map; 2];
const ID: Pair = [Map {
    r: [I::ZERO; 2],
    q: [I::ZERO, I::ONE],
}; 2];

fn join(early: Pair, late: Pair) -> Result<Pair> {
    let mut c = ID;
    for k in 0..2 {
        let [a, b] = late[k].r;
        let [p, q] = late[k].q;
        for s in 0..2 {
            let w = early[k].q[s];
            c[k].r[s] = early[k].r[s].plus(w.mix(a, b)?)?;
            c[k].q[s] = w.mix(p, q)?;
        }
    }
    Ok(c)
}

fn exclusive(maps: &[Pair]) -> Result<Vec<Pair>> {
    if maps.len() == 1 {
        return Ok(vec![ID]);
    }
    let mut pairs = Vec::with_capacity(maps.len().div_ceil(2));
    for m in maps.chunks(2) {
        pairs.push(if m.len() == 1 {
            m[0]
        } else {
            join(m[0], m[1])?
        });
    }
    let tails = exclusive(&pairs)?;
    let mut out = Vec::with_capacity(maps.len());
    for (chunk, tail) in maps.chunks(2).zip(tails) {
        if chunk.len() == 2 {
            out.push(join(chunk[1], tail)?);
        }
        out.push(tail);
    }
    Ok(out)
}

// Exact maps associate, but interval bounds depend on the grouping. Keep it fixed.
fn suffix(mut maps: Vec<Pair>, width: usize) -> Result<Vec<Pair>> {
    let mut whole = Vec::with_capacity(maps.len().div_ceil(width));
    for block in maps.chunks(width) {
        whole.push(block[1..].iter().copied().try_fold(block[0], join)?);
    }
    let tails = exclusive(&whole)?;
    for (block, mut end) in maps.chunks_mut(width).zip(tails) {
        for layer in block.iter_mut().rev() {
            end = join(*layer, end)?;
            *layer = end;
        }
    }
    Ok(maps)
}

#[derive(Copy, Clone)]
struct Local {
    beta: I,
    d: I,
    mu: I,
    eta: I,
}

fn local(row: Row, d: Decision) -> Result<Local> {
    let a = row.p;
    let x = d.probability;
    if !(a > 0.
        && a < 1.
        && row.penalty > 0.
        && row.penalty.is_finite()
        && row.reward.into_iter().all(f64::is_finite)
        && row.next.into_iter().all(|q| (0.0..=1.0).contains(&q))
        && (0.0..=1.0).contains(&x)
        && d.value.is_finite()
        && d.gap.is_finite()
        && d.greedy <= 1)
    {
        return Err(Error::Domain);
    }
    let comp = I::diff(1., a)?;
    let beta = I::point(a).times(comp)?.restrict(0., 0.25)?;
    let square = I::diff(x, a)?.square()?;
    let den = beta.plus(square)?;
    if den.lo <= 0. {
        return Err(Error::Range);
    }
    let (mu, eta) = if x == a {
        (I::point(a), I::ZERO)
    } else if x == 0. {
        (I::ZERO, I::point(a))
    } else if x == 1. {
        (I::ONE, comp)
    } else {
        (
            comp.times(I::point(x).square()?)?
                .over(den)?
                .restrict(0., 1.)?,
            square.over(den)?.restrict(0., 1.)?,
        )
    };
    Ok(Local {
        beta,
        d: den,
        mu,
        eta,
    })
}

fn costs(row: Row, d: Decision, params: Local, future: [f64; 2]) -> Result<[(I, I); 2]> {
    // Center all absolute rewards on the delivered values before the first scan.
    let diff = [I::diff(future[0], d.value)?, I::diff(future[1], d.value)?];
    let [p, q] = row.next.map(I::point);
    let [r, s] = row.reward.map(I::point);
    let a = r.plus(p.mix(diff[0], diff[1])?)?;
    let b = s.plus(q.mix(diff[0], diff[1])?)?;
    let x = I::point(d.probability);
    let prior = I::point(row.penalty).times(params.eta)?;
    Ok([
        (x.mix(a, b)?, x.mix(p, q)?),
        (params.mu.mix(a, b)?.minus(prior)?, params.mu.mix(p, q)?),
    ])
}

fn gap(row: Row, reference: [f64; 2], delta: [I; 2]) -> Result<I> {
    let r = I::diff(row.reward[1], row.reward[0])?;
    let p = I::diff(row.next[1], row.next[0])?;
    if p == I::ZERO {
        return Ok(r);
    }
    let d = I::diff(reference[1], reference[0])?.plus(delta[1].minus(delta[0])?)?;
    r.plus(p.times(d)?)
}

fn regret(g: I, p: I) -> Result<I> {
    let left = p.times(g)?.neg();
    let right = I::ONE.minus(p)?.times(g)?;
    left.max(right).restrict(0., f64::MAX)
}

// Bound the positive solution of t(t + |a|) = w. If the denominator has no positive lower bound, keep the previous upper bound.
fn remainder(a: I, w: I, mut hi: f64) -> Result<I> {
    if w.hi == 0. || hi == 0. {
        return Ok(I::ZERO);
    }
    let b = a.abs();
    let lower = |high: f64| -> Result<f64> {
        let den = b.plus(I::point(high))?.hi;
        if den <= 0. {
            return Err(Error::Range);
        }
        let quotient = w.lo / den;
        if !quotient.is_finite() {
            return Err(Error::Range);
        }
        Ok(quotient.next_down().max(0.))
    };
    let lo = lower(hi)?;
    let den = b.plus(I::point(lo))?.lo;
    if den > 0. {
        hi = hi.min((w.hi / den).next_up());
    }
    I::checked(lower(hi)?, hi)
}

fn defect(row: Row, x: f64, p: Local, g: I) -> Result<I> {
    let scale = I::point(row.penalty.max(g.abs().hi));
    let g = g.over(scale)?.restrict(-1., 1.)?;
    let price = I::point(row.penalty).over(scale)?.restrict(0., 1.)?;
    let cost = p.eta.times(price)?;
    let a =
        p.mu.plus(p.mu)?
            .minus(I::ONE)?
            .times(g)?
            .plus(price)?
            .minus(cost.plus(cost)?)?;
    let var = I::point(x).times(I::diff(1., x)?)?;
    let c = var
        .times(g)?
        .minus(price.times(I::diff(x, row.p)?)?)?
        .over(p.d)?
        .abs();
    let w = p.beta.times(c)?.times(c)?.restrict(0., f64::MAX)?;
    let h = I::ZERO.max(a.neg());
    let cap = regret(g, p.mu)?.plus(cost)?.minus(h)?.hi;
    if cap < 0. {
        return Err(Error::Range);
    }
    let t = remainder(a, w, cap.min((c.hi * 0.5).next_up()))?;
    h.plus(t)?.times(scale)?.restrict(0., f64::MAX)
}

fn calibrated(row: Row, x: f64, g: I) -> Result<bool> {
    let eps = (1.0_f64 / 100_000.).next_down();
    let mut ok = true;
    for (lower, y) in [(true, (x - eps).next_up()), (false, (x + eps).next_down())] {
        if (lower && y <= 0.) || (!lower && y >= 1.) {
            continue;
        }
        let lhs = I::diff(y, row.p)?.times(I::point(row.penalty))?;
        let rhs = I::point(y).times(I::diff(1., y)?)?.times(g)?;
        ok &= if lower {
            lhs.hi <= rhs.lo
        } else {
            lhs.lo >= rhs.hi
        };
    }
    Ok(ok)
}

fn aligned(row: Row, d: Decision, g: I) -> bool {
    if row.reward[0] == row.reward[1] && row.next[0] == row.next[1] {
        d.gap == 0. && d.greedy == 0
    } else if d.greedy == 1 {
        g.lo > 0. && d.gap > 0.
    } else {
        g.hi < 0. && d.gap < 0.
    }
}

fn next(out: &[[Decision; 2]], terminal: [f64; 2], i: usize) -> [f64; 2] {
    out.get(i + 1).map_or(terminal, |d| d.map(|x| x.value))
}

fn later(scan: &[Pair], i: usize, channel: usize) -> [I; 2] {
    scan.get(i + 1).map_or([I::ZERO; 2], |p| p[channel].r)
}

#[derive(Clone, Copy)]
struct Totals {
    value: f64,
    execution: f64,
    gap: f64,
    probability: bool,
    uncertain: usize,
}

impl Totals {
    fn one(s: &State) -> Self {
        Self {
            value: s.value_error,
            execution: s.signed.abs().hi,
            gap: s.gap_error,
            probability: s.probability,
            uncertain: usize::from(!s.greedy),
        }
    }

    fn combine(self, other: Self) -> Self {
        Self {
            value: self.value.max(other.value),
            execution: self.execution.max(other.execution),
            gap: self.gap.max(other.gap),
            probability: self.probability && other.probability,
            uncertain: self.uncertain + other.uncertain,
        }
    }
}

fn reduce(s: &[[State; 2]]) -> Totals {
    if s.len() == 1 {
        return Totals::one(&s[0][0]).combine(Totals::one(&s[0][1]));
    }
    let (left, right) = s.split_at(s.len() / 2);
    reduce(left).combine(reduce(right))
}

/// Produce an enclosure or reject the request. The caller must still test each requested tolerance.
pub fn audit(
    rows: &[[Row; 2]],
    terminal: [f64; 2],
    out: &[[Decision; 2]],
    width: usize,
) -> Result<Certificate> {
    let n = rows.len();
    if n == 0 || n != out.len() || width == 0 {
        return Err(Error::Shape);
    }
    if !terminal.into_iter().all(f64::is_finite) {
        return Err(Error::Domain);
    }

    let mut params = Vec::with_capacity(n);
    for i in 0..n {
        params.push([local(rows[i][0], out[i][0])?, local(rows[i][1], out[i][1])?]);
    }
    let mut fixed = vec![ID; n];
    for i in 0..n {
        let future = next(out, terminal, i);
        for s in 0..2 {
            let lines = costs(rows[i][s], out[i][s], params[i][s], future)?;
            for (c, (r, q)) in lines.into_iter().enumerate() {
                fixed[i][c].r[s] = r;
                fixed[i][c].q[s] = q;
            }
        }
    }
    let fixed = suffix(fixed, width)?;
    let mut error = vec![ID; n];
    for i in 0..n {
        let future = next(out, terminal, i);
        for s in 0..2 {
            let m = rows[i][s];
            let x = out[i][s].probability;
            let range = I::checked(m.next[0].min(m.next[1]), m.next[0].max(m.next[1]))?;
            let g = gap(m, future, later(&fixed, i, 1))?;
            let b = defect(m, x, params[i][s], g)?;
            let r = regret(gap(m, future, later(&fixed, i, 0))?, I::point(x))?;
            for (c, cost) in [b, r].into_iter().enumerate() {
                error[i][c].r[s] = cost;
                error[i][c].q[s] = range;
            }
        }
    }
    drop(params);
    let error = suffix(error, width)?;
    let mut states = Vec::with_capacity(n);
    for i in 0..n {
        let reference = next(out, terminal, i);
        let [a, b] = later(&fixed, i, 1);
        let [c, e] = later(&error, i, 0);
        let delta = [a.plus(c)?, b.plus(e)?];
        let state = |s: usize| -> Result<State> {
            let row = rows[i][s];
            let d = out[i][s];
            let j = fixed[i][0].r[s];
            let z = fixed[i][1].r[s];
            let v = z.plus(error[i][0].r[s])?;
            let loss = v.minus(j)?;
            let u = I::point(d.value);
            let regret = error[i][1].r[s].restrict(0., f64::MAX)?;
            let g = gap(row, reference, delta)?;
            Ok(State {
                j: j.plus(u)?,
                z: z.plus(u)?,
                v: v.plus(u)?,
                w: j.plus(regret)?.plus(u)?,
                signed: loss,
                regret,
                gap: g,
                value_error: v.abs().hi,
                gap_error: g.minus(I::point(d.gap))?.abs().hi,
                greedy: aligned(row, d, g),
                probability: calibrated(row, d.probability, g)?,
            })
        };
        states.push([state(0)?, state(1)?]);
    }
    let total = reduce(&states);
    Ok(Certificate {
        states,
        value: total.value,
        execution: total.execution,
        gap: total.gap,
        probability: total.probability,
        uncertain: total.uncertain,
    })
}

#[cfg(test)]
mod checks {
    use super::*;

    #[test]
    fn keep_the_cap_without_a_positive_lower_bound() {
        // With zero lower coefficient and a lower endpoint rounded down to zero, the upper division must be skipped.
        let w = I::checked(0., 0.25).unwrap();
        assert_eq!(remainder(I::ZERO, w, 0.5), I::checked(0., 0.5));
        // An inconsistent proposed cap exercises the defensive overflow check directly.
        assert_eq!(
            remainder(I::ZERO, I::ONE, f64::from_bits(1)),
            Err(Error::Range)
        );
    }
}
