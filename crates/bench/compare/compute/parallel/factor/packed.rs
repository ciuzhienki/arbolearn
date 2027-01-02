//! One immutable finite graph and four serial decision rules.
//! Usage: packed < graph.txt

use std::{fmt::Display, io, str::FromStr};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Rule {
    Prior,
    Max,
    Forward,
    Reverse,
}

impl Rule {
    pub const ALL: [Self; 4] = [Self::Prior, Self::Max, Self::Forward, Self::Reverse];

    pub fn name(self) -> &'static str {
        match self {
            Self::Prior => "prior",
            Self::Max => "max",
            Self::Forward => "forward",
            Self::Reverse => "reverse",
        }
    }
}

pub struct Graph {
    levels: Vec<usize>,
    prediction: Vec<f64>,
    mix: Vec<f64>,
    penalty: Vec<f64>,
    actions: Vec<usize>,
    prior: Vec<f64>,
    log_prior: Vec<f64>,
    outcomes: Vec<usize>,
    weight: Vec<f64>,
    reward: Vec<f64>,
    discount: Vec<f64>,
    next: Vec<usize>,
}

#[derive(Debug, PartialEq)]
pub struct Output {
    pub values: Vec<f64>,
    pub q: Vec<f64>,
    pub policy: Vec<f64>,
    pub best: Vec<isize>,
    pub mode: Vec<isize>,
}

// Keep the small terms when opposite payoffs nearly cancel.
#[derive(Default)]
struct Sum {
    total: f64,
    tail: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let next = self.total + x;
        self.tail += if x.abs() > self.total.abs() {
            (x - next) + self.total
        } else {
            (self.total - next) + x
        };
        self.total = next;
    }

    fn get(self) -> f64 {
        self.total + self.tail
    }
}

fn normalize(row: &mut [f64], positive: bool) -> Result<(), String> {
    let mut sum = Sum::default();
    for &x in row.iter() {
        sum.add(x);
    }
    let mass = sum.get();
    if !mass.is_finite() || mass <= 0. {
        return Err("invalid total mass".into());
    }
    for x in row {
        *x /= mass;
        if positive && *x == 0. {
            return Err("positive mass disappeared".into());
        }
    }
    Ok(())
}

const UNIT: f64 = f64::MIN_POSITIVE.recip();

fn weights(row: &mut [f64], mut logs: Option<&mut [f64]>) -> Result<(), String> {
    let mut peak: f64 = 0.;
    for &x in row.iter() {
        if !x.is_finite() || x <= 0. {
            return Err("weights must be finite and positive".into());
        }
        peak = peak.max(x);
    }
    let mut mass = Sum::default();
    for &x in row.iter() {
        mass.add(x / peak);
    }
    let total = mass.get();
    for (i, x) in row.iter_mut().enumerate() {
        let norm = (*x / peak) / total;
        if norm < f64::MIN_POSITIVE {
            // Keep the mantissa until the final division. A rounded subnormal prior can reverse a posterior decision.
            let scaled = if *x <= 1. {
                (*x * UNIT) / peak
            } else {
                *x / (peak / UNIT)
            } / total;
            *x = scaled / UNIT;
            if *x == 0. {
                return Err("positive mass disappeared".into());
            }
            if let Some(logs) = logs.as_deref_mut() {
                logs[i] = if scaled == *x * UNIT {
                    x.ln()
                } else {
                    scaled.ln() - UNIT.ln()
                };
            }
        } else {
            *x = norm;
            if let Some(logs) = logs.as_deref_mut() {
                logs[i] = norm.ln();
            }
        }
    }
    Ok(())
}

fn expectation(weights: &[f64], values: impl Iterator<Item = f64>) -> Result<f64, String> {
    let mut terms = weights.iter().copied().zip(values);
    let Some((p, first)) = terms.next() else {
        return Err("empty support".into());
    };
    let mut sum = Sum::default();
    let mut constant = true;
    sum.add(p * first);
    for (w, x) in terms {
        constant &= x == first;
        sum.add(w * x);
    }
    let value = if constant { first } else { sum.get() };
    if !value.is_finite() {
        return Err("nonfinite expected return".into());
    }
    Ok(value)
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}

// Reverse KL has probabilities proportional to p / (z + gap).
// Solve sum p * (1 - z - gap) / (z + gap) = 0 without subtracting two rounded unit masses.
fn reverse<const WIDE: bool>(
    prior: &[f64],
    logs: &[f64],
    gap: &mut [f64],
    q: &[f64],
    top: f64,
    t: f64,
) -> Result<(), String> {
    // A small winning prior can make `z` smaller than the normal range even for a large final probability.
    let unit = if WIDE { UNIT } else { 1. };
    let mass_in_units = |i: usize, p: f64| {
        if WIDE && p.is_subnormal() && logs[i] != p.ln() {
            (logs[i] + UNIT.ln()).exp()
        } else {
            p * unit
        }
    };
    // Scale before dividing when the gap itself would lose significant digits.
    let scaled = |i: usize, g: f64| {
        if WIDE && g < f64::MIN_POSITIVE {
            ((top - q[i]) * unit) / t
        } else {
            unit * g
        }
    };
    let mut lo = 0_f64;
    let mut hi = unit;
    for (i, (&p, &g)) in prior.iter().zip(gap.iter()).enumerate() {
        if g <= 1. {
            lo = lo.max(mass_in_units(i, p) - scaled(i, g));
        }
    }
    // The root is at least max(p - gap) in real arithmetic. Halve for prior rounding.
    lo *= 0.5;
    let mut z = lo;
    let mut newton = 8;
    loop {
        let mut residual = Sum::default();
        let mut slope = Sum::default();
        let u = z / unit;
        for (i, (&p, &g)) in prior.iter().zip(gap.iter()).enumerate() {
            let diff = (1. - u.max(g)) - u.min(g);
            if g.is_infinite() {
                // At this scale adding p divided by g to the negative residual would round back to -p.
                residual.add(-p);
            } else if g > 1. {
                let d = u + g;
                residual.add(p * (diff / d));
                slope.add((p / d) * (u / d));
            } else {
                let d = z + scaled(i, g);
                let mass = mass_in_units(i, p) / d;
                residual.add(mass * diff);
                slope.add(mass * (z / d));
            }
        }
        let f = residual.get();
        let slope = slope.get();
        if f.abs() <= f64::EPSILON * slope {
            break;
        }
        if f > 0. {
            lo = z;
        } else {
            hi = z;
        }
        let width = hi.to_bits() - lo.to_bits();
        if width <= 1 {
            break;
        }
        // Use Newton first. Bisection on the bits of positive values also covers the smallest numbers.
        if newton > 0 && f > 0. && slope > 0. {
            newton -= 1;
            let next = z + (z / slope) * f;
            if next == z {
                break;
            }
            if lo < next && next < hi {
                z = next;
                continue;
            }
        }
        z = f64::from_bits(lo.to_bits() + width / 2);
    }
    for (i, (&p, g)) in prior.iter().zip(gap.iter_mut()).enumerate() {
        *g = if g.is_infinite() {
            // Recover small representable probabilities without forming the overflowing ratio.
            let d = top - q[i];
            let inverse = if d.is_finite() {
                t / d
            } else {
                (t * 0.5) / (top * 0.5 - q[i] * 0.5)
            };
            p * inverse
        } else if WIDE && *g <= 1. {
            mass_in_units(i, p) / (z + scaled(i, *g))
        } else if WIDE && p.is_subnormal() {
            (mass_in_units(i, p) / (z / unit + *g)) / unit
        } else {
            p / (z / unit + *g)
        };
    }
    normalize(gap, true)
}

fn improve(
    rule: Rule,
    q: &[f64],
    p: &[f64],
    log_p: &[f64],
    t: f64,
    pi: &mut [f64],
) -> Result<(isize, isize), String> {
    let best = argmax(q);
    if rule == Rule::Max {
        pi.fill(0.);
        pi[best] = 1.;
    } else if rule == Rule::Prior || q.iter().all(|&x| x == q[best]) {
        pi.copy_from_slice(p);
    } else {
        for (slot, &x) in pi.iter_mut().zip(q) {
            let delta = q[best] - x;
            *slot = if delta.is_finite() {
                delta / t
            } else {
                // Opposite extremes can have a finite gap in units of t.
                (0.5 * q[best] - 0.5 * x) / (0.5 * t)
            };
        }
        if rule == Rule::Forward {
            let mut peak = f64::NEG_INFINITY;
            for (x, &log) in pi.iter_mut().zip(log_p) {
                *x = log - *x;
                peak = peak.max(*x);
            }
            for x in pi.iter_mut() {
                *x = (*x - peak).exp();
            }
            normalize(pi, false)?;
        } else if p[best] < 2. * f64::MIN_POSITIVE || p.iter().any(|x| x.is_subnormal()) {
            reverse::<true>(p, log_p, pi, q, q[best], t)?;
        } else {
            reverse::<false>(p, log_p, pi, q, q[best], t)?;
        }
    }
    Ok((best as isize, argmax(pi) as isize))
}

impl Graph {
    pub fn new(
        levels: &[usize],
        states: &[(f64, f64, f64, usize)],
        actions: &[(f64, usize)],
        outcomes: &[(f64, f64, f64, usize)],
    ) -> Result<Self, String> {
        fn valid(ends: &[usize], size: usize, empty: bool) -> bool {
            ends.first() == Some(&0)
                && ends.last() == Some(&size)
                && ends
                    .windows(2)
                    .all(|v| v[0] < v[1] || (empty && v[0] == v[1]))
        }
        let a: Vec<_> = std::iter::once(0)
            .chain(states.iter().map(|row| row.3))
            .collect();
        let e: Vec<_> = std::iter::once(0)
            .chain(actions.iter().map(|row| row.1))
            .collect();
        if states.is_empty()
            || !valid(levels, states.len(), false)
            || !valid(&a, actions.len(), true)
            || !valid(&e, outcomes.len(), false)
        {
            return Err("invalid levels or cumulative endpoints".into());
        }
        let mut prior: Vec<_> = actions.iter().map(|row| row.0).collect();
        let mut log_prior = vec![0.; prior.len()];
        let mut weight: Vec<_> = outcomes.iter().map(|row| row.0).collect();
        for level in levels.windows(2) {
            for s in level[0]..level[1] {
                let (v, m, t, _) = states[s];
                if !v.is_finite() || !(0.0..=1.0).contains(&m) || !t.is_finite() || t <= 0. {
                    return Err(format!("invalid state {s}"));
                }
                let row = a[s]..a[s + 1];
                if row.is_empty() {
                    if m != 1. {
                        return Err(format!("leaf {s} must retain its prediction"));
                    }
                    continue;
                }
                weights(&mut prior[row.clone()], Some(&mut log_prior[row.clone()]))?;
                for i in row {
                    let block = e[i]..e[i + 1];
                    weights(&mut weight[block.clone()], None)?;
                    for &(_, r, d, j) in &outcomes[block] {
                        if !r.is_finite()
                            || !(-1.0..=1.0).contains(&d)
                            || j < level[1]
                            || j >= states.len()
                            || (d == 0. && a[j] != a[j + 1])
                        {
                            return Err(format!("invalid outcome of action {i}"));
                        }
                    }
                }
            }
        }
        Ok(Self {
            levels: levels.to_vec(),
            prediction: states.iter().map(|row| row.0).collect(),
            mix: states.iter().map(|row| row.1).collect(),
            penalty: states.iter().map(|row| row.2).collect(),
            actions: a,
            outcomes: e,
            log_prior,
            prior,
            weight,
            reward: outcomes.iter().map(|row| row.1).collect(),
            discount: outcomes.iter().map(|row| row.2).collect(),
            next: outcomes.iter().map(|row| row.3).collect(),
        })
    }

    pub fn output(&self) -> Output {
        let s = self.prediction.len();
        let a = self.prior.len();
        Output {
            values: vec![0.; s],
            q: vec![0.; a],
            policy: vec![0.; a],
            best: vec![-1; s],
            mode: vec![-1; s],
        }
    }

    pub(crate) fn action(&self, i: usize, values: &[f64]) -> Result<f64, String> {
        let edges = self.outcomes[i]..self.outcomes[i + 1];
        let single = |e: usize| self.reward[e] + self.discount[e] * values[self.next[e]];
        if edges.len() == 1 {
            let x = single(edges.start);
            return if x.is_finite() {
                Ok(x)
            } else {
                Err("nonfinite return".into())
            };
        }
        let weights = &self.weight[edges.clone()];
        let uniform = weights.iter().all(|&w| w == weights[0]);
        let mut sum = Sum::default();
        for e in edges.clone() {
            let w = if uniform { 1. } else { self.weight[e] };
            // Separate the two terms so that cancellation across outcomes can recover a small continuation.
            sum.add(w * self.reward[e]);
            sum.add(w * (self.discount[e] * values[self.next[e]]));
        }
        let value = if uniform {
            sum.get() / edges.len() as f64
        } else {
            sum.get()
        };
        if value.is_finite() {
            return Ok(value);
        }
        // Summing an unscaled uniform row can overflow even when its mean is representable.
        expectation(weights, edges.map(single))
    }

    pub fn solve(&self, rule: Rule) -> Result<Output, String> {
        let mut out = self.output();
        self.solve_into(rule, &mut out)?;
        Ok(out)
    }

    pub fn solve_into(&self, rule: Rule, out: &mut Output) -> Result<(), String> {
        let Output {
            values,
            q,
            policy,
            best,
            mode,
        } = out;
        let n = self.prediction.len();
        let k = self.prior.len();
        if values.len() != n
            || best.len() != n
            || mode.len() != n
            || q.len() != k
            || policy.len() != k
        {
            return Err("workspace dimensions do not match graph".into());
        }
        for level in self.levels.windows(2).rev() {
            for s in level[0]..level[1] {
                let row = self.actions[s]..self.actions[s + 1];
                let v = self.prediction[s];
                if row.is_empty() {
                    values[s] = v;
                    best[s] = -1;
                    mode[s] = -1;
                    continue;
                }
                for i in row.clone() {
                    q[i] = self.action(i, values)?;
                }
                let r = &q[row.clone()];
                let pi = &mut policy[row.clone()];
                (best[s], mode[s]) = improve(
                    rule,
                    r,
                    &self.prior[row.clone()],
                    &self.log_prior[row],
                    self.penalty[s],
                    pi,
                )?;
                let x = expectation(pi, r.iter().copied())?;
                let m = self.mix[s];
                values[s] = if v == x { v } else { m * v + (1. - m) * x };
                if !values[s].is_finite() {
                    return Err(format!("state {s} overflow"));
                }
            }
        }
        Ok(())
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        fn num<T: FromStr>(word: &str) -> Result<T, String> {
            word.parse().map_err(|_| "invalid number".to_owned())
        }
        fn row<'a, const N: usize>(
            lines: &mut std::str::Lines<'a>,
        ) -> Result<[&'a str; N], String> {
            let mut words = lines.next().ok_or("missing row")?.split_ascii_whitespace();
            let mut out = [""; N];
            for v in &mut out {
                *v = words.next().ok_or("short row")?;
            }
            if words.next().is_some() {
                return Err("long row".into());
            }
            Ok(out)
        }
        let mut lines = text.lines();
        let [l, n, a, e] = row(&mut lines)?.map(num::<usize>);
        let (l, n, a, e) = (l?, n?, a?, e?);
        let levels = lines
            .next()
            .ok_or("missing levels")?
            .split_ascii_whitespace()
            .map(num::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        if levels.len().checked_sub(1) != Some(l)
            || n.checked_add(a).and_then(|x| x.checked_add(e)) != Some(lines.clone().count())
        {
            return Err("inconsistent dimensions".into());
        }
        let mut states = Vec::with_capacity(n);
        let mut actions = Vec::with_capacity(a);
        let mut outcomes = Vec::with_capacity(e);
        for _ in 0..n {
            let [v, m, t, end] = row(&mut lines)?;
            states.push((num(v)?, num(m)?, num(t)?, num(end)?));
        }
        for _ in 0..a {
            let [p, end] = row(&mut lines)?;
            actions.push((num(p)?, num(end)?));
        }
        for _ in 0..e {
            let [w, r, d, j] = row(&mut lines)?;
            outcomes.push((num(w)?, num(r)?, num(d)?, num(j)?));
        }
        Self::new(&levels, &states, &actions, &outcomes)
    }
}

#[allow(dead_code)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use io::Write;
    fn line(out: &mut impl Write, xs: &[impl Display]) -> io::Result<()> {
        for (i, x) in xs.iter().enumerate() {
            if i > 0 {
                write!(out, " ")?;
            }
            write!(out, "{x}")?;
        }
        writeln!(out)
    }
    let names: Vec<_> = std::env::args_os().skip(1).collect();
    let selection = match names.as_slice() {
        [] => None,
        [name] => Some(
            Rule::ALL
                .into_iter()
                .find(|r| name == r.name())
                .ok_or("unknown rule")?,
        ),
        _ => return Err("usage: packed [prior|max|forward|reverse] < graph.txt".into()),
    };
    let graph = Graph::parse(&io::read_to_string(io::stdin().lock())?)?;
    let results: Vec<_> = Rule::ALL
        .into_iter()
        .filter(|r| selection.is_none_or(|only| *r == only))
        .map(|rule| graph.solve(rule).map(|out| (rule, out)))
        .collect::<Result<_, _>>()?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (rule, result) in results {
        writeln!(out, "{}", rule.name())?;
        line(&mut out, &result.values)?;
        line(&mut out, &result.q)?;
        line(&mut out, &result.policy)?;
        line(&mut out, &result.best)?;
        line(&mut out, &result.mode)?;
    }
    Ok(out.flush()?)
}
