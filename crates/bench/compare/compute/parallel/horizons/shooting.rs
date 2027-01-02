//! Numerical reference for block shooting in a finite two-state model.
//! Each scan level uses independent inputs. The reference executes them on one CPU.
use crate::serial::{Decision, Row};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Rule {
    Newton,
    Posterior,
    Midpoint,
    Jacobi,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Start {
    Zero,
    Terminal,
    Prior,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Work {
    pub pairs: usize,
    pub slope_rows: usize,
    pub derivatives: usize,
    pub products: usize,
    /// Block value and slope pairs, including the first block.
    pub tangents: usize,
    /// One predecessor subtraction and one correction addition per junction.
    pub corrections: usize,
    pub shifts: usize,
    pub prior_rows: usize,
    pub prior_compositions: usize,
    pub compositions: usize,
    pub applications: usize,
    pub offset_compositions: usize,
    pub offset_applications: usize,
    pub offset_additions: usize,
}

#[derive(Clone, Debug)]
pub struct Output {
    /// Final input at the right boundary of each block, including the exact terminal difference.
    pub input: Vec<f64>,
    /// Chronological decisions including the common payoff from later blocks.
    pub decisions: Vec<[Decision; 2]>,
    /// Local raw value difference at each time before adding a common offset.
    pub difference: Vec<f64>,
    /// Guessed minus delivered difference at a junction, zero everywhere else.
    pub residual: Vec<f64>,
    pub work: Work,
}

// Retain small differences and common offsets across cancelling rewards.
#[derive(Clone, Copy, Default)]
struct Sum(f64, f64);

impl Sum {
    fn two(a: f64, b: f64) -> Self {
        let s = a + b;
        let part = s - a;
        Self(s, (a - (s - part)) + (b - part))
    }

    fn add(self, y: f64) -> Self {
        let Self(major, low) = Self::two(self.0, y);
        Self::two(major, self.1 + low)
    }

    fn product(self, p: f64, x: f64) -> Self {
        let y = p * x;
        self.add(y).add(p.mul_add(x, -y))
    }

    fn finite(self) -> f64 {
        assert!(self.0.is_finite() && self.1.is_finite());
        self.0
    }
}

// (r1 + a1*x) - (r0 + a0*x), independent of the absolute value of state zero.
fn difference(r: [f64; 2], a: [f64; 2], x: f64) -> Sum {
    let Sum(hi, lo) = Sum::two(a[1], -a[0]);
    Sum::two(r[1], -r[0]).product(hi, x).product(lo, x)
}

trait Scan: Copy {
    type Value: Copy;
    fn compose(self, later: Self) -> Self;
    fn apply(self, end: Self::Value) -> Self::Value;
}

impl Scan for Sum {
    type Value = Self;
    fn compose(self, later: Self) -> Self {
        self.add(later.0).add(later.1)
    }
    fn apply(self, end: Self) -> Self {
        self.compose(end)
    }
}

#[derive(Clone, Copy)]
struct Line(f64, f64);

impl Scan for Line {
    type Value = f64;
    fn compose(self, later: Self) -> Self {
        Self(self.apply(later.0), self.1 * later.1)
    }
    fn apply(self, x: f64) -> f64 {
        let y = self.1.mul_add(x, self.0);
        assert!(y.is_finite());
        y
    }
}

// Exclusive right-to-left scan. Carry an unpaired final child unchanged.
// The top pair needs no further composition because only its input values matter.
fn suffix<T: Scan>(maps: &[T], terminal: T::Value) -> Vec<T::Value> {
    match maps {
        [] => unreachable!(),
        [_] => vec![terminal],
        [_, right] => vec![right.apply(terminal), terminal],
        _ => {
            let reduced: Vec<_> = maps
                .chunks(2)
                .map(|pair| {
                    if pair.len() == 2 {
                        pair[0].compose(pair[1])
                    } else {
                        pair[0]
                    }
                })
                .collect();
            let ends = suffix(&reduced, terminal);
            let mut out = vec![terminal; maps.len()];
            for ((dst, pair), end) in out.chunks_mut(2).zip(maps.chunks(2)).zip(ends) {
                if let [_, right] = pair {
                    dst[0] = right.apply(end);
                    dst[1] = end;
                } else {
                    dst[0] = end;
                }
            }
            out
        }
    }
}

fn transition(row: Row, weight: f64) -> f64 {
    (row.next[1] - row.next[0]).mul_add(weight, row.next[0])
}

fn prior(pair: &[Row; 2]) -> Line {
    let [left, right] = *pair;
    let mean = |row: Row| {
        let Sum(hi, lo) = Sum::two(row.reward[1], -row.reward[0]);
        Sum(row.reward[0], 0.).product(row.p, hi).product(row.p, lo)
    };
    let z = mean(left);
    Line(
        mean(right).add(-z.0).add(-z.1).finite(),
        transition(right, right.p) - transition(left, left.p),
    )
}

struct Local {
    decision: Decision,
    reward: f64,
    next: f64,
    correction: f64,
    slope: f64,
}

impl Local {
    fn payoff(&self, c: Sum, x: f64) -> Sum {
        c.add(self.reward)
            .product(self.next, x)
            .add(self.correction)
    }
}

// The scaled quadratic also gives the losing mass directly. Use the more
// probable action as the payoff anchor to retain a small nonzero correction.
fn local(row: Row, x: f64, rule: Rule) -> Local {
    let g = difference(row.reward, row.next, x).finite();
    let (one, weight, anchor, correction) = if g == 0. {
        (row.p, row.p, 0, 0.)
    } else {
        let hi = usize::from(g > 0.);
        let (p, q) = if hi == 1 {
            (row.p, 1. - row.p)
        } else {
            (1. - row.p, row.p)
        };
        let gap = g.abs();
        let price = row.penalty;
        let scale = gap.max(price);
        let a = gap / scale;
        let b = price / scale;
        let z = (gap - price) / scale;
        let d = z.hypot(2. * p.sqrt() * (a * b).sqrt());
        let win = if gap <= price {
            2. * p / (d - z)
        } else {
            0.5 * (d + z)
        };
        let ratio = 2. / (a + b + d);
        let lose = b * ratio * q;
        let one = if hi == 1 { win } else { lose };
        assert!((0.0..=1. + 4. * f64::EPSILON).contains(&one));
        let one = one.min(1.);
        // Differentiate the raw payoff. Normalize both squared masses over their priors.
        let weight = if rule == Rule::Newton {
            let u = win / p.sqrt();
            let v = lose / q.sqrt();
            let mass = if hi == 1 { u } else { v };
            (mass / u.hypot(v)).powi(2)
        } else {
            one
        };
        let (anchor, correction) = if win >= 0.5 {
            (hi, -(gap.min(price) * ratio) * q)
        } else {
            (1 - hi, gap * win)
        };
        (one, weight, anchor, correction)
    };
    let slope = match rule {
        Rule::Jacobi => 0.,
        Rule::Midpoint => transition(row, 0.5),
        _ => transition(row, weight),
    };
    Local {
        decision: Decision {
            probability: one,
            value: 0.,
            gap: g,
            greedy: u8::from(g > 0.),
        },
        reward: row.reward[anchor],
        next: row.next[anchor],
        correction,
        slope,
    }
}

fn step(pair: &[Row; 2], x: f64, rule: Rule) -> (Local, Local, f64) {
    let a = local(pair[0], x, rule);
    let b = local(pair[1], x, rule);
    let y = difference([a.reward, b.reward], [a.next, b.next], x)
        .add(b.correction)
        .add(-a.correction)
        .finite();
    (a, b, y)
}

fn update(block: &[[Row; 2]], end: f64, rule: Rule) -> Line {
    let mut x = end;
    let mut slope = None;
    for pair in block.iter().rev() {
        let (a, b, y) = step(pair, x, rule);
        if rule != Rule::Jacobi {
            let d = b.slope - a.slope;
            slope = Some(if let Some(s) = slope { d * s } else { d });
        }
        x = y;
    }
    Line(x, slope.unwrap_or(0.))
}

fn cost(h: usize, m: usize, k: usize, rule: Rule, start: Start) -> Work {
    assert!(k < usize::MAX / (2 * h), "work counts would overflow");
    let prior = usize::from(start == Start::Prior);
    let affine = if rule == Rule::Jacobi { 0 } else { k };
    let up = m.saturating_sub(2);
    let down = m - 1;
    Work {
        pairs: (k + 1) * h,
        slope_rows: 2 * h * affine,
        derivatives: if rule == Rule::Newton { 2 * h * k } else { 0 },
        products: (h - m) * affine,
        tangents: m * affine,
        corrections: down * affine,
        shifts: down * (k - affine),
        prior_rows: 2 * h * prior,
        prior_compositions: (h - m) * prior,
        compositions: up * (affine + prior),
        applications: down * (affine + prior),
        offset_compositions: up,
        offset_applications: down,
        offset_additions: 2 * h,
    }
}

/// Evaluate a fixed schedule on an immutable full-support model.
/// Rows can vary by time and state. The penalty and prior must be independent of the scores.
/// Panics on invalid shapes, invalid input domains or detected arithmetic overflow.
pub fn solve(
    rows: &[[Row; 2]],
    terminal: [f64; 2],
    stride: usize,
    rounds: usize,
    rule: Rule,
    start: Start,
) -> Output {
    let h = rows.len();
    assert!((1..=h).contains(&stride));
    let end = terminal[1] - terminal[0];
    assert!(end.is_finite());
    for row in rows.iter().flatten() {
        assert!(row.p > 0. && row.p < 1. && row.penalty > 0. && row.penalty.is_finite());
        assert!(row.reward.iter().all(|v| v.is_finite()));
        assert!(row.next.iter().all(|p| (0.0..=1.0).contains(p)));
    }
    let m = h.div_ceil(stride);
    let work = cost(h, m, rounds, rule, start);
    let mut input = match start {
        Start::Zero => vec![0.; m],
        Start::Terminal => vec![end; m],
        Start::Prior => {
            let maps: Vec<_> = rows
                .chunks(stride)
                .map(|block| {
                    block
                        .iter()
                        .rev()
                        .map(prior)
                        .reduce(|later, early| early.compose(later))
                        .unwrap()
                })
                .collect();
            suffix(&maps, end)
        }
    };
    input[m - 1] = end;
    for _ in 0..rounds {
        let mut maps: Vec<_> = rows
            .chunks(stride)
            .zip(&input)
            .map(|(block, &u)| update(block, u, rule))
            .collect();
        if rule == Rule::Jacobi {
            for (dst, line) in input.iter_mut().zip(&maps[1..]) {
                *dst = line.0;
            }
        } else {
            // Solve for changes at the junctions. Block zero has no predecessor.
            for (line, &old) in maps[1..].iter_mut().zip(&input) {
                line.0 -= old;
                assert!(line.0.is_finite());
            }
            let delta = suffix(&maps, 0.);
            for (u, correction) in input[..m - 1].iter_mut().zip(delta) {
                *u += correction;
                assert!(u.is_finite());
            }
        }
    }

    // Compute each block relative to zero, then sum the later common offsets.
    let mut decisions = vec![[Decision::default(); 2]; h];
    let mut low = vec![[0.; 2]; h];
    let mut difference = vec![0.; h];
    let mut residual = vec![0.; h];
    let mut origins = Vec::with_capacity(m);
    for (j, block) in rows.chunks(stride).enumerate() {
        let mut x = input[j];
        let mut c = Sum::default();
        for (i, pair) in block.iter().enumerate().rev() {
            let t = j * stride + i;
            let (left, right, y) = step(pair, x, Rule::Jacobi);
            let base = left.payoff(c, x);
            let other = right.payoff(c, x);
            decisions[t] = [
                Decision {
                    value: base.finite(),
                    ..left.decision
                },
                Decision {
                    value: other.finite(),
                    ..right.decision
                },
            ];
            low[t] = [base.1, other.1];
            difference[t] = y;
            c = base;
            x = y;
        }
        origins.push(c);
        if j > 0 {
            residual[j * stride] = input[j - 1] - x;
            assert!(residual[j * stride].is_finite());
        }
    }
    let offsets = suffix(&origins, Sum(terminal[0], 0.));
    for (t, pair) in decisions.iter_mut().enumerate() {
        for (s, d) in pair.iter_mut().enumerate() {
            d.value = Sum(d.value, low[t][s])
                .add(offsets[t / stride].0)
                .add(offsets[t / stride].1)
                .finite();
        }
    }
    Output {
        input,
        decisions,
        difference,
        residual,
        work,
    }
}
