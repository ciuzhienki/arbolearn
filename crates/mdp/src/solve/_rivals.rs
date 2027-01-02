//! Bound the increase in every competing score over one synchronous greedy sweep.

use super::{Error, Mdp, Row};
use std::ops::Range;

#[cfg(test)]
mod _tests;

// Keep the smallest interval containing all equal winners. The ceiling bounds all scores outside this interval on the upcoming sweep.
struct Bound {
    leaders: Range<usize>,
    ceiling: f64,
    successors: Range<usize>,
    reward: f64,
}

pub(super) struct Rivals {
    bounds: Vec<Bound>,
    radius: f64,
    margin: f64,
    floor: f64,
}

impl Rivals {
    pub(super) fn new(model: &Mdp, values: &[f64]) -> Option<Self> {
        // The saved action scores must repay both the winner scan and the update of the bound. In narrow or mostly forced models prefer the ordinary sweep.
        if model.actions() <= 3
            || model
                .rows
                .iter()
                .map(|row| row.legal.len().saturating_sub(1))
                .sum::<usize>()
                <= 2 * model.states()
        {
            return None;
        }
        let radius = values.iter().fold(f64::MIN_POSITIVE, |r, x| r.max(x.abs()));
        if radius > f64::MAX / 16. {
            return None;
        }
        let mut bounds = Vec::new();
        bounds.try_reserve_exact(model.states()).ok()?;
        let mut variable = false;
        let mut error = f64::EPSILON;
        for row in &*model.rows {
            let mut start = model.states();
            let mut end = 0;
            let mut reward = 0_f64;
            for &a in &row.legal {
                let law = row.actions.get(a)?;
                let mut mass = 0.;
                for edge in law {
                    mass += edge.probability;
                    reward = reward.max(edge.reward.abs());
                    start = start.min(edge.next);
                    end = end.max(edge.next + 1);
                    variable |= edge.discount != 1.;
                }
                if law.len() > 1 {
                    error = error
                        .max((mass - 1.).abs())
                        .max(law.len() as f64 * f64::EPSILON);
                }
            }
            if reward > f64::MAX / 16. || error >= 1. / 64. {
                return None;
            }
            // Inspect at most one value change per legal action. For scattered successors the global maximum also bounds every local one.
            let n = row.legal.len();
            let successors = if n > 1 && end - start <= n && end - start < model.states() {
                start..end
            } else {
                0..0
            };
            bounds.push(Bound {
                leaders: 0..n,
                ceiling: f64::INFINITY,
                successors,
                reward,
            });
        }

        // Normalize the stored weights by their exact sum P for the real reference only. With b = error and e = EPSILON the prefix bound gives |P - 1| <= 2b and n*e <= b. Renormalization costs at most 4bR for R bounding rewards and both continuations.
        //
        // All affine returns and weighted prefixes have magnitude below 4R. Each rounding costs at most 2eR, including gradual underflow. Return errors contribute at most 2eRP < 3eR. Products and additions cost at most 4neR, keeping even the absolute prefix below (2P + 3e + 4ne)R < 3R. Equal returns and exact recovery fit the same bound.
        //
        // Two evaluations cost at most (16b + 6e)R. Round the larger 32bR outward. With varying discounts zero must also be a candidate for the largest change, even when every continuation decreases.
        Some(Self {
            bounds,
            radius,
            margin: 32. * error,
            floor: if variable { 0. } else { f64::NEG_INFINITY },
        })
    }

    pub(super) fn apply(
        &mut self,
        model: &Mdp,
        choices: &mut [Option<usize>],
        values: &[f64],
        gamma: f64,
        next: &mut [f64],
    ) -> Result<f64, Error> {
        let mut high = self.floor;
        let mut residual = 0_f64;
        for (((row, bound), choice), (q, old)) in model
            .rows
            .iter()
            .zip(&mut self.bounds)
            .zip(choices)
            .zip(next.iter_mut().zip(values))
        {
            *q = if row.legal.is_empty() {
                0.
            } else {
                let (action, score) = bound.best(row, gamma, values)?;
                *choice = Some(action);
                score
            };
            self.radius = self.radius.max(q.abs());
            let delta = *q - old;
            residual = residual.max(delta.abs());
            high = high.max(delta);
        }
        // Many adjacent states depend on the same interval of successors.
        let mut previous = 0..0;
        let mut local = high;
        for bound in &mut self.bounds {
            if !bound.ceiling.is_finite() {
                continue;
            }
            if self.radius > f64::MAX / 16. {
                bound.ceiling = f64::INFINITY;
                continue;
            }
            let upper = if bound.successors.is_empty() {
                high
            } else {
                if previous != bound.successors {
                    previous = bound.successors.clone();
                    let old = values.get(previous.clone()).ok_or(Error::Shape)?;
                    let new = next.get(previous.clone()).ok_or(Error::Shape)?;
                    local = new
                        .iter()
                        .zip(old)
                        .fold(self.floor, |max, (q, v)| max.max(q - v));
                }
                local
            };
            let slack = (self.margin * self.radius.max(bound.reward)).next_up();
            let change = gamma.mul_add(upper.next_up(), slack).next_up();
            bound.ceiling = (bound.ceiling + change).next_up();
        }
        Ok(residual)
    }
}

impl Bound {
    // Legal positions refer to the same immutable row throughout a solve. A tie on a reopened earlier slot must also restore that score's zero sign.
    #[inline]
    fn best(&mut self, row: &Row, gamma: f64, values: &[f64]) -> Result<(usize, f64), Error> {
        let n = row.legal.len();
        let mut first = 0;
        let mut last = 0;
        let mut best = f64::NEG_INFINITY;
        let mut outside = f64::NEG_INFINITY;
        let mut scan = |range: Range<usize>, best: &mut f64| -> Result<(), Error> {
            for i in range {
                let &a = row.legal.get(i).ok_or(Error::Shape)?;
                let q = Mdp::score(row.actions.get(a).ok_or(Error::Shape)?, gamma, values)?;
                if q > *best {
                    outside = *best;
                    first = i;
                    last = i;
                    *best = q;
                } else if q == *best {
                    if i < first {
                        first = i;
                        *best = q;
                    }
                    last = last.max(i);
                } else {
                    outside = outside.max(q);
                }
            }
            Ok(())
        };
        scan(self.leaders.clone(), &mut best)?;
        if self.leaders.len() < n {
            if best > self.ceiling {
                outside = outside.max(self.ceiling);
            } else {
                scan(0..self.leaders.start, &mut best)?;
                scan(self.leaders.end..n, &mut best)?;
            }
        }
        self.leaders = first..last + 1;
        self.ceiling = if self.leaders.len() == n {
            f64::INFINITY
        } else {
            outside
        };
        Ok((*row.legal.get(first).ok_or(Error::Shape)?, best))
    }
}
