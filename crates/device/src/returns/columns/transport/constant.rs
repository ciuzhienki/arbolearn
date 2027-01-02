//! Stationary task discounts and action weights cost two scalars.
//! Keep the scalars in f64 even when the predictions are narrow.

use super::TraceColumns;
use crate::returns::columns::{clipped, probability};

impl<N> TraceColumns<'_, N> {
    // Called only after plane_count has validated lengths. Use a small
    // prefix to reject nonstationary inputs cheaply. Check every other
    // word in a vectorizable reduction before eliding any column.
    pub(crate) fn constant_weights(&self, number: impl Fn(&N) -> f64 + Copy) -> Option<[f64; 2]> {
        let d = number(self.discounts.first()?);
        let p = number(self.target.first()?);
        if !probability(d) || !probability(p) {
            return None;
        }
        let constant = |values: &[N], value: f64| {
            let (head, tail) = values.split_at(values.len().min(16));
            head.iter().all(|x| number(x) == value)
                && tail.iter().fold(true, |ok, x| ok & (number(x) == value))
        };
        if !self.discounts.iter().take(16).all(|x| number(x) == d) {
            return None;
        }
        let weight = if let Some(behavior) = self.behavior {
            let mu = number(behavior.first()?);
            if !probability(mu) {
                return None;
            }
            if p >= mu {
                // Clipped ratios can all be one even when neither
                // distribution is constant. Validate both probabilities.
                let saturated = |(x, y): (&N, &N)| {
                    let a = number(x);
                    let b = number(y);
                    (b > 0.) & (b <= a) & (a <= 1.)
                };
                let mut pairs = self.target.iter().zip(behavior);
                if !pairs.by_ref().take(16).all(saturated)
                    || !pairs.fold(true, |ok, row| ok & saturated(row))
                {
                    return None;
                }
                1.
            } else {
                if !constant(self.target, p) || !constant(behavior, mu) {
                    return None;
                }
                clipped(p, mu)
            }
        } else {
            if !constant(self.target, p) {
                return None;
            }
            p
        };
        (weight > 0. && constant(self.discounts, d)).then_some([d, weight])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elision_requires_complete_positive_valid_columns() {
        let mut d = vec![0.97; 130];
        let mut mu = vec![0.3; 128];
        let mut p = vec![0.2; 128];
        let weights = |d: &[f64], p: &[f64], mu: Option<&[f64]>| {
            let columns = TraceColumns {
                lanes: 2,
                rewards: d,
                discounts: d,
                values: d,
                q: p,
                target: p,
                behavior: mu,
            };
            columns.plane_count(|&x| x).unwrap();
            columns.constant_weights(|&x| x)
        };
        assert_eq!(weights(&d, &p, None), Some([0.97, 0.2]));
        assert_eq!(weights(&d, &p, Some(&mu)), Some([0.97, 0.2 / 0.3]));
        *p.last_mut().unwrap() = 0.25;
        assert_eq!(weights(&d, &p, None), None);
        assert_eq!(weights(&d, &p, Some(&mu)), None);
        mu.fill(0.125);
        *mu.last_mut().unwrap() = 0.25;
        assert_eq!(weights(&d, &p, Some(&mu)), Some([0.97, 1.]));
        for bad in [0., -1., 1.01, f64::NAN, f64::INFINITY, 0.26] {
            *mu.last_mut().unwrap() = bad;
            assert_eq!(weights(&d, &p, Some(&mu)), None);
        }
        mu.fill(0.125);
        for bad in [0., -1., 1.01, f64::NAN, f64::INFINITY, 0.1] {
            *p.last_mut().unwrap() = bad;
            assert_eq!(weights(&d, &p, Some(&mu)), None);
        }
        p.fill(0.2);
        *d.last_mut().unwrap() = 0.;
        assert_eq!(weights(&d, &p, None), None);
        d.fill(0.);
        assert_eq!(weights(&d, &p, Some(&mu)), None);
    }
}
