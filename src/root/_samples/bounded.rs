//! A fixed set of terminal visits with hard bounds on the outstanding returns.

use super::{Error, SampleTotal};
use crate::root::first_max;

type Limits = (f64, f64);

#[derive(Clone, Debug)]
enum Pending<'a> {
    Uniform(Limits),
    Ordered(&'a [Limits]),
}

/// Bounds on one branch's **final** scalar mean over a fixed set of visits.
///
/// A visit can be a terminal simulation, a validation episode, or any fixed scenario. Specify hard limits on its return, including any rewards and discounts on the path to the root. Reveal the actual returns in order.
/// The endpoints use the same final rounding as [`super::super::Branch::from_returns`].
/// Storage is constant apart from the borrowed list of limits.
///
/// Use [`Self::settled_slot`] to stop once every completion gives the same
/// [`crate::root::Rule::Argmax`]. This certifies a fixed sample decision.
/// It gives no confidence guarantee about the population mean. The draws, candidate policies, and limits must remain valid even when a callback is skipped. Keep separate random streams for other work.
///
/// ```
/// use arbolearn::root::BoundedReturns;
/// let mut rows = [
///     BoundedReturns::uniform(3, (0., 1.))?,
///     BoundedReturns::from_bounds(&[(0., 1.), (0., 1.), (0., 0.)])?,
/// ];
/// assert_eq!(BoundedReturns::settled_slot(&rows), None);
/// rows[0].observe(1.)?;
/// rows[0].observe(1.)?;
/// // Even a tie selects the first branch.
/// assert_eq!(BoundedReturns::settled_slot(&rows), Some(0));
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct BoundedReturns<'a> {
    pending: Pending<'a>,
    total: u64,
    remaining: u64,
    low: SampleTotal,
    high: SampleTotal,
}

fn check((low, high): Limits) -> Result<(), Error> {
    if !low.is_finite() || !high.is_finite() {
        Err(Error::NonFinite)
    } else if low > high {
        Err(Error::InvalidRule)
    } else {
        Ok(())
    }
}

impl<'a> BoundedReturns<'a> {
    /// Give every visit the same inclusive return limits.
    ///
    /// # Errors
    ///
    /// Requires a positive count and finite, ordered limits.
    pub fn uniform(count: u64, bounds: (f64, f64)) -> Result<Self, Error> {
        if count == 0 {
            return Err(Error::NoVisits);
        }
        check(bounds)?;
        Ok(Self {
            pending: Pending::Uniform(bounds),
            total: count,
            remaining: count,
            low: SampleTotal::Repeated(bounds.0),
            high: SampleTotal::Repeated(bounds.1),
        })
    }

    /// Supply an inclusive interval for each visit, in observation order.
    ///
    /// # Errors
    ///
    /// Requires at least one visit and finite, ordered limits.
    pub fn from_bounds(bounds: &'a [(f64, f64)]) -> Result<Self, Error> {
        if bounds.is_empty() {
            return Err(Error::NoVisits);
        }
        let mut low = SampleTotal::Repeated(0.);
        let mut high = SampleTotal::Repeated(0.);
        for (index, &interval) in bounds.iter().enumerate() {
            check(interval)?;
            low.add(index as u64, interval.0);
            high.add(index as u64, interval.1);
        }
        Ok(Self {
            pending: Pending::Ordered(bounds),
            total: bounds.len() as u64,
            remaining: bounds.len() as u64,
            low,
            high,
        })
    }

    /// Number of visits whose actual return has not been supplied.
    #[must_use]
    pub fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Replace the next interval with its observed return.
    ///
    /// # Errors
    ///
    /// Leaves the branch unchanged if it is already complete, the return is non-finite, or the declared interval excludes it.
    pub fn observe(&mut self, value: f64) -> Result<(), Error> {
        if self.remaining == 0 {
            return Err(Error::Dimensions);
        }
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        let ((l, h), rest) = match self.pending {
            Pending::Uniform(pair) => (pair, None),
            Pending::Ordered([pair, rest @ ..]) => (*pair, Some(rest)),
            Pending::Ordered([]) => return Err(Error::Dimensions),
        };
        if value < l || value > h {
            return Err(Error::InvalidRule);
        }
        self.low.replace(self.total, l, value);
        self.high.replace(self.total, h, value);
        if let Some(rest) = rest {
            self.pending = Pending::Ordered(rest);
        }
        self.remaining -= 1;
        Ok(())
    }

    /// Smallest and largest rounded means still possible at the fixed budget.
    #[must_use]
    pub fn mean_bounds(&self) -> (f64, f64) {
        (self.low.mean(self.total), self.high.mean(self.total))
    }

    /// Slots that can still win under [`crate::root::Rule::Argmax`], in order.
    ///
    /// Each slot can have its own budget. A challenger must strictly beat every earlier slot and may tie later ones. This set can only shrink as observations arrive. Omit simulations for an eliminated slot only if doing so preserves the other slots' draws and return bounds.
    /// Skipped returns cannot be used as observed training targets.
    pub fn contenders(rows: &[Self]) -> impl Iterator<Item = usize> {
        let best = first_max(rows.iter().map(|row| row.low.mean(row.total)));
        rows.iter().enumerate().filter_map(move |(i, row)| {
            let (leader, floor) = best?;
            if i == leader {
                return Some(i);
            }
            let ceiling = row.high.mean(row.total);
            (ceiling > floor || (ceiling == floor && i < leader)).then_some(i)
        })
    }

    /// Index of the first maximum if no completion can change it.
    /// Empty or unresolved rows return `None`. Each row can have a different number of visits. Unseen returns can vary independently in their bounds.
    #[must_use]
    pub fn settled_slot(rows: &[Self]) -> Option<usize> {
        let mut choices = Self::contenders(rows);
        let winner = choices.next()?;
        choices.next().is_none().then_some(winner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{Branch, Rule};

    #[test]
    fn certifies_exactly_the_fixed_order_winners() -> Result<(), Error> {
        use BoundedReturns as Row;
        assert_eq!(Row::settled_slot(&[]), None);
        let limits = [(-2., -1.), (-1., 1.), (0., 0.), (1., 3.)];
        for a in limits {
            for b in limits {
                for c in limits {
                    let rows = [
                        Row::uniform(1, a)?,
                        Row::uniform(1, b)?,
                        Row::uniform(1, c)?,
                    ];
                    let mut winners = [false; 3];
                    for x in [a.0, a.1] {
                        for y in [b.0, b.1] {
                            for z in [c.0, c.1] {
                                let targets = Rule::Argmax.targets(
                                    0,
                                    [Branch::new(0, x), Branch::new(1, y), Branch::new(2, z)],
                                )?;
                                for (winner, p) in targets.policy {
                                    if p > 0. {
                                        winners[winner] = true;
                                    }
                                }
                            }
                        }
                    }
                    let mut choices = winners.iter().enumerate().filter(|(_, won)| **won);
                    assert!(Row::contenders(&rows).eq(choices.clone().map(|(index, _)| index)));
                    let first = choices.next().map(|(i, _)| i);
                    let expected = if choices.next().is_none() {
                        first
                    } else {
                        None
                    };
                    assert_eq!(Row::settled_slot(&rows), expected);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ordered_bounds_track_unseen_visits_and_errors_are_atomic() -> Result<(), Error> {
        let limits = [(-2., 1.), (5., 5.), (0., 3.)];
        let mut row = BoundedReturns::from_bounds(&limits)?;
        assert_eq!(row.mean_bounds(), (1., 3.));
        for (error, bad) in [
            (Error::InvalidRule, -3.),
            (Error::NonFinite, f64::NAN),
            (Error::InvalidRule, 5.),
        ] {
            assert_eq!(row.observe(bad), Err(error));
            assert_eq!(row.mean_bounds(), (1., 3.));
            assert_eq!(row.remaining(), 3);
        }
        row.observe(1.)?;
        assert_eq!(row.mean_bounds(), (2., 3.));
        row.observe(5.)?;
        row.observe(0.)?;
        assert_eq!(row.mean_bounds(), (2., 2.));
        assert_eq!(row.remaining(), 0);
        assert_eq!(row.observe(1.), Err(Error::Dimensions));
        assert_eq!(
            BoundedReturns::from_bounds(&[]).unwrap_err(),
            Error::NoVisits
        );
        assert_eq!(
            BoundedReturns::uniform(0, (0., 1.)).unwrap_err(),
            Error::NoVisits
        );
        assert_eq!(
            BoundedReturns::uniform(1, (2., 1.)).unwrap_err(),
            Error::InvalidRule
        );
        assert_eq!(
            BoundedReturns::from_bounds(&[(0., f64::INFINITY)]).unwrap_err(),
            Error::NonFinite
        );
        Ok(())
    }

    #[test]
    fn every_prefix_matches_independent_endpoint_rollouts() -> Result<(), Error> {
        let m = f64::MAX;
        let limits = [(-m, m), (-0.25, 2.), (-m, -0.5), (0., 1.), (0., m)];
        let actual = [m, 0.125, -m, 0.3, 1.];
        let mut row = BoundedReturns::from_bounds(&limits)?;
        for n in 0..=actual.len() {
            let filled = |upper: bool| {
                let mut full = actual[..n].to_vec();
                full.extend(limits[n..].iter().map(|&(l, h)| if upper { h } else { l }));
                Branch::from_returns((), &full).map(|b| b.value)
            };
            assert_eq!(row.mean_bounds(), (filled(false)?, filled(true)?));
            if let Some(&value) = actual.get(n) {
                row.observe(value)?;
            }
        }
        let mut many = BoundedReturns::uniform(u64::MAX, (0., 1.))?;
        many.observe(1.)?;
        many.observe(0.)?;
        assert_eq!(many.mean_bounds(), (2_f64.powi(-64), 1.));
        let mut single = BoundedReturns::uniform(1, (0., 1.))?;
        single.observe(0.5)?;
        assert_eq!(single.mean_bounds(), (0.5, 0.5));
        Ok(())
    }

    #[test]
    fn final_rounding_can_settle_different_visit_counts_as_a_tie() -> Result<(), Error> {
        let mut rows = [
            BoundedReturns::uniform(1, (1., 1.))?,
            BoundedReturns::uniform(2, (0., 1_f64.next_up()))?,
        ];
        assert_eq!(BoundedReturns::settled_slot(&rows), None);
        rows[1].observe(1.)?;
        assert_eq!(BoundedReturns::settled_slot(&rows), Some(0));
        let [a, b] = rows;
        assert_eq!(BoundedReturns::settled_slot(&[b, a]), None);

        let mut row = BoundedReturns::uniform(3, (-f64::MAX, f64::MAX))?;
        for value in [f64::MAX, 1., -f64::MAX] {
            row.observe(value)?;
        }
        assert_eq!(row.mean_bounds(), (1. / 3., 1. / 3.));
        Ok(())
    }
}
