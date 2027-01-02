//! Compare candidate stopping depths on one path, then fit their weights on separate outcomes.

use super::{
    Backup, Error, Lambda, NonZeroUsize, Transition, Utility, check, discount, finite, one_step,
};
use crate::{root::policy_mean, utility::Prefix};
use std::collections::VecDeque;

mod _fit;
mod _targets;
mod _teacher;
pub use _fit::ReturnFit;
#[cfg(test)]
mod _tests;

// A budget of usize::MAX still needs at most usize::BITS + 1 candidates.
fn horizons(limit: NonZeroUsize) -> impl Iterator<Item = usize> + Clone {
    std::iter::successors(Some(1usize), move |&n| {
        (n < limit.get()).then(|| n.saturating_mul(2).min(limit.get()))
    })
}

// One small stack buffer per pass. Keep each coefficient until the
// final reduction. Rounding mass * discount separately can turn a live
// cutoff into zero even when every horizon ends at that same cutoff.
pub(super) struct LeafDiscounts([f64; usize::BITS as usize + 1]);

impl LeafDiscounts {
    pub(super) fn new() -> Self {
        Self([0.; usize::BITS as usize + 1])
    }

    pub(super) fn record(&mut self, index: usize, discount: f64) -> Result<(), Error> {
        *self.0.get_mut(index).ok_or(Error::HorizonMismatch)? = discount;
        Ok(())
    }

    fn mean(&self, plan: &ReturnPlan) -> f64 {
        policy_mean(plan.weights.iter().copied().zip(self.0.iter().copied())).min(1.)
    }
}

#[inline]
fn extend<R: Utility>(path: &mut Prefix<R>, units: &mut f64, edge: Backup<R>) {
    let next = path.append(edge);
    if crate::root::finite(next.edge().reward) {
        *path = next;
    } else {
        *path = rescale(*path, edge);
        *units *= 2.;
    }
}

// A partial sum can overflow between otherwise representable horizons. Prepending a half discount changes the units of both the accumulated reward and all future additions, preserving the low word. One halving suffices because each input to the sum is finite.
#[cold]
fn rescale<R: Utility>(path: Prefix<R>, edge: Backup<R>) -> Prefix<R> {
    let half = Prefix::new().append(Backup {
        reward: R::zero(),
        discount: 0.5,
    });
    half.then(path).append(edge)
}

/// Estimates for the first decision of one path, including the target made with the weights at prediction time. Save this object until an independent reference for [`ReturnFit::observe`] becomes available.
#[derive(Clone, Debug)]
pub struct Forecast<R = f64> {
    limit: NonZeroUsize,
    values: Vec<R>,
    target: R,
    bootstrap: f64,
}

impl<R: Utility> Forecast<R> {
    /// The convex combination of the candidate returns.
    pub fn target(&self) -> R {
        self.target
    }

    /// Effect on the target of adding one unit to every live leaf, holding edge rewards fixed. Zero for a mixture of closed paths.
    pub fn bootstrap(&self) -> f64 {
        self.bootstrap
    }

    /// Nominal horizon and backed-up value. At a cut, longer horizons share the same last available return.
    pub fn estimates(&self) -> impl Iterator<Item = (usize, R)> + '_ {
        horizons(self.limit).zip(self.values.iter().copied())
    }
}

/// A frozen mixture for a snapshot of a policy, model, and critic. Obtain it with [`ReturnFit::freeze`]. Later observations cannot change it.
#[derive(Clone, Debug, PartialEq)]
pub struct ReturnPlan {
    limit: NonZeroUsize,
    best: NonZeroUsize,
    weights: Vec<f64>,
}

// Stream starts from right to left. Every level holds the suffixes
// needed for the next doubling and for the final irregular horizon.
// State and action targets supply their own associative block operation.
pub(super) struct Blocks<B> {
    levels: Vec<(usize, f64, usize, VecDeque<B>)>,
    tail: (usize, f64),
}

impl<B: Copy> Blocks<B> {
    pub(super) fn new(plan: &ReturnPlan, last: usize, rows: usize) -> Self {
        use _targets::queued;
        let mut levels = Vec::with_capacity(plan.weights.len());
        let mut tail = (0, 0.);
        for (width, mass) in plan.weights().take_while(|&(n, _)| n <= last) {
            if width.is_power_of_two() {
                let keep = queued(width, last, rows);
                levels.push((width, mass, keep, VecDeque::new()));
            } else {
                tail = (width, mass);
            }
        }
        Self { levels, tail }
    }

    pub(super) fn push(
        &mut self,
        mut block: B,
        cut: bool,
        join: impl Fn(B, B) -> B,
        mut record: impl FnMut(B, usize, f64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let tail = self.tail;
        let mut exact = None;
        let mut offset = 0;
        for (width, mass, keep, queue) in &mut self.levels {
            if cut {
                queue.clear();
            }
            record(block, *width, *mass)?;
            // Assemble the non-power-of-two limit from low bits first. All smaller bits together skip fewer than this level's width. The queue still has that suffix unless the path ended.
            if tail.0 & *width != 0 {
                exact = Some(match exact {
                    None => block,
                    Some(prefix) => queue
                        .get(offset - 1)
                        .map_or(prefix, |&suffix| join(prefix, suffix)),
                });
                offset += *width;
            }
            if *keep == 0 {
                continue;
            }
            let next = (queue.len() == *keep).then(|| queue.pop_back()).flatten();
            queue.push_front(block);
            // Only a full-width queue supplies the next doubling.
            if let Some(next) = next.filter(|_| *keep == *width) {
                block = join(block, next);
            }
        }
        if let Some(block) = exact {
            record(block, tail.0, tail.1)?;
        }
        Ok(())
    }
}

impl ReturnPlan {
    pub(in crate::rl) fn active(&self) -> (usize, usize) {
        let mut active = self.weights().filter(|(_, w)| *w > 0.).map(|(n, _)| n);
        let first = active.next().unwrap_or(1);
        (first, active.last().unwrap_or(first))
    }

    pub(super) fn snapshot<R: Utility>(
        &self,
        terms: &[(f64, R)],
        target: R,
        discounts: &LeafDiscounts,
    ) -> Forecast<R> {
        Forecast {
            limit: self.limit,
            values: terms.iter().map(|&(_, value)| value).collect(),
            target,
            bootstrap: discounts.mean(self),
        }
    }

    /// Nominal horizon and mixture mass, shortest first.
    pub fn weights(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        horizons(self.limit).zip(self.weights.iter().copied())
    }

    /// Single horizon with the smallest observed mean squared error. Use it for a fixed [`super::NStep`] queue. Ties favor less work.
    pub fn n_step(&self) -> NonZeroUsize {
        self.best
    }

    /// Probability of continuing past `depth`, conditional on reaching it. Depth one follows the first edge. Returns zero when no mass reaches this depth. Use this depth-dependent schedule with [`Lambda::edge`] or [`super::Trace::edge`], stopping at any cut.
    pub fn lambda(&self, depth: NonZeroUsize) -> Lambda {
        if depth >= self.limit {
            return Lambda(0.);
        }
        // Below the limit every candidate is a power of two. The next
        // slot starts the suffix even when the final horizon is irregular.
        let Some([stop, tail @ ..]) = self.weights.get(depth.ilog2() as usize..) else {
            return Lambda(0.);
        };
        if !depth.is_power_of_two() || *stop == 0. {
            return Lambda(f64::from(tail.iter().rev().any(|&mass| mass > 0.)));
        }
        // Preserve the shortest-first rounding of the conditional mass.
        let later = tail.iter().sum::<f64>();
        Lambda(if later > 0. {
            later / (*stop + later)
        } else {
            0.
        })
    }

    /// Back up the first decision in a chronological stream. Each candidate uses a prefix of the same path, up to a termination, time limit, zero discount, end of slice, or the plan's limit. A live cut uses its actual successor. The callback runs at most once per distinct live candidate depth, even for a plan still gathering evidence.
    ///
    /// # Errors
    ///
    /// Rejects empty paths, invalid discounts, non-finite contributions, or overflow. Every candidate return must be representable, including candidates of zero weight. For labels that only require active horizons use [`Self::targets`]. Edges beyond the cutoff are ignored.
    pub fn forecast<O, A, R: Utility, I>(
        &self,
        rows: &[Transition<O, A, R, I>],
        gamma: f64,
        value: impl FnMut(&O) -> R,
    ) -> Result<Forecast<R>, Error> {
        discount(gamma)?;
        let path = rows.iter().map(|row| {
            let step = &row.next;
            check(step.raw_edge())?;
            Ok((step.backup(gamma), &step.observation, step.end.done()))
        });
        self.scan(path, value)
    }

    /// Back up one simulated or recorded path with a successor estimate for each edge. Include every discount in the edge. End the iterator at a live cut. A zero discount closes the path and ignores its leaf.
    ///
    /// After [`super::Trace::edge`] with full trace weight, supply the recorded successor's Q as the leaf to recover its target expectation. After [`super::VTrace::edge`], use the next state's value.
    ///
    /// # Errors
    ///
    /// The same checks as [`Self::forecast`] apply to the supplied edges.
    pub fn edges<R: Utility>(
        &self,
        path: impl IntoIterator<Item = (Backup<R>, R)>,
    ) -> Result<Forecast<R>, Error> {
        let path = path.into_iter().map(|(edge, leaf)| {
            check(edge)?;
            Ok((edge, leaf, false))
        });
        self.scan(path, std::convert::identity)
    }

    fn scan<R: Utility, T>(
        &self,
        path: impl Iterator<Item = Result<(Backup<R>, T, bool), Error>>,
        mut leaf: impl FnMut(T) -> R,
    ) -> Result<Forecast<R>, Error> {
        let mut rows = path.take(self.limit.get()).enumerate().peekable();
        let mut prefix = Prefix::new();
        let mut units = 1.;
        let mut slots = self.weights().peekable();
        let mut values = Vec::with_capacity(self.weights.len());
        let mut discounts = LeafDiscounts::new();
        while let Some((i, row)) = rows.next() {
            let (edge, next, end) = row?;
            extend(&mut prefix, &mut units, edge);
            let cut = end || prefix.is_closed() || rows.peek().is_none();
            if !cut && slots.peek().is_none_or(|(n, _)| *n != i + 1) {
                continue;
            }
            let prediction = if prefix.is_closed() {
                R::zero()
            } else {
                finite(leaf(next))?
            };
            let estimate = if i == 0 {
                one_step(edge, prediction)?
            } else {
                finite(prefix.apply(prediction).scaled(units))?
            };
            for _ in slots.by_ref() {
                discounts.record(values.len(), prefix.scaled_discount(units))?;
                values.push(estimate);
                if !cut {
                    break;
                }
            }
            if cut {
                break;
            }
        }
        if values.is_empty() {
            return Err(Error::EmptyPath);
        }
        let terms = self.weights.iter().copied().zip(values.iter().copied());
        Ok(Forecast {
            limit: self.limit,
            target: finite(policy_mean(terms))?,
            values,
            bootstrap: discounts.mean(self),
        })
    }
}
