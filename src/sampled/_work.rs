//! A costed UCT root for decisions about what to compute next.

use super::{_math::Math, Error};
use crate::{
    alloc::Index,
    root::{Branch, Reservation, Samples, mean_step},
};
use std::num::NonZeroU64;

/// Assign scarce work to competing computations at one decision point.
///
/// A visit measures a **change** in the same bounded objective for every
/// action. For example, evaluate a candidate and the incumbent on the same
/// fresh start, with both scores scaled to `[0, 1]`. Back up their difference.
/// An action can run an entire nested search within its quoted cost.
///
/// The root uses UCT on raw gains in `[-1, 1]` and divides the optimistic
/// estimate by the current quoted cost. This is a scheduling heuristic.
/// Correlated evaluations, changing workloads and delayed rewards invalidate
/// an interpretation as a confidence guarantee. Start a fresh root after a
/// change of objective. Use independent trials to decide whether to deploy
/// the result.
///
/// ```
/// use arbolearn::sampled::WorkRoot;
/// use std::num::NonZeroU64;
/// let mut root = WorkRoot::new(["collect", "train"], 8);
/// while let Some(job) = root.allocate(|name| {
///     NonZeroU64::new(if *name == "collect" { 1 } else { 3 })
/// }) {
///     let gain = if *job.action() == "collect" { 0.1 } else { 0.4 };
///     job.observe(gain)?;
/// }
/// assert_eq!(root.remaining(), 0);
/// assert_eq!(root.branches().map(|(_, cost)| cost).sum::<u64>(), 8);
/// # Ok::<(), arbolearn::sampled::Error>(())
/// ```
#[derive(Debug)]
pub struct WorkRoot<A> {
    choices: Vec<(Branch<A>, u64)>,
    remaining: u64,
    completed: u64,
    // Every branch before this position has at least one successful observation.
    covered: usize,
}

/// One paid visit. Dropping it or returning invalid feedback leaves the
/// charge in place but contributes no observation. This borrow prevents
/// double submission and feedback to a different root.
#[must_use = "the quoted cost has already been charged"]
pub struct Allocation<'a, A> {
    branch: &'a mut Branch<A>,
    completed: &'a mut u64,
    reservation: Reservation<'a>,
    spent: &'a mut u64,
}

impl<A> WorkRoot<A> {
    /// The action order breaks ties between equally priced jobs. Storage
    /// is linear in the number of actions and independent of the budget.
    pub fn new(actions: impl IntoIterator<Item = A>, budget: u64) -> Self {
        Self {
            choices: actions
                .into_iter()
                .map(|action| {
                    (
                        Branch {
                            action,
                            value: 0.,
                            visits: 0,
                        },
                        0,
                    )
                })
                .collect(),
            remaining: budget,
            completed: 0,
            covered: 0,
        }
    }

    #[must_use]
    pub fn remaining(&self) -> u64 {
        self.remaining
    }

    /// One branch per job type with its cumulative charge. The value is
    /// the mean gain before dividing by cost, or zero without a visit.
    pub fn branches(&self) -> impl ExactSizeIterator<Item = (Branch<&A>, u64)> {
        self.choices.iter().map(|(b, spent)| {
            (
                Branch {
                    action: &b.action,
                    value: b.value,
                    visits: b.visits,
                },
                *spent,
            )
        })
    }

    /// Buy one visit. Quote each available action in the same positive
    /// integer units, including scheduling overhead. Return `None` from
    /// `quote` for an unavailable action. No allocation occurs when no job
    /// fits or all affordable indices are nonpositive. A failed job remains
    /// eligible unless the caller removes it from the next set of quotes.
    ///
    /// Unvisited jobs take precedence, cheapest first. The confidence bonus is `sqrt(2 ln(1 + completed) / visits)`. Among positive indices, compare the computed gains per unit of quoted cost exactly. Ties favor the cheaper job, then the earlier action.
    ///
    /// Each action is quoted at most once per call. Quotes can change between calls. Within a call, base each quote on the action and current resources because the scheduler can skip or reorder queries.
    pub fn allocate(
        &mut self,
        mut quote: impl FnMut(&A) -> Option<NonZeroU64>,
    ) -> Option<Allocation<'_, A>> {
        if self.remaining == 0 {
            return None;
        }
        let remaining = self.remaining;
        let mut affordable = |a: &A| quote(a).filter(|c| c.get() <= remaining);
        let (slot, cost) = self
            .first_visit(&mut affordable)
            .or_else(|| self.revisit(affordable))?;
        let (branch, spent) = self.choices.get_mut(slot)?;
        let reservation = Reservation::charge(&mut self.remaining, cost)?;
        // Across all branches the total cannot exceed the original budget.
        *spent += cost.get();
        Some(Allocation {
            branch,
            completed: &mut self.completed,
            reservation,
            spent,
        })
    }

    fn first_visit(
        &mut self,
        mut quote: impl FnMut(&A) -> Option<NonZeroU64>,
    ) -> Option<(usize, NonZeroU64)> {
        let mut best = None;
        for (slot, (branch, _)) in self.choices.iter().enumerate().skip(self.covered) {
            if branch.visits > 0 {
                // Advance only past settled visits. An unavailable or abandoned job can still win on the next call.
                if slot == self.covered {
                    self.covered += 1;
                }
                continue;
            }
            let Some(cost) = quote(&branch.action) else {
                continue;
            };
            // A unit quote wins even a tie with every later job.
            if cost == NonZeroU64::MIN {
                return Some((slot, cost));
            }
            if best.is_none_or(|(_, old)| cost < old) {
                best = Some((slot, cost));
            }
        }
        best
    }

    fn revisit(
        &self,
        mut quote: impl FnMut(&A) -> Option<NonZeroU64>,
    ) -> Option<(usize, NonZeroU64)> {
        if self.completed == 0 {
            return None;
        }
        let log_parent = Math::Portable.log_count(1. + self.completed as f64);
        let index = Index::uct(super::DEFAULT_EXPLORATION, log_parent);
        let mut best = None;
        for (slot, (branch, _)) in self.choices.iter().enumerate() {
            if branch.visits == 0 {
                continue;
            }
            let Some(cost) = quote(&branch.action) else {
                continue;
            };
            let gain = index.score(index.scaled(branch.value), 0., branch.visits, 0);
            if gain > 0. && best.is_none_or(|(_, price, old)| better_rate(gain, cost, old, price)) {
                best = Some((slot, cost, gain));
            }
        }
        best.map(|(slot, cost, _)| (slot, cost))
    }
}

// Compare positive UCT gains before rounding a quotient. Equal prices include unit-cost bandits.
fn better_rate(gain: f64, cost: NonZeroU64, old: f64, price: NonZeroU64) -> bool {
    if cost == price {
        return gain > old;
    }
    let (cost, price) = (cost.get(), price.get());
    // With exact integer operands, rounded products can merge two rates but cannot reverse them.
    if cost.max(price) <= 1 << f64::MANTISSA_DIGITS {
        let left = gain * price as f64;
        let right = old * cost as f64;
        if left != right {
            return left > right;
        }
    }
    exact_rate(gain, cost, old, price)
}

#[cold]
fn exact_rate(gain: f64, cost: u64, old: f64, price: u64) -> bool {
    let mut delta = Samples::new();
    delta.add_counted(gain, price);
    delta.add_counted(-old, cost);
    delta.sign().then(price.cmp(&cost)).is_gt()
}

impl<A> Allocation<'_, A> {
    pub fn action(&self) -> &A {
        &self.branch.action
    }

    /// Total allowance for this job, including any descendants.
    #[must_use]
    pub fn cost(&self) -> NonZeroU64 {
        self.reservation.cost()
    }

    /// Back up this job's gain using the same incremental mean as sampled search.
    ///
    /// # Errors
    ///
    /// Rejects a nonfinite gain or one outside `[-1, 1]`.
    pub fn observe(self, gain: f64) -> Result<(), Error> {
        let quoted = self.cost();
        self.settle(quoted, gain)
    }

    /// Record a completed job that may have ended early. Return the unused
    /// part of its reservation to this root. Include scheduling work in
    /// `used` so that even a skipped simulation makes progress. The next
    /// selection still compares gains per *quoted* unit.
    ///
    /// # Errors
    ///
    /// A charge above the reservation or an invalid gain leaves the original
    /// charge intact and records no visit.
    pub fn settle(self, used: NonZeroU64, gain: f64) -> Result<(), Error> {
        if !(-1.0..=1.0).contains(&gain) {
            return Err(Error::InvalidUtility);
        }
        let refund = self.reservation.settle(used).ok_or(Error::InvalidConfig)?;
        *self.spent -= refund;
        // Each observation consumes at least one unit from a u64 budget.
        *self.completed += 1;
        self.branch.visits += 1;
        self.branch.value = mean_step(self.branch.value, gain, self.branch.visits).0;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
