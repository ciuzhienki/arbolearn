//! One sampled decision with fixed alternatives and terminal outcomes.

use super::super::Worlds;
use super::{Error, Finalists, Halving, Outcome, Rounds};
use crate::rng::Rng;
use crate::root::SampleTotal;
use crate::sampled::{Move, Scenarios};

/// A total episode budget shared by the actions of a [`HalvingRoot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HalvingBudget {
    /// Total validation episodes, including any partial last round.
    pub episodes: u32,
    /// Minimum visits per candidate before the first elimination.
    pub initial_rounds: u32,
    /// Lower bound on the number of survivors. Set to the full candidate count for an equal allocation with no pruning.
    pub finalists: u32,
}

impl HalvingBudget {
    fn fixed(self, width: usize) -> Result<(Rounds, u32), Error> {
        let n = u32::try_from(width).map_err(|_| Error::InvalidConfig)?;
        Rounds::covered(n..=n, self.episodes, self.finalists, self.initial_rounds)
            .ok_or(Error::InvalidConfig)
    }

    // Bound a lazy population before materializing actions or drawing seeds.
    #[cfg(feature = "rl")]
    pub(crate) fn check_coverage(self, width: usize) -> Result<usize, Error> {
        self.fixed(width).map(|(_, capacity)| capacity as usize)
    }

    fn plan(self, n: usize, seed: u64) -> Result<Halving, Error> {
        let (rounds, _) = self.fixed(n)?;
        Halving::from_rounds(rounds, seed, true)
    }
}

/// All the current trials of one action. All actions in the phase share a scenario seed. Each request belongs to its original root and slot, even when independent roots reproduce the same scenarios.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HalvingRequest {
    /// Original zero-based index, stable across phases.
    pub slot: usize,
    /// Starting seed for the common scenarios in this phase. The initial seed depends on how the [`HalvingRoot`] was constructed.
    pub seed: u64,
    /// Number of returns to submit in scenario order.
    pub episodes: usize,
    /// Number of earlier draws of this action.
    pub first: u32,
    key: u64,
    id: u64,
}

impl HalvingRequest {
    /// The individual simulation seeds of a serial sampled tree with
    /// [`Scenarios::Shared`]. Start each episode with `Rng::new(seed)`.
    /// The draw index determines the stream. Phase boundaries and completion order leave it unchanged. Use it instead of the phase seed to pair the same scenarios across budgets or tree implementations.
    pub fn scenario_seeds(self) -> impl ExactSizeIterator<Item = u64> {
        (0..self.episodes)
            .map(move |i| Worlds::indexed(self.key, 0, self.first.wrapping_add(i as u32)))
    }
}

/// Sequential halving for a fixed list of actions with fresh, terminal outcomes. With the same fresh draws as [`Tree::new_halving`](crate::sampled::Tree::new_halving)
/// it rounds the same exact sums and uses the same allocation and tie stream. Use [`Self::try_draw`] and [`HalvingRequest::scenario_seeds`] for matching random draws. Because the actions are fixed, every visit up to the next elimination can run at once. Store one exact sum per action and one pending request per survivor. No simulation tree or per-visit history is needed.
///
/// [`Self::new`] begins with the supplied seed. [`Self::try_draw`] draws the first phase seed from the simulator stream. Both advance it by one per phase with wrapping addition. Give each action the same initial draws in that batch. A partial last round can give some actions one more draw. Use
/// [`Finalists::paired_estimates`] to account for this during selection.
///
/// ```
/// use arbolearn::sampled::{HalvingBudget, HalvingRoot};
/// let budget = HalvingBudget { episodes: 22, initial_rounds: 2, finalists: 2 };
/// let mut tree = HalvingRoot::new(vec![3., 4., 0., 1.], 42, budget)?;
/// while let Some(request) = tree.next_request() {
///     let value = tree.actions()[request.slot];
///     tree.submit(request, &vec![value; request.episodes])?;
/// }
/// let result = tree.finish().unwrap();
/// assert_eq!(result.slots(), [0, 1]);
/// # Ok::<(), arbolearn::sampled::Error>(())
/// ```
pub struct HalvingRoot<A> {
    actions: Vec<A>,
    plan: Halving,
    stats: Vec<Stats>,
    // Reverse order makes submitting `next_request` a constant-time pop.
    // The inverse index allows parallel callers to reply out of order.
    open: Vec<HalvingRequest>,
    seed: u64,
    key: u64,
    budget: u32,
    completed: u32,
    rounds: u32,
}

struct Stats {
    visits: u32,
    sum: SampleTotal,
    mean: f64,
    position: usize,
}

#[allow(clippy::indexing_slicing)]
impl<A> HalvingRoot<A> {
    /// Start a one-step search with common scenarios.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] if there are no actions, the survivor count is outside `1..=actions.len()`, or the budget cannot cover the requested positive number of initial rounds.
    pub fn new(actions: Vec<A>, seed: u64, budget: HalvingBudget) -> Result<Self, Error> {
        let plan = budget.plan(actions.len(), seed)?;
        let worlds = Worlds::new(&mut Rng::new(seed), Scenarios::Shared);
        Ok(Self::start(actions, seed, budget, plan, worlds.key))
    }

    /// Generate fixed proposals in the same slot streams as a shared
    /// [sampled tree](crate::sampled::Tree::new_halving). The simulator stream is independent of the number of draws made by `propose`.
    /// Use [`HalvingRequest::seed`] to start a batch of scenarios. Starting the batch from the search seed would replay the proposal streams.
    ///
    /// # Errors
    ///
    /// Validates the allocation before drawing, then forwards the first proposal error. No partial search escapes.
    pub fn try_draw<E: From<Error>>(
        width: usize,
        seed: u64,
        budget: HalvingBudget,
        mut propose: impl FnMut(usize, &mut Rng) -> Result<A, E>,
    ) -> Result<Self, E> {
        let plan = budget.plan(width, seed)?;
        let mut rng = Rng::new(seed);
        let mut worlds = Worlds::new(&mut rng, Scenarios::Shared);
        // An evaluator that forks once per episode would otherwise replay the stream of proposal i in episode i + 1 (zero-based).
        let phase = worlds.next();
        let actions = (0..width)
            .map(|slot| propose(slot, &mut rng.fork()))
            .collect::<Result<_, _>>()?;
        Ok(Self::start(actions, phase, budget, plan, worlds.key))
    }

    fn start(actions: Vec<A>, seed: u64, budget: HalvingBudget, plan: Halving, key: u64) -> Self {
        let n = actions.len();
        let mut root = Self {
            actions,
            plan,
            stats: (0..n)
                .map(|_| Stats {
                    visits: 0,
                    sum: SampleTotal::Repeated(0.),
                    mean: 0.,
                    position: 0,
                })
                .collect(),
            open: Vec::with_capacity(n),
            seed,
            key,
            budget: budget.episodes,
            completed: 0,
            rounds: 0,
        };
        root.schedule();
        root
    }

    /// All original actions, including those eliminated on earlier draws.
    pub fn actions(&self) -> &[A] {
        &self.actions
    }

    /// Submitted episodes across all actions.
    pub fn completed(&self) -> u32 {
        self.completed
    }

    /// The original slot if only one candidate remains after elimination, or from the start for a one-action menu. One pending request alone does not prove this, even in the final phase.
    ///
    /// Use this only to choose from the survivors. The check consumes no draws or requests. Continue to [completion](Self::finish) for values, training labels, or to observe all evaluation errors. If later work shares a simulator or random stream, skipping calls can change it.
    #[must_use]
    pub fn sole_survivor_slot(&self) -> Option<usize> {
        self.plan.sole_survivor_slot()
    }

    /// Pending work up to the next elimination. Collect these requests together to evaluate them in parallel. Each submission removes its request and can change the order of remaining work.
    pub fn requests(&self) -> impl ExactSizeIterator<Item = HalvingRequest> + '_ {
        self.open.iter().rev().copied()
    }

    /// Next request in serial evaluation order. Repeated calls without a submission return the same request. `None` means the budget has been exhausted.
    pub fn next_request(&self) -> Option<HalvingRequest> {
        self.open.last().copied()
    }

    fn schedule(&mut self) {
        let kept = self.plan.round(self.completed, |i| self.stats[i].mean);
        let visits = self.plan.end - self.completed;
        let passes = crate::alloc::Passes::new(visits, kept as u32);
        self.rounds = passes.full;
        for i in (0..kept.min(visits as usize)).rev() {
            let slot = if self.plan.active.is_empty() {
                i
            } else {
                self.plan.active[i]
            };
            self.stats[slot].position = self.open.len();
            self.open.push(HalvingRequest {
                slot,
                seed: self.seed,
                first: self.stats[slot].visits,
                key: self.key,
                id: crate::search::next_request_id(),
                episodes: passes.visits(i as u32) as usize,
            });
        }
    }

    /// Submit all returns for one action. Completion order within a phase leaves the result unchanged. The last submission starts the next phase automatically.
    ///
    /// # Errors
    ///
    /// A stale, duplicated or mismatched request returns [`Error::NoRequest`].
    /// An incorrect count returns [`Error::InvalidConfig`]. Non-finite scores return [`Error::InvalidUtility`]. These errors leave the request open if it was pending.
    pub fn submit(&mut self, request: HalvingRequest, rewards: &[f64]) -> Result<(), Error> {
        self.try_submit(request, rewards.iter().copied().map(Ok))
    }

    /// Score one request in scenario order, without a buffer of returns.
    /// Use the same rows for each survivor. The per-slot offset
    /// [`HalvingRequest::first`] also works for a shuffled validation set.
    ///
    /// ```
    /// use arbolearn::sampled::{Error, HalvingBudget, HalvingRoot};
    /// let validation = [(1., 2.), (2., 4.), (3., 6.)];
    /// let budget = HalvingBudget { episodes: 6, initial_rounds: 1, finalists: 2 };
    /// let mut root = HalvingRoot::new(vec![1., 2.], 5, budget)?;
    /// while let Some(request) = root.next_request() {
    ///     let slope = root.actions()[request.slot];
    ///     let scores = validation.iter().skip(request.first as usize).take(request.episodes)
    ///         .map(|&(x, y)| Ok::<_, Error>(-f64::abs(slope * x - y)));
    ///     root.try_submit(request, scores)?;
    /// }
    /// assert_eq!(root.finish().unwrap().best_paired_slot()?, 1);
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Self::submit`]. Stops at the first scoring error. A failed request leaves the root unchanged. Evaluator side effects and consumed input are not rolled back. To detect excess input the iterator can be polled once past the requested count. Limit an infinite stream with
    /// [`Iterator::take`].
    pub fn try_submit<E: From<Error>>(
        &mut self,
        request: HalvingRequest,
        rewards: impl IntoIterator<Item = Result<f64, E>>,
    ) -> Result<(), E> {
        let slot = request.slot;
        let state = self.stats.get_mut(slot).ok_or(Error::NoRequest)?;
        let pos = state.position;
        if self.open.get(pos) != Some(&request) {
            return Err(Error::NoRequest.into());
        }
        let mut rows = rewards.into_iter();
        let (min, max) = rows.size_hint();
        if min > request.episodes || max.is_some_and(|n| n < request.episodes) {
            return Err(Error::InvalidConfig.into());
        }
        let mut sum = state.sum.clone();
        let mut extra = None;
        for i in 0..request.episodes {
            let y = rows.next().ok_or(Error::InvalidConfig)??;
            if !y.is_finite() {
                return Err(Error::InvalidUtility.into());
            }
            if i == self.rounds as usize {
                // Keep the unpaired observation private until the count is known.
                let prior = state.visits + self.rounds;
                extra = Some((prior, sum.mean(u64::from(prior)), y));
            }
            sum.add(u64::from(state.visits) + i as u64, y);
        }
        if rows.next().transpose()?.is_some() {
            return Err(Error::InvalidConfig.into());
        }
        if let Some((prior, mean, value)) = extra {
            self.plan.observe(slot, prior, mean, value);
        }
        state.visits += request.episodes as u32;
        state.mean = sum.mean(u64::from(state.visits));
        state.sum = sum;
        self.completed += request.episodes as u32;
        self.open.swap_remove(pos);
        if let Some(moved) = self.open.get(pos) {
            self.stats[moved.slot].position = pos;
        }
        if self.open.is_empty() && self.completed < self.budget {
            self.seed = self.seed.wrapping_add(1);
            self.schedule();
        }
        Ok(())
    }

    /// Consume the completed search, preserving original slot order.
    /// Returns `None` if requests remain. Use [`Self::next_request`] to check for completion before consuming the root.
    pub fn finish(self) -> Option<Finalists<A>> {
        if !self.open.is_empty() {
            return None;
        }
        let policy = self
            .actions
            .into_iter()
            .zip(self.stats)
            .map(|(action, s)| Move {
                action,
                visits: s.visits,
                mean: s.mean,
                probability: f64::from(s.visits) / f64::from(self.budget),
            })
            .collect::<Vec<_>>();
        Some(self.plan.result(Outcome {
            edges: policy.len(),
            information_sets: 1,
            policy,
        }))
    }
}

#[cfg(test)]
mod tests;
