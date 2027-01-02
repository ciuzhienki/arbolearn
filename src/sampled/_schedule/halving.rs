//! Divide a fixed proposal budget between coverage and elimination.
mod batch;
pub use batch::{HalvingBudget, HalvingRequest, HalvingRoot};
mod paired;
use paired::LastRound;

#[cfg(test)]
mod tests;

use super::{Error, Rng, Widening, mix64};
use crate::alloc::{Rounds, eliminate};
use crate::sampled::{Outcome, TreeConfig};
use std::ops::ControlFlow::{self, Break, Continue};

/// Search evidence together with the slots that reached the last phase.
/// Keep the evidence when comparing costs. Learn or select from
/// [`Self::retained`] to exclude candidates eliminated on earlier draws.
#[derive(Clone, Debug, PartialEq)]
pub struct Finalists<A> {
    root: Outcome<A>,
    slots: Vec<usize>,
    shared: Option<LastRound>,
}

impl<A> From<Outcome<A>> for Finalists<A> {
    /// Keep all visited slots, for example for a fixed-budget sweep.
    fn from(root: Outcome<A>) -> Self {
        Self {
            slots: (0..root.policy.len()).collect(),
            shared: None,
            root,
        }
    }
}

impl<A> Finalists<A> {
    /// Did any elimination see different means among the active candidates? For shared, fresh scenarios this distinguishes informative pruning from resolving a tie at random. Scores from different phases can differ even when all actions perform alike. Returns `None` when the scenarios do not support pairing.
    pub fn ranked_before_final(&self) -> Option<bool> {
        self.shared.as_ref().map(|r| r.ranked)
    }

    // The frontier can omit the plan when the budget buys one sweep.
    #[cfg(feature = "rl")]
    pub(crate) fn single_round(root: Outcome<A>, config: TreeConfig) -> Self {
        Self {
            shared: config.pairs_outcomes().then(LastRound::default),
            ..Self::from(root)
        }
    }

    /// Every visited proposal in original slot order. No count or score is discarded. This also includes all earlier elimination rounds.
    pub fn root(&self) -> &Outcome<A> {
        &self.root
    }

    /// Indices into [`Self::root`], in original proposal order.
    pub fn slots(&self) -> &[usize] {
        &self.slots
    }

    /// Keep each surviving proposal with its original mean and visit count. The empirical policy is conditional on survival. Work counters for edges and information sets describe the whole tree.
    pub fn retained(&self) -> Outcome<A>
    where
        A: Clone,
    {
        if self.slots.len() == self.root.policy.len() {
            return self.root.clone();
        }
        let mut policy = self
            .slots
            .iter()
            .filter_map(|&i| self.root.policy.get(i).cloned())
            .collect::<Vec<_>>();
        let visits = policy.iter().map(|s| s.visits).sum::<u32>();
        for m in &mut policy {
            m.probability = f64::from(m.visits) / f64::from(visits);
        }
        Outcome {
            policy,
            edges: self.root.edges,
            information_sets: self.root.information_sets,
        }
    }
}

// Defer materializing the slot list until the first elimination. This also keeps construction small for a large nominal action limit.
pub(crate) struct Halving {
    plan: Rounds,
    // Freeze the menu at construction. Neither later visits nor a budget extension can introduce an untested slot after a cut.
    width: u32,
    start: u32,
    end: u32,
    active: Vec<usize>,
    ties: Rng,
    shared: Option<LastRound>,
}

impl TreeConfig {
    // Only fresh outcomes support pairing across rounds. Replays can consume visits without advancing the shared draw index.
    pub(crate) fn pairs_outcomes(self) -> bool {
        self.schedule.scenarios == super::Scenarios::Shared && self.outcomes == Widening::Always
    }

    /// Validate a root halving schedule before running any proposals.
    /// With [`Widening::Sqrt`], start with the number of proposals UCT would open by the final visit, capped by the affordable initial passes.
    /// For budget `b` and `r` initial rounds the width is
    /// `min(ceil(sqrt(b)), floor(b / r))`. The survivor floor does not change this width. [`Widening::Fixed`] always keeps its exact width.
    ///
    /// # Errors
    ///
    /// Requires valid limits and exploration, a positive minimum no greater than the width, and enough visits for every requested initial round.
    /// [`Widening::Always`] on actions cannot retain an elimination set.
    pub fn check_halving(self, minimum: u32) -> Result<(), Error> {
        self.halving_rounds(minimum).map(|_| ())
    }

    pub(in crate::sampled) fn halving_rounds(self, minimum: u32) -> Result<Rounds, Error> {
        crate::sampled::check_uct(self.simulations, self.max_depth, self.exploration)?;
        let widths = match self.actions {
            Widening::Sqrt => 1..=self.actions.draws(self.simulations),
            Widening::Fixed(n) => n.get()..=n.get(),
            Widening::Always => return Err(Error::InvalidConfig),
        };
        Rounds::covered(
            widths,
            self.simulations,
            minimum,
            self.schedule.initial_rounds,
        )
        .map(|(rounds, _)| rounds)
        .ok_or(Error::InvalidConfig)
    }
}

impl Halving {
    pub(in crate::sampled) fn from_rounds(
        mut plan: Rounds,
        seed: u64,
        paired: bool,
    ) -> Result<Self, Error> {
        let (width, end) = plan.next().ok_or(Error::InvalidConfig)?;
        Ok(Self {
            plan,
            width,
            shared: paired.then(LastRound::default),
            start: 0,
            end,
            active: Vec::new(),
            ties: Rng::new(mix64(seed ^ 0x0a36_af23_b0a5_111b)),
        })
    }

    fn sole_survivor_slot(&self) -> Option<usize> {
        match self.active.as_slice() {
            [slot] => Some(*slot),
            [] if self.width == 1 => Some(0),
            _ => None,
        }
    }

    // Each cut follows a complete pass. Its survivors share the highest visit count. The sole survivor leads strictly after its first backup in this phase and receives every later vote, even on extension.
    pub(in crate::sampled) fn review(
        &self,
        completed: u32,
        budget: u32,
    ) -> ControlFlow<usize, u32> {
        if let Some(slot) = self.sole_survivor_slot() {
            // A failed proposal below the root can leave the cut in place without having credited that first vote.
            return if completed > self.start {
                Break(slot)
            } else {
                Continue(self.start + 1)
            };
        }
        // Check once after the next cut. Extensions can outlive the plan.
        Continue(if completed <= self.end && self.end < budget {
            self.end + 1
        } else {
            budget
        })
    }

    // Only the last pass before a cut affects the ranking. Paired estimates also need the previous mean on a partial last pass.
    pub(crate) fn cache_means(&self, completed: u32) -> bool {
        let width = if self.active.is_empty() {
            self.width
        } else {
            self.active.len() as u32
        };
        self.shared.is_some() || self.end.saturating_sub(completed) <= width
    }

    // Return the number of slots in the next pass. A barrier can only follow a complete pass. Both the tree and the frontier wait for all of its scores before advancing the schedule.
    pub(crate) fn round(&mut self, completed: u32, score: impl Fn(usize) -> f64) -> usize {
        if completed == self.end
            && let Some((keep, visits)) = self.plan.next()
        {
            if self.active.is_empty() {
                self.active.extend(0..self.width as usize);
            }
            // Randomize cutoff ties without consuming proposal or world seeds. Equal signed zeros therefore have equal chances too.
            self.ties.shuffle(&mut self.active);
            let ranked = eliminate(&mut self.active, keep as usize, |a, b| {
                score(b)
                    .partial_cmp(&score(a))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if let Some(shared) = &mut self.shared {
                shared.ranked |= ranked;
            }
            // Each finalist sees the same number of draws through every complete round. Distribute any remainder independently of rank.
            self.ties.shuffle(&mut self.active);
            self.start = self.end;
            self.end += visits;
        }
        if self.active.is_empty() {
            self.width as usize
        } else {
            self.active.len()
        }
    }

    pub(crate) fn index(&self, i: usize) -> Result<usize, Error> {
        if self.active.is_empty() {
            return Ok(i);
        }
        self.active
            .get(i)
            .copied()
            .ok_or(Error::InconsistentInformation)
    }

    pub(in crate::sampled) fn slot(
        &mut self,
        completed: u32,
        score: impl Fn(usize) -> f64,
    ) -> Result<usize, Error> {
        let kept = self.round(completed, score);
        self.index((completed - self.start) as usize % kept)
    }

    pub(crate) fn result<A>(&self, root: Outcome<A>) -> Finalists<A> {
        let slots = if self.active.is_empty() {
            (0..root.policy.len()).collect()
        } else {
            let mut slots = self.active.clone();
            slots.sort_unstable();
            slots
        };
        let shared = self.shared.as_ref().map(|r| r.snapshot(slots.len()));
        Finalists {
            root,
            slots,
            shared,
        }
    }
}
