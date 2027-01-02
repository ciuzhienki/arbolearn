//! Read a fixed visit winner without spending a simulation.

use super::{Error, Request, Rng, Tree};
use std::ops::ControlFlow::{self, Break, Continue};

type Recommendation<'a, S, A> = ControlFlow<(usize, A), Request<'a, S, A>>;

impl<S, A: Copy> Tree<S, A> {
    /// Return the current [best slot](crate::sampled::Outcome::best_slot) if it must still win after all remaining simulations in this budget succeed. The check cannot guarantee those simulations will succeed.
    ///
    /// Returns `None` before the first backup, while a request is pending, or when the visit counts and next selection do not prove the result. For sequential halving, reports only a sole survivor with at least one completed visit in its phase. Check again after [extending](Self::extend_to).
    ///
    /// Use this only to play the recommended slot. Finish the simulations for scores, training labels, policy sampling, or reuse of the full search. Even a visit that keeps the winner can change its value.
    ///
    /// Takes constant space. The check takes constant time for sequential halving and at most linear time in the root width for UCT. It leaves the tree and its random streams untouched.
    #[must_use]
    pub fn settled_slot(&self) -> Option<usize> {
        if self.completed == 0 || self.pending.is_some() {
            return None;
        }
        if let Some(plan) = &self.halving {
            return plan
                .review(self.completed, self.config.simulations)
                .break_value();
        }
        self.review().ok()?.break_value()
    }

    /// Request just enough simulation to play the [visit winner](crate::sampled::Outcome::best_slot). Return `Continue(request)` for the caller to [resolve](Self::resolve) or `Break((slot, action))` when the recommendation is final. Sequential halving stops after the first completed visit as sole survivor, or spends the full budget if several slots remain. For the elimination result use [`Self::finalists`].
    ///
    /// The check includes cached visits and needs no policy snapshot. It can save time when one action leads by many visits. Close races pay for the extra checks. The winner matches a successful full search on this budget, including ties. The incomplete counts and values can differ. For labels or scores, resume with [`Self::try_request`] until it returns `None`.
    ///
    /// In fixed coverage, ending one visit into a new round gives slot zero a strict visit lead regardless of rewards. To compare all proposals by return, finish a whole round or use [`crate::sampled::Outcome::best_mean_slot`] after a full search.
    ///
    /// # Errors
    ///
    /// As for [`Self::try_request`]. This can skip simulator errors that a full search would encounter. Skipping calls can also affect later work that shares a simulator or random stream.
    ///
    /// ```
    /// use arbolearn::{sampled::{Error, Tree, TreeConfig, Widening}, utility::Backup};
    /// use std::ops::ControlFlow::{Break, Continue};
    /// let config = TreeConfig { outcomes: Widening::ONE, ..TreeConfig::default() };
    /// let mut tree = Tree::new((), config, 5)?;
    /// let choice = loop {
    ///     match tree.try_recommend(|_, slot, _| Ok::<_, Error>(slot))? {
    ///         Break(winner) => break winner,
    ///         Continue(req) => {
    ///             let reward = f64::from(req.action == 0);
    ///             tree.resolve(Backup { reward, discount: 0. }, 0., None)?;
    ///         }
    ///     }
    /// };
    /// assert_eq!(choice, (0, 0));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn try_recommend<E: From<Error>>(
        &mut self,
        mut propose: impl FnMut(&S, usize, &mut Rng) -> Result<A, E>,
    ) -> Result<Recommendation<'_, S, A>, E> {
        loop {
            if let Some(seed) = self.pending {
                return Ok(Continue(self.request_for(seed)?));
            }
            if self.completed >= self.review_at {
                match self.review()? {
                    Break(slot) => {
                        let (action, _, _) = self
                            .nodes
                            .first()
                            .and_then(|n| n.actions.arm(slot))
                            .ok_or(Error::InconsistentInformation)?;
                        return Ok(Break((slot, action)));
                    }
                    Continue(next) => self.review_at = next,
                }
            }
            self.advance(self.review_at, &mut propose)?;
        }
    }

    // Either prove a winner or return the earliest visit at which a proof could succeed for this budget.
    fn review(&self) -> Result<ControlFlow<usize, u32>, Error> {
        let budget = self.config.simulations;
        let remaining = budget - self.completed;
        if remaining > 0
            && let Some(plan) = &self.halving
        {
            return Ok(plan.review(self.completed, budget));
        }
        if remaining > 0
            && let Some(width) = self.config.forced_first_width()
        {
            // settled_slot certifies the current winner too. If a rival
            // leads on mean, slot zero cannot catch it until its next vote.
            let ranks = self.policy().map(|m| (m.visits, m.mean));
            if self.completed > 0
                && (width == 1 || matches!(crate::root::first_max(ranks), Some((0, _))))
            {
                return Ok(Break(0));
            }
            // The budget itself ends at such a vote, so this fits in u32.
            return Ok(Continue(self.completed.div_ceil(width) * width + 1));
        }
        // The width on the second visit guarantees this many fresh slots.
        // Each has one vote. After k more visits the lead is at most k and must reach the remaining budget minus one to settle the winner.
        let opening = self.config.actions.width(1).min(budget as usize) as u32;
        let first = opening + (budget - opening) / 2;
        if self.completed < first {
            return Ok(Continue(first));
        }
        let ranks = self.policy().map(|m| (m.visits, m.mean));
        let (best, (visits, _), rival) = if remaining > 1 {
            crate::root::first_with_rival(ranks, 0, |&(n, _)| n)
        } else {
            crate::root::first_max(ranks).map(|(i, v)| (i, v, 0))
        }
        .ok_or(Error::InconsistentInformation)?;
        if remaining == 0 {
            return Ok(Break(best));
        }

        // A simulation changes the gap by at most one and spends one vote. A tie can flip on mean, but we can predict the very next vote.
        let later = remaining - 1;
        if later > 0 {
            let gap = visits - rival;
            if gap > remaining {
                return Ok(Break(best));
            }
            if gap < later {
                return Ok(Continue(self.completed + (later - gap).div_ceil(2)));
            }
        }

        // Use the real schedule and a copy of its random stream. On the last vote all untouched rivals keep their current ranks.
        let root = self.nodes.first().ok_or(Error::InconsistentInformation)?;
        let next = root.next_slot(&self.config, true, &mut self.rng.clone());
        if next == best {
            return Ok(Break(best));
        }
        let count = root.actions.arm(next).map_or(0, |(_, n, _)| n);
        Ok(if visits > rival.max(count + 1) + later {
            Break(best)
        } else {
            Continue(self.completed + 1)
        })
    }
}
