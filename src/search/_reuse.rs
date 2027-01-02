//! Starting a search, cancelling requests and reusing the graph after a move.

use super::_store::{Kind, NONE, Store};
use super::{Environment, Error, Search, Spec, Statistics, Token};
use crate::game::{Game, Step};

impl<G: Environment> Search<G> {
    /// Starts a search with the given inputs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::HalvingWithoutBudget`] for halving without a budget, [`Error::InvalidExploration`] for negative exploration strength or non-finite parameters of the selected index rule, confidence bound or Gumbel transform, and [`Error::NotDrained`] while requests are in flight.
    pub fn begin(&mut self, spec: Spec<G::Action>) -> Result<(), Error> {
        spec.validate(&self.config)?;
        if !self.drained() {
            return Err(Error::NotDrained);
        }
        let mut spec = spec;
        match spec.statistics {
            Statistics::Reset => {
                self.store.reset_statistics();
                self.noise = super::_backup::Residuals::default();
            }
            Statistics::Keep => {}
            Statistics::Extend => {
                let kept = self.store.completed_below(self.root);
                let kept = u32::try_from(kept).unwrap_or(u32::MAX);
                spec.budget = spec.budget.map(|b| b.saturating_sub(kept));
            }
        }
        self.prepare_exclusions(&mut spec.exclude);
        let changed_mask = self.spec.exclude != spec.exclude;
        self.spec = spec;
        self.halving = None;
        self.finished = None;
        self.node_limit_hit = false;
        self.open_epoch = 0;
        // The root history and edge order have not changed since construction, evaluation, or advance.
        if changed_mask {
            self.mark_root();
        }
        let len = self.store.node(self.root).map_or(0, |n| n.len) as usize;
        self.root_new.clear();
        self.root_new.resize(len, 0);
        self.total_new = 0;
        self.checkpoints = None;
        Ok(())
    }

    /// Withdraws one request, returning its visit to the budget and releasing any visits held on its path. A root request costs no visit. All other tokens stay valid, and the same leaf can be requested again.
    ///
    /// # Errors
    ///
    /// Returns [`Error::StaleToken`] after a generation change or [`Error::UnknownToken`] for any other invalid token, including one already withdrawn. Rejection leaves the search unchanged.
    pub fn cancel_request(&mut self, token: Token) -> Result<(), Error> {
        self.requested_leaf(token)?;
        self.withdraw(token.index);
        Ok(())
    }

    /// Abandons every request in flight and starts a new generation, so that late results are rejected. As with [`Self::cancel_request`], withdrawn visits return to the budget and their leaves remain available for retry.
    pub fn cancel(&mut self) {
        for index in 0..self.paths.len() {
            if self.paths.get(index).is_some_and(|p| p.request.is_some()) {
                self.withdraw(u32::try_from(index).unwrap_or(NONE));
            }
        }
        debug_assert!(self.drained());
        self.generation = self.generation.wrapping_add(1);
    }

    fn withdraw(&mut self, index: u32) {
        let path = self.close_path(index);
        // Only the first edge claimed a visit at the root. Later edges can revisit it through a cycle.
        if let Some(&(_, edge)) = path.steps.first() {
            if let Some(new) = self.root_new.get_mut(edge as usize) {
                *new -= 1;
            }
            self.total_new -= 1;
            self.in_flight -= 1;
        }
        for &(node, edge) in &path.steps {
            if let Some(flight) = self
                .store
                .stat(node, edge)
                .and_then(|i| self.store.stats.flight.get_mut(i))
            {
                *flight -= 1;
            }
        }
        self.recycle_path(index, path);
        if self.node_limit_hit {
            self.check_budget();
        }
    }

    /// Starts a new generation on a drained graph, after moving it to the next root.
    pub(super) fn reset_root(&mut self) {
        self.paths.clear();
        self.free_paths.clear();
        self.root_pending.take();
        self.generation = self.generation.wrapping_add(1);
        self.halving = None;
        self.finished = None;
        self.node_limit_hit = false;
        self.open_epoch = 0;
        let len = self.store.node(self.root).map_or(0, |n| n.len) as usize;
        self.root_new.clear();
        self.root_new.resize(len, 0);
        self.total_new = 0;
        self.checkpoints = None;
        self.spec.exclude.clear();
        self.mark_root();
    }
}

impl<G: Game> Search<G> {
    /// Moves the root to the child of `action`, keeping the part of the graph reachable from it and dropping the rest; the next [`Search::begin`] decides whether its statistics survive.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotDrained`] while requests are in flight, which [`Search::cancel`] ends, [`Error::UnknownAction`] for an action that is not legal at the root, and [`Error::IllegalAction`] for one that the path check of the root state refuses; the search is unchanged in every case. An action that ends the game on this path, as a draw by repetition does, leaves a terminal root with its utilities.
    pub fn advance(&mut self, action: G::Action) -> Result<(), Error> {
        if !self.drained() {
            return Err(Error::NotDrained);
        }
        let len = self.store.node(self.root).map_or(0, |n| n.len);
        let child = if len == 0
            && self
                .store
                .node(self.root)
                .is_some_and(|n| n.kind == Kind::Awaiting)
        {
            // A root that routing created and no evaluation reached has no edges yet; its state lists them.
            let mut legal = Vec::new();
            self.root_state.legal_actions(&mut legal);
            if !legal.contains(&action) {
                return Err(Error::UnknownAction);
            }
            None
        } else {
            let edge = self.root_edge(action).ok_or(Error::UnknownAction)?;
            self.store
                .stat(self.root, edge)
                .and_then(|i| self.store.stats.child.get(i).copied())
                .filter(|&c| c != NONE)
        };
        let mut next = self.root_state.clone();
        match next.try_play(action) {
            Step::Illegal => return Err(Error::IllegalAction),
            Step::Terminal(u) => {
                self.path_answer();
                // The state cannot classify itself as the end of this path, so the root says it.
                next.play(action);
                let mut store = Store::new();
                store.range = self.store.range;
                store.variance = self.store.variance;
                self.root = store.push(Kind::Terminal, 0, u, &[]);
                self.store = store;
            }
            Step::Legal => {
                // An edge without a child may still lead to a node that another path created.
                let child = child.or_else(|| next.key().and_then(|k| self.store.find(k)));
                self.store = match child {
                    Some(c) => self.store.compact(c).0,
                    None => {
                        let mut fresh = Self::initial_store(
                            &next,
                            self.config,
                            &mut self.buffers.outcomes,
                            None,
                        );
                        // A path answer may have turned bounds off; the fresh store keeps that.
                        if fresh.range != self.store.range {
                            fresh.shared_bounds = false;
                            fresh.range = fresh.range.and(self.store.range);
                        }
                        fresh.after(&self.store)
                    }
                };
                self.root = 0;
            }
        }
        self.root_state = next;
        self.reset_root();
        Ok(())
    }
}
