//! Borrow the root schedule and its current shortlist without copying the graph.

use super::{Environment, Halving, RootPolicy, Search, Utility};
use crate::search::_store::Store;

/// A read-only snapshot of sequential halving at the root.
///
/// The shortlist directs *allocation*. Play compares the original candidates by completed new visits, breaking ties by score. Proofs can override that comparison. Training targets can still give weight to eliminated actions.
#[derive(Clone, Copy, Debug)]
pub struct HalvingView<'a, A, U> {
    root: u32,
    store: &'a Store<A, U>,
    state: &'a Halving,
}

impl<'a, A: Copy, U: Utility> HalvingView<'a, A, U> {
    pub(in crate::search) fn new<G: Environment<Action = A, Utility = U>>(
        search: &'a Search<G>,
    ) -> Option<Self> {
        let state = search.halving.as_deref()?;
        if search.root_support_len() == 0
            || matches!(search.spec.root, RootPolicy::Halving { candidates: 0 })
        {
            return None;
        }
        Some(Self {
            root: search.root,
            store: &search.store,
            state,
        })
    }

    /// The planned (round width, cumulative new visits per survivor) pairs. A partial last round may be narrower than the shortlist. Pruning, saturation, and early termination can also change actual allocations.
    #[must_use]
    pub fn schedule(&self) -> &'a [(usize, u32)] {
        &self.state.phases
    }

    /// Zero-based phase of the last allocation, initially zero. Equals the schedule length if there is no further quota. A filled phase remains current until routing advances it with no requests in flight.
    #[must_use]
    pub fn phase_index(&self) -> usize {
        self.state.phase.min(self.schedule().len())
    }

    /// Current cumulative quota for each survivor, including pending visits. There is no quota when sharing unused visits past the last phase.
    #[must_use]
    pub fn quota(&self) -> Option<u32> {
        self.schedule().get(self.phase_index()).map(|&(_, q)| q)
    }

    /// The intended shortlist width while the first round selects survivors.
    /// The previous shortlist is visible until routing resumes after the round.
    /// See [`Config::reconsider`](crate::search::Config::reconsider).
    #[must_use]
    pub fn pending_cut(&self) -> Option<usize> {
        self.state.admission.map(|(width, _)| width)
    }

    /// All initially sampled actions, in root edge order. Scans the root once.
    pub fn candidates(&self) -> impl Iterator<Item = A> + Clone + 'a {
        let (store, root) = (self.store, self.root);
        self.state
            .candidate
            .iter()
            .enumerate()
            .filter(|&(_, &included)| included)
            .filter_map(move |(edge, _)| store.action(root, edge as u32))
    }

    /// Number of actions still on the shortlist, in constant time.
    #[must_use]
    pub fn survivor_count(&self) -> usize {
        self.state.survivors.len()
    }

    /// The current shortlist, in unspecified order. Proofs may remove an action on the next routing step. Saturated actions can remain listed.
    pub fn survivors(&self) -> impl Iterator<Item = A> + Clone + 'a {
        let (store, root) = (self.store, self.root);
        self.state
            .survivors
            .iter()
            .filter_map(move |&edge| store.action(root, edge))
    }
}

impl<G: Environment> Search<G> {
    pub(in crate::search) fn survivor_scores(&self) -> Vec<(G::Action, f64)> {
        let Some(h) = self.halving.as_deref() else {
            return vec![];
        };
        let mut scores = vec![0.; h.base.len()];
        let mut edges = h.survivors.clone();
        let order = self.write_root_values(
            edges.iter().copied(),
            &mut super::Completed::default(),
            &mut scores,
        );
        edges.sort_unstable_by(|&a, &b| order.rank(&h.base, &scores, a, b));
        order.display(&h.base, edges.iter().copied(), &mut scores);
        edges
            .into_iter()
            .filter_map(|e| Some((self.store.action(self.root, e)?, *scores.get(e as usize)?)))
            .collect()
    }
}
