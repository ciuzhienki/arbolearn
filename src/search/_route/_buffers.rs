//! Routing and backup storage used only while a call to the search is in progress.

use super::{Packet, Scratch};
use crate::alloc::Waterfill;
use crate::search::{Environment, Immediate, Path, Pruning, Search};
use std::collections::HashMap;

type Edge = (u32, u32);

/// Keep short packets contiguous. Beyond this many distinct edges, repeated linear searches would make a wide packet quadratic.
const LINEAR: usize = 16;

#[derive(Debug, Default)]
struct Counts {
    short: Vec<(Edge, u32)>,
    wide: HashMap<Edge, u32>,
}

/// The key survives growth of a node's statistics block during routing.
#[derive(Debug, Default)]
pub(in crate::search) struct Absorbed(Option<Box<Counts>>);

impl Absorbed {
    pub(in crate::search) fn clear(&mut self) {
        if let Some(counts) = &mut self.0 {
            counts.short.clear();
            counts.wide.clear();
        }
    }

    /// Claim up to `offered` visits from the child's lead over this edge. Earlier paths in this packet may have used part of that lead.
    pub(super) fn claim(&mut self, edge: Edge, lead: u64, offered: u32) -> u32 {
        if lead == 0 || offered == 0 {
            return 0;
        }
        let counts = self.0.get_or_insert_with(Box::default);
        let take = |used: &mut u32| {
            let left = lead.saturating_sub(u64::from(*used));
            let caught = offered.min(u32::try_from(left).unwrap_or(u32::MAX));
            *used += caught;
            caught
        };
        if counts.wide.is_empty() {
            if let Some((_, used)) = counts.short.iter_mut().find(|(at, _)| *at == edge) {
                return take(used);
            }
            if counts.short.len() < LINEAR {
                let mut used = 0;
                take(&mut used);
                counts.short.push((edge, used));
                return used;
            }
            counts.wide.extend(counts.short.drain(..));
        }
        take(counts.wide.entry(edge).or_default())
    }
}

/// A snapshot can start with empty buffers even when evaluation requests are pending.
/// Paths, their held visits, and the active root schedule belong to the search itself.
#[derive(Debug)]
pub(in crate::search) struct Buffers<G: Environment> {
    pub(in crate::search) waterfill: Waterfill,
    pub(in crate::search) allocation: Option<Box<Scratch>>,
    pub(in crate::search) single_units: Vec<(u32, u32)>,
    /// Packet continuations. Keep capacity, never game states, between steps.
    pub(in crate::search) packet: Option<Box<Packet<G>>>,
    /// The path being routed.
    pub(in crate::search) stack: Vec<(u32, u32)>,
    /// Visits absorbed in a packet per edge, named by node and edge index.
    pub(in crate::search) absorbed: Absorbed,
    /// Only the first `immediate_len` results need backup. The rest keep their path buffers.
    pub(in crate::search) immediate: Vec<Immediate<G::Utility>>,
    pub(in crate::search) immediate_len: usize,
    pub(in crate::search) pruning: Pruning,
    pub(in crate::search) outcomes: Vec<(G::Action, f64)>,
    /// Probability, value and completed visits for each valued chance outcome.
    pub(in crate::search) chance_values: Vec<(f64, G::Utility, u64)>,
    /// Worst and best bounds before and after narrowing in games with more than four players.
    pub(in crate::search) boxes: Vec<(f64, f64)>,
}

impl<G: Environment> Buffers<G> {
    pub(in crate::search) fn new(outcomes: Vec<(G::Action, f64)>) -> Self {
        Self {
            waterfill: Waterfill::new(),
            allocation: None,
            single_units: Vec::new(),
            packet: None,
            stack: Vec::new(),
            absorbed: Absorbed::default(),
            immediate: Vec::new(),
            immediate_len: 0,
            pruning: Pruning::default(),
            outcomes,
            chance_values: Vec::new(),
            boxes: Vec::new(),
        }
    }
}

impl<G: Environment> Clone for Buffers<G> {
    fn clone(&self) -> Self {
        Self::new(Vec::new())
    }
}

impl<G: Environment> Search<G> {
    /// Releases reusable routing, backup, and evaluation buffers, including those of closed requests.
    ///
    /// The graph, root schedule, and outstanding tokens stay valid. Use this between bursts of work after a large packet or a deep path. Later steps can allocate them again.
    pub fn release_scratch(&mut self) {
        self.buffers = Buffers::new(Vec::new());
        self.store.release_scratch();
        self.root_pending = std::sync::OnceLock::new();
        if self.drained() {
            self.paths = Vec::new();
            self.free_paths = Vec::new();
        } else {
            // Live tokens embed their slot. Leave the free list and slot numbers in place.
            for path in &mut self.paths {
                if path.request.is_none() {
                    *path = Path::default();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Absorbed, LINEAR};

    #[test]
    fn visits_are_charged_once_across_both_representations() {
        let mut visits = Absorbed::default();
        assert_eq!(visits.claim((0, 0), 0, 12), 0);
        assert!(visits.0.is_none());
        for width in [1, LINEAR, LINEAR + 1, 1024, 3, LINEAR + 9] {
            visits.clear();
            for id in 0..width as u32 {
                let key = (id / 3, id % 3);
                assert_eq!(visits.claim(key, 7, 3), 3);
                assert_eq!(visits.claim(key, 7, 2), 2);
            }
            assert_eq!(visits.0.as_ref().unwrap().wide.is_empty(), width <= LINEAR);
            for id in (0..width as u32).rev() {
                let key = (id / 3, id % 3);
                assert_eq!(visits.claim(key, 7, 9), 2);
                assert_eq!(visits.claim(key, 7, 1), 0);
                assert_eq!(visits.claim(key, 6, 1), 0);
                assert_eq!(visits.claim(key, u64::MAX, 11), 11);
            }
        }
    }
}
