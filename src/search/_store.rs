//! The graph store: nodes, the static edges of each node, and the statistics of the edges that received a visit.
//!
//! The static part of a node is a slice of actions and priors, sorted by decreasing prior once the node is evaluated. Statistics exist only for touched edges, in an append-only block per node that moves to the next power-of-two size class when it fills, so the slot of an edge never changes. See `docs/design/graph.md`.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use crate::game::{Player, Utility};

mod _blocks;
mod _bounds;
mod _chance;
mod _keys;
mod _path;
mod _policy;
#[cfg(test)]
mod _policy_tests;
mod _reuse;
#[cfg(test)]
mod _reuse_tests;
mod _slots;
mod _spread;

use _keys::{Key, KeyHasher};
pub use _spread::Parts;

/// The absent index.
pub const NONE: u32 = u32::MAX;

/// What a node is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Created and waiting for its evaluation.
    Awaiting,
    /// Evaluated; its player chooses among its edges.
    Decision,
    /// Nature chooses among its edges, the outcomes, with the probabilities stored as their priors; `eval` holds the afterstate value when [`Node::afterstate`] says so.
    Chance,
    /// The game is over; `eval` holds the utilities.
    Terminal,
}

/// An append-only block of statistics. Its capacity is the smallest power of two covering the occupied slots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Block {
    pub off: u32,
    pub len: u32,
}

impl Block {
    fn class(self) -> u8 {
        (u32::BITS - self.len.saturating_sub(1).leading_zeros()) as u8
    }
}

/// Decision priors are either a shared value or a slice of the prior arena. Chance nodes use their exact probabilities directly.
#[derive(Clone, Copy, Debug)]
enum Priors {
    Uniform(f32),
    Policy(u32),
    Outcomes(u32),
}

/// One node of the graph.
#[derive(Clone, Debug)]
pub struct Node<U> {
    pub kind: Kind,
    pub player: Player,
    /// The evaluation, or the utilities of a terminal.
    pub eval: U,
    /// Cached estimate before any proof. Recomputed from the evaluation and visited edges on backup.
    pub mean: U,
    /// `1 + sum_a N(a)`, counting the evaluation as one visit beyond even a full `u32` budget. A chance node without an afterstate value counts `sum_a N(a)`.
    pub count: u64,
    /// The first static edge.
    pub edges: u32,
    /// The number of static edges.
    pub len: u32,
    /// The sum of the priors of untouched edges, as stored: the rounded priors need not sum to one.
    pub untouched_mass: f64,
    /// Offset of the edge-to-slot table, or [`NONE`] while touched edges form a prefix in order.
    slots: u32,
    pub stats: Block,
    /// Whether this search has counted a visit to the node.
    pub visited: bool,
    /// A second incoming edge can change this node without visiting its first parent.
    pub shared: bool,
    /// The slot of the request for this node, or [`NONE`] when no request is in flight.
    pub pending: u32,
    /// Whether nature moves at the node: a chance node, or one awaiting the evaluation of its afterstate value.
    pub chance: bool,
    /// Whether `eval` is a chance afterstate prediction. Retained at a model cutoff for replay.
    pub afterstate: bool,
    /// The evaluator supplied a proof, including the move at a decision, without expanding the children.
    pub certified: bool,
    /// A live prediction at a fixed model horizon. Its return stays fixed here, but the estimate still contributes to residual scaling.
    pub bootstrap: bool,
    priors: Priors,
}

impl<U: Copy> Node<U> {
    fn new(kind: Kind, player: Player, eval: U, edges: u32, len: u32) -> Self {
        Self {
            kind,
            player,
            eval,
            mean: eval,
            count: 1,
            edges,
            len,
            untouched_mass: 0.0,
            slots: NONE,
            stats: Block { off: NONE, len: 0 },
            visited: false,
            shared: false,
            pending: NONE,
            chance: false,
            afterstate: false,
            certified: false,
            bootstrap: false,
            priors: Priors::Uniform(0.0),
        }
    }
}

impl<U> Node<U> {
    /// The common prior when every edge stores the same weight.
    pub fn uniform_prior(&self) -> Option<f64> {
        match self.priors {
            Priors::Uniform(p) => Some(f64::from(p)),
            _ => None,
        }
    }
}

/// The bounds of the exact value of a node, kept beside the nodes only when the game declares a utility range, so that a game without one pays no memory for them.
#[derive(Clone, Copy, Debug)]
pub struct Bound<U> {
    /// The endpoints worst and best for player 0.
    pub lo: U,
    pub hi: U,
    /// The length of the proof once the node is exact: zero for a terminal, otherwise one more than the length of the child that proves it.
    pub proof: u32,
    /// The edge that proves an exact decision node, or [`NONE`].
    pub proof_edge: u32,
    /// The bound epoch at which the bounds of this node were last recomputed: while the epoch stays, recomputing them again gives the same bounds.
    pub seen: u32,
    /// The bound epoch at which routing last found no pruned or frozen edges with full support.
    pub quiet: u32,
}

/// Statistics of touched edges, as parallel arrays.
#[derive(Clone, Debug, Default)]
pub struct Stats<U> {
    /// The local index of the edge in the static slice of its node.
    pub edge: Vec<u32>,
    /// Completed visits `N(a)`, which may span several budgets under reuse.
    pub visits: Vec<u64>,
    /// Visits in flight, including unplaced visits held across multiple packets.
    pub flight: Vec<u64>,
    /// The child value used in the sum of the parent, `Q_cached(a)`.
    pub q: Vec<U>,
    /// The child node, or [`NONE`].
    pub child: Vec<u32>,
    /// The reward and the discount of each edge while the game pays rewards, and empty otherwise.
    pub reward: Vec<(U, f64)>,
    /// Free blocks by size class.
    free: Vec<Vec<u32>>,
}

/// The whole graph.
#[derive(Clone, Debug)]
pub struct Store<A, U> {
    pub nodes: Vec<Node<U>>,
    pub actions: Vec<A>,
    /// The priors of nonuniform decisions in decreasing order within each slice.
    priors: Vec<f32>,
    /// Only nodes touched out of order need a table from static edges to statistics slots.
    slot: Vec<u32>,
    pub stats: Stats<U>,
    /// The node of each key.
    table: HashMap<Key, u32, BuildHasherDefault<KeyHasher>>,
    /// Scratch space for sorting the edges of an evaluated node.
    pairs: Vec<(f32, A)>,
    order_key: Option<u64>,
    /// Results of path-dependent terminals keyed by node and edge index.
    pub path: HashMap<(u32, u32), _path::PathResults<U>>,
    /// The probabilities of the outcomes of chance nodes in double precision, which an exact expectation needs. Empty in a game without chance.
    pub probabilities: Vec<f64>,
    /// Two corners of the box of utilities that the game declares, the worst of every player in the first and the best in the second, as [`Utility::from_coordinates`] builds them; `None` turns bounds off.
    pub range: Option<(U, U)>,
    /// The constant sum of the utilities of all players, when the type fixes it or the game declares it; it narrows every box (`docs/design/details/bounds-algebra.md`, constant sum).
    pub sum: Option<f64>,
    /// Whether edges carry rewards and discounts, as [`crate::game::Game::REWARDS`] says.
    pub rewards: bool,
    /// A model reward can overflow on a finite child. Check new paths and keep means in range on replay.
    pub guard_returns: bool,
    /// Enclose rounding errors in the bounds of rewards and lotteries.
    pub enclose: bool,
    /// The bounds in node order, or one shared copy of the initial range.
    pub bounds: Vec<Bound<U>>,
    /// All nodes are ordinary decisions with the same open bounds.
    pub shared_bounds: bool,
    /// A counter that grows whenever the bounds of a node change or a node starts with bounds narrower than the declared range; the bounds of a node and the edges they prune depend on nothing else, so work stamped with the current epoch need not be redone (`docs/design/bounds.md`, pruning and stopping).
    pub bound_epoch: u32,
    /// Whether nodes keep the variance of their values, as [`crate::search::Config::variance`] says.
    pub variance: bool,
    /// The parts of the variance of every node, one entry per player in node order, while `variance` holds.
    pub spreads: Vec<Parts>,
}

impl<A: Copy, U: Utility> Store<A, U> {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            actions: Vec::new(),
            priors: Vec::new(),
            slot: Vec::new(),
            stats: Stats {
                edge: Vec::new(),
                visits: Vec::new(),
                flight: Vec::new(),
                q: Vec::new(),
                reward: Vec::new(),
                child: Vec::new(),
                free: Vec::new(),
            },
            table: HashMap::default(),
            pairs: Vec::new(),
            order_key: None,
            path: HashMap::new(),
            probabilities: Vec::new(),
            range: None,
            sum: None,
            rewards: false,
            guard_returns: false,
            enclose: false,
            bounds: Vec::new(),
            shared_bounds: false,
            bound_epoch: 1,
            variance: false,
            spreads: Vec::new(),
        }
    }

    /// Adds a node with the given actions, which receive priors when the node is evaluated; returns its index.
    pub fn push(&mut self, kind: Kind, player: Player, eval: U, actions: &[A]) -> u32 {
        // A terminal is exact; any other node starts with the declared range.
        if kind == Kind::Terminal {
            self.split_bounds();
        }
        if let Some(range) = self.range
            && (!self.shared_bounds || self.bounds.is_empty())
        {
            let (lo, hi) = if kind == Kind::Terminal {
                (eval, eval)
            } else {
                range
            };
            self.bounds.push(Bound {
                lo,
                hi,
                proof: 0,
                proof_edge: NONE,
                seen: 0,
                quiet: 0,
            });
            // Through an edge with a reward, even a node at the declared range can narrow its parent, whose edges without a child count as the range itself.
            if kind == Kind::Terminal || self.rewards {
                self.bump_bounds();
            }
        }
        if self.variance {
            self.spreads
                .extend((0..U::PLAYERS).map(|_| Parts::default()));
        }
        let index = u32::try_from(self.nodes.len()).unwrap_or(NONE);
        let edges = u32::try_from(self.actions.len()).unwrap_or(NONE);
        self.actions.extend_from_slice(actions);
        self.nodes.push(Node::new(
            kind,
            player,
            eval,
            edges,
            u32::try_from(actions.len()).unwrap_or(0),
        ));
        index
    }

    /// A tree without a key index cannot have a transposition or cycle.
    pub fn has_keys(&self) -> bool {
        !self.table.is_empty()
    }

    /// The node of a key, if one exists.
    pub fn find(&self, key: u128) -> Option<u32> {
        self.table.get(&Key(key)).copied()
    }

    /// Records the key of a node.
    pub fn register(&mut self, n: u32, key: u128) {
        self.table.insert(Key(key), n);
    }

    /// The visits of a node in the current search: zero before its first visit, otherwise one for its evaluation, if it has one, plus its completed edge visits.
    pub fn visits_in_search(&self, n: u32) -> u64 {
        self.node(n)
            .filter(|node| node.visited && matches!(node.kind, Kind::Decision | Kind::Chance))
            .map_or(0, |node| node.count)
    }

    /// The visits that a node counts for its own evaluation: one, except for a chance node without an afterstate value.
    pub fn own_visits(&self, n: u32) -> u64 {
        self.node(n).map_or(0, |node| {
            u64::from(!(node.kind == Kind::Chance && !node.afterstate))
        })
    }

    /// The sum of completed visits on outgoing edges, excluding the node's own evaluation when present.
    pub fn completed_below(&self, n: u32) -> u64 {
        self.visits_in_search(n).saturating_sub(self.own_visits(n))
    }

    pub fn node(&self, n: u32) -> Option<&Node<U>> {
        self.nodes.get(n as usize)
    }

    pub fn node_mut(&mut self, n: u32) -> Option<&mut Node<U>> {
        self.nodes.get_mut(n as usize)
    }

    /// The range of the static edges of a node in the static arrays.
    pub fn edge_range(&self, n: u32) -> std::ops::Range<usize> {
        self.node(n).map_or(0..0, |node| {
            node.edges as usize..(node.edges + node.len) as usize
        })
    }

    /// The prior of an edge; at a chance node, the probability of the outcome rounded to single precision, which [`Store::probability`] gives exactly.
    pub fn prior(&self, n: u32, edge: u32) -> f64 {
        f64::from(self.probability(n, edge) as f32)
    }

    /// The probability at the precision used to store the distribution.
    pub fn probability(&self, n: u32, edge: u32) -> f64 {
        let Some(node) = self.node(n).filter(|node| edge < node.len) else {
            return 0.0;
        };
        match node.priors {
            Priors::Uniform(p) => f64::from(p),
            Priors::Policy(start) => self
                .priors
                .get((start + edge) as usize)
                .map_or(0.0, |&p| f64::from(p)),
            Priors::Outcomes(start) => self
                .probabilities
                .get((start + edge) as usize)
                .copied()
                .unwrap_or(0.0),
        }
    }

    /// A complete decision prior in stored order. Evaluation guarantees positive total mass.
    pub fn decision_priors(&self, n: u32) -> Option<Vec<f64>> {
        let node = self.node(n).filter(|node| node.kind == Kind::Decision)?;
        let len = node.len as usize;
        match node.priors {
            Priors::Uniform(p) => Some(vec![f64::from(p); len]),
            Priors::Policy(start) => {
                let start = start as usize;
                let priors = self.priors.get(start..start + len)?;
                Some(priors.iter().copied().map(f64::from).collect())
            }
            Priors::Outcomes(_) => None,
        }
    }

    pub fn action(&self, n: u32, edge: u32) -> Option<A> {
        let start = self.node(n)?.edges;
        self.actions.get((start + edge) as usize).copied()
    }

    /// Look up an action in its node's contiguous slice without reading any statistics.
    pub(super) fn find_edge(&self, node: u32, action: A) -> Option<u32>
    where
        A: PartialEq,
    {
        let actions = self.actions.get(self.edge_range(node))?;
        u32::try_from(actions.iter().position(|a| *a == action)?).ok()
    }

    /// The global statistics index of a touched edge.
    pub fn stat(&self, n: u32, edge: u32) -> Option<usize> {
        let node = self.node(n)?;
        Some(node.stats.off as usize + self.local_slot(node, edge)?)
    }

    /// The slot within a node stays fixed when its statistics block moves.
    pub(super) fn local_slot(&self, node: &Node<U>, edge: u32) -> Option<usize> {
        let slot = _slots::lookup(&self.slot, node.slots, node.len, edge)?;
        (slot < node.stats.len).then_some(slot as usize)
    }

    /// The value `V(n)`: the utilities of a terminal or of an exact node, or the visit-weighted mean of the evaluation and the cached child values.
    ///
    /// An exact node reports its proven value, as a terminal does, because it absorbs the visits that reach it and its parent adds its value once per visit.
    pub fn value(&self, n: u32) -> U {
        let Some(node) = self.node(n) else {
            return U::zero();
        };
        if !self.shared_bounds
            && matches!(node.kind, Kind::Decision | Kind::Chance)
            && let Some(b) = self.bound(n)
            && Self::closed(b)
        {
            return b.lo;
        }
        node.mean
    }

    pub(super) fn release_scratch(&mut self) {
        self.pairs = Vec::new();
    }
}
