//! UCT on generated actions with an explicit simulator request for every new successor.

use super::{_bandit::Bandit, _math::Math, Backup, Continuation, Error, Move, Outcome, Rng, index};
use super::{
    _schedule::{Halving, RoundSums, Worlds},
    Finalists, RootSchedule,
};
use std::num::NonZeroU32;

mod _plan;
mod _settled;
#[cfg(test)]
mod _tests;

/// How many draws to admit by the next visit. Draws are separate slots even when they coincide.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Widening {
    /// Admit up to `ceil(sqrt(t))` slots on visit `t`. A [halving root](TreeConfig::check_halving) fixes its action width from the initial budget before the first visit.
    #[default]
    Sqrt,
    /// Draw until the given number of slots is available, then reuse them.
    Fixed(NonZeroU32),
    /// Make a fresh draw on every visit. On outcomes this evaluates only one step, without caching successors.
    Always,
}

impl Widening {
    /// Cache exactly one outcome per action for deterministic dynamics.
    pub const ONE: Self = Self::Fixed(NonZeroU32::MIN);

    fn width(self, visits: u32) -> usize {
        match self {
            Self::Sqrt => crate::alloc::sqrt_width(u64::from(visits)) as usize,
            Self::Fixed(n) => n.get() as usize,
            Self::Always => usize::MAX,
        }
    }

    /// Number of draws after `visits` to one UCT decision or one action's
    /// outcomes. Repeated draws count separately. A halving root instead
    /// freezes its action menu as described by [`TreeConfig::check_halving`].
    #[must_use]
    pub fn draws(self, visits: u32) -> u32 {
        // A visit opens at most one slot. Square-root widening can increase
        // by at most one each time, so the final limit is always attainable.
        self.width(visits.saturating_sub(1)).min(visits as usize) as u32
    }
}

/// Limits for [`Tree`]. Action widening counts visits to the decision. Outcome widening counts visits to the chosen action alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeConfig {
    pub simulations: u32,
    pub max_depth: u32,
    pub exploration: f64,
    pub actions: Widening,
    pub outcomes: Widening,
    /// Initial root coverage and the choice of simulator seeds.
    pub schedule: RootSchedule,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            simulations: 128,
            max_depth: 32,
            exploration: super::DEFAULT_EXPLORATION,
            actions: Widening::Sqrt,
            outcomes: Widening::Sqrt,
            schedule: RootSchedule::default(),
        }
    }
}

impl TreeConfig {
    pub(crate) fn caches_outcomes(self) -> bool {
        self.actions != Widening::Always && self.outcomes != Widening::Always
    }

    // Count the same decision nodes even when the planner can omit storing successors that no visit uses again.
    pub(crate) fn keeps_decision(self, depth: usize, discount: f64) -> bool {
        depth < self.max_depth as usize && discount > 0. && self.caches_outcomes()
    }

    /// # Errors
    ///
    /// Requires positive limits and a finite, nonnegative exploration coefficient.
    /// More than one initial UCT round requires a fixed action width.
    /// For sequential halving call [`Self::check_halving`] instead.
    pub fn check(self) -> Result<(), Error> {
        super::check_uct(self.simulations, self.max_depth, self.exploration)?;
        self.schedule.check(self.actions)
    }
}

/// Simulate this action once. Use the supplied seed for random dynamics. A depth of one means the successor of the root.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a, S, A> {
    pub state: &'a S,
    pub action: A,
    pub seed: u64,
    pub depth: u32,
}

/// A single-agent tree for a fully observed generative model. Cache the state and any policy prediction in `S`. Neither the state nor the actions require hash keys. A new outcome gets one value evaluation. Further visits descend through the same edge with its original reward and discount.
///
/// [`Self::request`] handles cached simulations and pauses on the first unknown successor. Respond once with [`Self::resolve`]. Independent trees can wait for the same batch of neural predictions. Keep the model and the proposal distribution fixed within a tree. Use [`super::Session`] for beliefs or simultaneous moves.
///
/// ```
/// use arbolearn::{sampled::{Tree, TreeConfig, Widening}, utility::Backup};
/// let config = TreeConfig { outcomes: Widening::ONE, ..TreeConfig::default() };
/// let mut tree = Tree::new(0.6, config, 13)?;
/// while let Some(input) = tree.request(|_, rng| rng.open01())? {
///     let reward = 1. - (input.action - input.state).abs();
///     tree.resolve(Backup { reward, discount: 0. }, 0., None)?;
/// }
/// let out = tree.outcome().unwrap();
/// assert_eq!(out.policy.len(), 12);
/// assert_eq!(tree.completed(), config.simulations);
/// # Ok::<(), arbolearn::sampled::Error>(())
/// ```
pub struct Tree<S, A> {
    config: TreeConfig,
    nodes: Vec<Node<S, A>>,
    path: Vec<Step<A>>,
    rng: Rng,
    worlds: Worlds,
    sums: Option<RoundSums>,
    halving: Option<Box<Halving>>,
    pending: Option<u64>,
    completed: u32,
    sampled: u32,
    review_at: u32,
    edges: usize,
}

struct Node<S, A> {
    state: S,
    actions: Bandit<A, Links>,
}

impl<S, A: Copy> Node<S, A> {
    fn new(state: S) -> Self {
        Self {
            state,
            actions: Bandit::with_links(None, false, Math::Native),
        }
    }

    #[inline]
    fn next_slot(&self, config: &TreeConfig, at_root: bool, rng: &mut Rng) -> usize {
        let visits = self.actions.visits();
        let width = config.actions.width(visits);
        if at_root && let Some(slot) = config.schedule.slot(visits, width) {
            return slot;
        }
        self.actions.next_slot(width, config.exploration, rng)
    }
}

// The deterministic case stores its only transition inline. Additional stochastic samples share a vector.
#[derive(Default)]
enum Links {
    #[default]
    Empty,
    One(Link),
    Many(Vec<Link>),
}

#[derive(Clone, Copy)]
struct Link {
    edge: Backup<f64>,
    child: Child,
}

#[derive(Clone, Copy)]
enum Child {
    Leaf(f64),
    Decision(usize),
}

impl Links {
    fn push(&mut self, link: Link) {
        match self {
            Self::Empty => *self = Self::One(link),
            Self::One(first) => *self = Self::Many(vec![*first, link]),
            Self::Many(rows) => rows.push(link),
        }
    }

    fn draws(&self, widening: Widening, visits: u32) -> u32 {
        if widening == Widening::Always {
            return visits;
        }
        match self {
            Self::Empty => 0,
            Self::One(_) => 1,
            Self::Many(rows) => rows.len() as u32,
        }
    }

    fn reuse(&self, limit: usize, rng: &mut Rng) -> Option<Link> {
        match self {
            Self::One(link) if limit == 1 => Some(*link),
            // Each slot represents a draw from nature. Neither its Q nor the visits below it should bias this choice.
            Self::Many(rows) if rows.len() >= limit => rows.get(index(rng, rows.len())).copied(),
            _ => None,
        }
    }
}

struct Step<A> {
    node: usize,
    slot: usize,
    action: A,
    edge: Backup<f64>,
    value: f64,
}

impl<S, A: Copy> Tree<S, A> {
    /// # Errors
    ///
    /// Checks the limits before sampling any actions.
    pub fn new(root: S, config: TreeConfig, seed: u64) -> Result<Self, Error> {
        config.prepare(None)?.start(root, seed)
    }

    /// Use sequential halving at the root. The [`Widening::Sqrt`] action menu is fixed from the original budget. Interior decisions retain ordinary UCT and continue widening by their own visit counts. Each phase halves the eligible slots down to `minimum`. A small budget may stop sooner. Ties at the cutoff use a separate seeded shuffle. Only the final round can be partial.
    ///
    /// Use [`super::Scenarios::Shared`] with [`Widening::Always`] on outcomes to compare every surviving proposal on common fresh draws. [`Self::outcome`] still reports every slot. To select the best `k` by mean, apply [`crate::root::Rule::Elite`] to [`Finalists::retained`]. Set `minimum` above `k` so the last scores can affect membership. Extending the budget continues the last round-robin allocation. Earlier eliminations stay fixed.
    ///
    /// # Errors
    ///
    /// See [`TreeConfig::check_halving`].
    pub fn new_halving(
        root: S,
        config: TreeConfig,
        seed: u64,
        minimum: u32,
    ) -> Result<Self, Error> {
        config.prepare(Some(minimum))?.start(root, seed)
    }

    /// Snapshot the current eligible set with the full evidence. Available for a halving tree after its first backup. The next elimination takes place when requesting the first visit of a new phase.
    pub fn finalists(&self) -> Option<Finalists<A>> {
        Some(self.halving.as_ref()?.result(self.outcome()?))
    }

    /// Number of completed simulations including replays.
    pub fn completed(&self) -> u32 {
        self.completed
    }

    /// Number of new transitions accepted from the simulator.
    pub fn samples(&self) -> u32 {
        self.sampled
    }

    /// Raise the budget while retaining all visited actions, states, and random streams.
    pub fn extend_to(&mut self, simulations: u32) {
        if simulations > self.config.simulations {
            self.config.simulations = simulations;
            // One extra forced visit can fix the winner immediately.
            self.review_at = 0;
        }
    }

    /// The visited root slots so far. An outstanding request contributes no visits.
    pub fn policy(&self) -> impl Iterator<Item = Move<A>> + '_ {
        self.nodes
            .first()
            .into_iter()
            .flat_map(|node| node.actions.policy())
            .enumerate()
            .map(|(i, mut edge)| {
                if let Some(sums) = &self.sums
                    && (self.halving.is_some() || edge.visits < self.config.schedule.initial_rounds)
                {
                    edge.mean = sums.read(i, edge.visits, edge.mean);
                }
                edge
            })
    }

    /// Completed root visits, decision states, and materialized actions.
    pub fn outcome(&self) -> Option<Outcome<A>> {
        (self.completed > 0).then(|| Outcome {
            policy: self.policy().collect(),
            information_sets: self.nodes.len(),
            edges: self.edges,
        })
    }

    /// Continue until the budget runs out (`None`) or a transition needs simulation. Repeated calls before a response return the same request.
    ///
    /// # Errors
    ///
    /// Reports overflow in a cached path return.
    pub fn request(
        &mut self,
        mut propose: impl FnMut(&S, &mut Rng) -> A,
    ) -> Result<Option<Request<'_, S, A>>, Error> {
        self.try_request(|state, _, rng| Ok(propose(state, rng)))
    }

    /// Like [`Self::request`] with a fallible proposal that receives the zero-based slot within the decision. A failed proposal consumes no tree randomness for that simulation. The caller owns any changes in the callback.
    pub fn try_request<E: From<Error>>(
        &mut self,
        propose: impl FnMut(&S, usize, &mut Rng) -> Result<A, E>,
    ) -> Result<Option<Request<'_, S, A>>, E> {
        self.advance(self.config.simulations, propose)?;
        self.pending
            .map(|seed| self.request_for(seed))
            .transpose()
            .map_err(E::from)
    }

    // An execution checkpoint can stop a run of cached visits without changing the tree's real budget or its random streams.
    fn advance<E: From<Error>>(
        &mut self,
        until: u32,
        mut propose: impl FnMut(&S, usize, &mut Rng) -> Result<A, E>,
    ) -> Result<(), E> {
        while self.pending.is_none() && self.completed < until {
            let mut rng = self.rng.clone();
            let mut node = 0;
            self.path.clear();
            loop {
                let current = self.nodes.get(node).ok_or(Error::InconsistentInformation)?;
                let arms = &current.actions;
                let slot = if node == 0
                    && let Some(plan) = &mut self.halving
                {
                    plan.slot(arms.visits(), |slot| arms.mean(slot))?
                } else {
                    current.next_slot(&self.config, node == 0, &mut rng)
                };
                let (action, known, draw) = match arms.arm(slot) {
                    Some((a, n, links)) => {
                        let known = links.reuse(self.config.outcomes.width(n), &mut rng);
                        (a, known, links.draws(self.config.outcomes, n))
                    }
                    None => (propose(&current.state, slot, &mut rng.fork())?, None, 0),
                };
                self.path.push(Step {
                    node,
                    slot,
                    action,
                    edge: known.map_or_else(Backup::identity, |link| link.edge),
                    value: 0.,
                });
                match known.map(|link| link.child) {
                    None => {
                        self.pending = Some(if node == 0 {
                            self.worlds.root(self.config.schedule.scenarios, slot, draw)
                        } else {
                            self.worlds.next()
                        });
                        break;
                    }
                    Some(Child::Decision(next)) => node = next,
                    Some(Child::Leaf(value)) => {
                        self.backup(value, None)?;
                        break;
                    }
                }
            }
            self.rng = rng;
        }
        Ok(())
    }

    fn request_for(&self, seed: u64) -> Result<Request<'_, S, A>, Error> {
        let step = self.path.last().ok_or(Error::InconsistentInformation)?;
        Ok(Request {
            state: &self
                .nodes
                .get(step.node)
                .ok_or(Error::InconsistentInformation)?
                .state,
            action: step.action,
            seed,
            depth: self.path.len() as u32,
        })
    }

    /// Back up the successor's `value`, retaining `child` for later visits when given. Supply `None` at a terminal or a truncation. A zero discount ignores the value. At the depth limit or with [`Widening::Always`] on actions or outcomes, the prediction is final and the child is dropped.
    ///
    /// # Errors
    ///
    /// Rejects an unsolicited response, invalid discount, non-finite reward, or non-finite value used along the path. A rejected response leaves the same request pending.
    pub fn resolve(
        &mut self,
        edge: Backup<f64>,
        value: f64,
        child: Option<S>,
    ) -> Result<(), Error> {
        if self.pending.is_none() {
            return Err(Error::NoRequest);
        }
        edge.check_edge(Error::InvalidDiscount, Error::InvalidUtility)?;
        let value = if edge.discount == 0. { 0. } else { value };
        if !value.is_finite() {
            return Err(Error::InvalidUtility);
        }
        self.path
            .last_mut()
            .ok_or(Error::InconsistentInformation)?
            .edge = edge;
        let cache = self.config.caches_outcomes();
        let keep = self.config.keeps_decision(self.path.len(), edge.discount);
        let child = child.filter(|_| keep);
        let link = cache.then(|| Link {
            edge,
            child: if child.is_some() {
                Child::Decision(self.nodes.len())
            } else {
                Child::Leaf(value)
            },
        });
        self.backup(value, link)?;
        if let Some(state) = child {
            self.nodes.push(Node::new(state));
        }
        self.sampled += 1;
        self.pending = None;
        Ok(())
    }

    fn backup(&mut self, value: f64, mut link: Option<Link>) -> Result<(), Error> {
        // Check the entire path before changing even the deepest action.
        let path = self
            .path
            .iter_mut()
            .map(|entry| (&mut entry.value, entry.edge));
        let _root = Continuation::new(value)
            .back_up(path, |slot, value| *slot = value)
            .ok_or(Error::InvalidUtility)?;
        for entry in self.path.iter().rev() {
            let node = self
                .nodes
                .get_mut(entry.node)
                .ok_or(Error::InconsistentInformation)?;
            if entry.node == 0
                && let Some(plan) = self.halving.as_mut()
                && let Some((_, count, _)) = node.actions.arm(entry.slot)
            {
                plan.observe(
                    entry.slot,
                    count,
                    node.actions.mean(entry.slot),
                    entry.value,
                );
            }
            let (added, links) = node.actions.observe(
                entry.slot,
                entry.action,
                entry.value,
                if entry.node == 0 {
                    self.sums.as_mut().map(|sums| {
                        let cache = match self.halving.as_ref() {
                            Some(plan) => plan.cache_means(self.completed),
                            // Repeated UCT rounds require a fixed width.
                            // The last pass primes every arm for selection.
                            None => {
                                let passes = self.config.schedule.initial_rounds - 1;
                                self.completed
                                    >= passes.saturating_mul(self.config.actions.width(0) as u32)
                            }
                        };
                        (sums, cache)
                    })
                } else {
                    None
                },
            )?;
            self.edges += usize::from(added);
            if let Some(outcome) = link.take() {
                links.push(outcome);
            }
        }
        self.completed += 1;
        Ok(())
    }
}
