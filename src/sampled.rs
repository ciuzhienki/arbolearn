//! Information-set Monte Carlo search with indexed or generated legal moves.
//!
//! Supply a fresh world consistent with the observer's information on every simulation.
//! Each acting player shares statistics across worlds by their own information key.
//! Decisions use UCT. Simultaneous players sample independently from EXP3-IX before the game sees any move. This is a planning heuristic without an equilibrium guarantee.
//!
//! Use [`rollouts`] for uniform random playouts or [`search`] for a leaf evaluator. A [`Session`] can pause, report its current policy, and resume. [`Session::new_portable`] fixes the evaluation order of `ln` and `exp` in selection across native and WebAssembly builds.
//! See `docs/design/sampled.md` for the contracts and comparison with OpenSpiel.
//!
//! In matching pennies both players choose without seeing the other move.
//! Sample the returned strategy with a fresh random stream when playing.
//!
//! ```
//! use arbolearn::game::{Player, ZeroSum};
//! use arbolearn::rng::Rng;
//! use arbolearn::sampled::{Config, Game, Session, Turn, rollouts};
//!
//! struct Pennies(Option<ZeroSum>);
//! impl Game for Pennies {
//!     type Action = bool;
//!     type Key = ();
//!     type Utility = ZeroSum;
//!
//!     fn turn(&self) -> Turn<ZeroSum> {
//!         self.0.map_or(Turn::Simultaneous, Turn::Terminal)
//!     }
//!     fn information(&self, _: Player) {}
//!     fn action_count(&self, _: Player) -> usize { 2 }
//!     fn action(&self, _: Player, index: usize) -> bool { index == 1 }
//!     fn play(&mut self, actions: &[bool]) {
//!         self.0 = Some(ZeroSum(if actions[0] == actions[1] { 1.0 } else { -1.0 }));
//!     }
//! }
//!
//! let out = rollouts(0, Config::default(), |_| Pennies(None)).unwrap();
//! assert_eq!(out.information_sets, 2);
//! let action = out.sample(&mut Rng::new(35)).unwrap();
//!
//! let mut s = Session::new(0, Config::default()).unwrap();
//! assert_eq!(s.rollouts(64, |_| Pennies(None)), Ok(64));
//! let checkpoint = s.outcome().unwrap();
//! assert_eq!(checkpoint.policy.iter().map(|m| m.visits).sum::<u32>(), 64);
//! s.rollouts(s.remaining(), |_| Pennies(None)).unwrap();
//! assert_eq!(s.outcome(), Some(out));
//! ```

use crate::game::{Player, Utility};
use crate::rng::Rng;
use crate::utility::{Backup, Continuation};
use std::hash::Hash;

mod _bandit;
mod _math;
mod _work;
pub use _work::{Allocation, WorkRoot};
mod _pooling;
pub use crate::root::Pooling;
mod _schedule;
pub use _schedule::{
    Finalists, HalvingBudget, HalvingRequest, HalvingRoot, RootSchedule, Scenarios,
};
#[cfg(feature = "rl")]
pub(crate) use _schedule::{Halving, RoundSums, Worlds};
mod _session;
mod _target;
mod _tree;
pub use _tree::{Request, Tree, TreeConfig, Widening};
#[cfg(test)]
mod _tests;

use crate::rng::index;
pub use _session::Session;

/// What happens next in one sampled world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Turn<U> {
    Decision(Player),
    /// One move per player, in player order. Give inactive players one pass action.
    Simultaneous,
    Chance,
    Terminal(U),
}

/// A playable world. The search never needs to clone it or list its actions.
pub trait Game {
    type Action: Copy;
    type Utility: Utility;
    /// Everything the acting player knows, including their own past actions.
    /// Equal keys for the same player must have the same turn kind and action space.
    type Key: Eq + Hash;

    fn turn(&self) -> Turn<Self::Utility>;
    /// Omit opponents' secrets and all still uncommitted simultaneous actions.
    fn information(&self, player: Player) -> Self::Key;
    /// For continuous or non-enumerable choices return `true` and implement
    /// [`Self::action`] as a proposal from a uniform random seed. Use only information available to this player. Each proposal gets a separate arm, so prefer a proposal distribution without atoms. Generated choices always use square-root widening and need no action count.
    fn generated(&self, _player: Player) -> bool {
        false
    }
    /// Positive for indexed actions. Unused for generated actions.
    fn action_count(&self, _player: Player) -> usize {
        0
    }
    /// A bijection from `0..action_count(player)` to this player's legal moves, or a proposal from a uniform `usize` seed when [`Self::generated`] is true.
    /// For example, `Rng::new(index as u64).open01()` samples the unit interval.
    fn action(&self, player: Player, index: usize) -> Self::Action;
    /// Apply one decision or chance outcome, or the entire simultaneous joint move at once.
    fn play(&mut self, actions: &[Self::Action]);
    /// Optional immediate reward and effective discount of the last `play`, including chance moves. The default is the identity edge. The search reads this once immediately after each move.
    ///
    /// Give the reward in fixed player coordinates. A simultaneous move contributes one edge shared by all players. A zero discount stops the simulation before another callback. A terminal utility otherwise represents the remaining value after this reward.
    fn last_transition(&self) -> Option<Backup<Self::Utility>> {
        None
    }
    /// Sample one outcome from nature's distribution. Required at [`Turn::Chance`].
    fn chance(&self, _rng: &mut Rng) -> Option<Self::Action> {
        None
    }
}

/// Which indexed actions may compete at a node, including the root.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Width {
    /// All indices are eligible. UCT tries unvisited indices in random order.
    #[default]
    All,
    /// Admit up to `ceil(sqrt(visits + 1))` indices sampled without replacement.
    Progressive,
    /// The same limit in game-supplied order, for a ranked generator.
    Ranked,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Number of decisions sampled at the root.
    pub simulations: u32,
    pub seed: u64,
    /// UCT exploration coefficient, in units of the game's payoffs.
    pub exploration: f64,
    pub width: Width,
    /// Inclusive bounds for every player's payoff when using EXP3-IX.
    pub joint_range: (f64, f64),
    /// Count transitions including chance outcomes. A joint move counts once.
    pub max_depth: u32,
}

const DEFAULT_EXPLORATION: f64 = std::f64::consts::SQRT_2;

fn check_uct(simulations: u32, max_depth: u32, exploration: f64) -> Result<(), Error> {
    if simulations == 0 || max_depth == 0 || !exploration.is_finite() || exploration < 0. {
        return Err(Error::InvalidConfig);
    }
    Ok(())
}

impl Default for Config {
    fn default() -> Self {
        Self {
            simulations: 800,
            seed: 0,
            exploration: DEFAULT_EXPLORATION,
            width: Width::All,
            joint_range: (-1.0, 1.0),
            max_depth: 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    /// The root must be a decision for the observer or a simultaneous turn.
    InvalidRoot,
    /// The observer saw a different information key in another sample.
    InconsistentRoot,
    /// Equal keys disagree about the turn kind or number of legal moves.
    InconsistentInformation,
    /// The same player revisited a key in one simulation. Include their action history.
    RepeatedInformation,
    InvalidPlayer,
    NoActions,
    MissingChance,
    /// Uniform rollout reached the depth cap without a terminal.
    DepthLimit,
    /// A utility that is not finite or a payoff outside the declared simultaneous range.
    InvalidUtility,
    /// A transition discount outside `[0, 1]`.
    InvalidDiscount,
    /// A simulator reply arrived without a pending request.
    NoRequest,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sampled search failed ({self:?})")
    }
}

impl std::error::Error for Error {}

/// Statistics of a visited root action for the observer.
#[derive(Clone, Debug, PartialEq)]
pub struct Move<A> {
    pub action: A,
    pub visits: u32,
    pub mean: f64,
    pub probability: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Outcome<A> {
    /// Empirical mixed policy, omitting actions with zero visits.
    pub policy: Vec<Move<A>>,
    /// Number of distinct (acting player, information key) pairs in the search.
    pub information_sets: usize,
    /// Number of materialized actions across those sets.
    pub edges: usize,
}

impl<A> Outcome<A> {
    /// Assign new weights to the visited slots using the observer's mean returns. Write probabilities in slot order and return the new expected value. Equal proposals stay separate. Actions are borrowed and need no traits.
    /// A [`crate::root::PriorUpdate`] uses each slot's recorded probability as the prior. Its value can include a KL charge. Ordinary rules read only returns and counts. The original statistics remain unchanged.
    ///
    /// # Errors
    ///
    /// The output must have one entry per slot. See [`crate::root::Rule::write_branches`] for value, count, and rule checks. An error leaves the buffer unchanged.
    pub fn write_targets(
        &self,
        rule: impl Into<crate::root::BranchRule>,
        policy: &mut [f64],
    ) -> Result<f64, crate::root::Error> {
        self.write_targets_with_cost(rule, policy).map(|v| v.0)
    }

    /// As [`Self::write_targets`] with the state charge included in the returned value and reported separately for off-policy replay.
    ///
    /// # Errors
    ///
    /// As [`Self::write_targets`]. Rejects transfers for scalar payoffs.
    pub fn write_targets_with_cost(
        &self,
        rule: impl Into<crate::root::BranchRule>,
        policy: &mut [f64],
    ) -> Result<(f64, crate::root::PolicyCost), crate::root::Error> {
        let rule = rule.into();
        if !rule.uses_priors() {
            return self.price(rule, policy, None);
        }
        if policy.len() != self.policy.len() {
            return Err(crate::root::Error::Dimensions);
        }
        self.with_price(rule, &mut Vec::new(), |out| policy.copy_from_slice(out))
    }

    /// As [`Self::write_targets`], returning an owned action label per slot.
    pub fn targets_with(
        &self,
        rule: impl Into<crate::root::BranchRule>,
    ) -> Result<crate::root::TrainingTargets<A>, crate::root::Error>
    where
        A: Clone,
    {
        self.labels(rule.into().into())
    }

    /// Expected return under the stored policy. Read it without allocating action labels. Returns `None` for a missing or malformed distribution or a non-finite branch payoff.
    #[must_use]
    pub fn empirical_value(&self) -> Option<f64> {
        self.empirical().ok()
    }

    /// Index of the most visited proposal. Prefer the larger mean when visits tie and the first slot if both statistics agree. Returns `None` for an empty row or any non-finite mean.
    ///
    /// In a partial round of fixed coverage, only slots with an extra visit can win. Use [`Self::best_mean_slot`] to compare returns across the full menu.
    #[must_use]
    pub fn best_slot(&self) -> Option<usize> {
        self.recommendation().ok().map(|(i, _)| i)
    }

    /// First maximum by estimated return, as in [`crate::root::Rule::Argmax`]. Use this on [`Finalists::retained`] or [`Finalists::paired_estimates`] when the schedule decides who gets an extra draw. Returns `None` for an empty row or any non-finite mean.
    #[must_use]
    pub fn best_mean_slot(&self) -> Option<usize> {
        crate::root::checked_argmax(0, self.policy.iter().map(|m| m.mean))
            .ok()
            .map(|(i, _)| i)
    }

    /// Draw a slot in proportion to its visits, keeping repeated actions separate. A visit total of zero or above `usize::MAX` returns `None` without drawing.
    pub fn sample_slot(&self, rng: &mut Rng) -> Option<usize> {
        let total = self
            .policy
            .iter()
            .try_fold(0usize, |n, m| n.checked_add(m.visits as usize))?;
        if total == 0 {
            return None;
        }
        let mut ticket = index(rng, total);
        for (slot, m) in self.policy.iter().enumerate() {
            if ticket < m.visits as usize {
                return Some(slot);
            }
            ticket -= m.visits as usize;
        }
        None
    }
}

impl<A: Clone> Outcome<A> {
    /// Empirical action probabilities and their expected return for this observer. An empty or invalid observation yields no decision. Use [`Self::evaluate_target`] with [`crate::root::Target::Improved`] to diagnose an invalid row.
    pub fn training_targets(&self) -> crate::root::TrainingTargets<A> {
        self.labels(crate::root::Target::Improved)
            .unwrap_or_else(|_| crate::root::TrainingTargets {
                policy: Vec::new(),
                value: None,
            })
    }

    /// Most visited move, with ties as in [`Self::best_slot`]. Use [`Self::sample`] to preserve a mixed strategy.
    pub fn best(&self) -> Option<A> {
        Some(self.policy.get(self.best_slot()?)?.action.clone())
    }

    /// Put mass on just the recommended slot, even when an identical action was drawn more than once. Use that slot's mean as the value.
    pub fn recommended_targets(&self) -> Option<crate::root::TrainingTargets<A>> {
        self.labels(crate::root::Target::Recommended).ok()
    }

    /// Draw a move in proportion to its visits.
    pub fn sample(&self, rng: &mut Rng) -> Option<A> {
        Some(self.policy.get(self.sample_slot(rng)?)?.action.clone())
    }
}

impl<A: Copy> Outcome<A> {
    /// For a fully known decision root, prefer a visited move that immediately secures the player's declared maximum payoff. Replay candidates on the supplied root to check for a terminal or zero discount.
    /// A missing decision, invalid player or non-finite mean returns `None` before replay.
    /// Do not pass a determinization of a hidden-information root here.
    pub fn best_known<G: Game<Action = A> + Clone>(&self, root: &G, maximum: f64) -> Option<A> {
        let Turn::Decision(p) = root.turn() else {
            return None;
        };
        if p >= G::Utility::PLAYERS {
            return None;
        }
        let fallback = self.best()?;
        for m in self.policy.iter().filter(|m| m.mean == maximum) {
            let mut child = root.clone();
            child.play(&[m.action]);
            let edge = child.last_transition().unwrap_or_else(Backup::identity);
            let value = if edge.discount == 0. {
                edge.reward
            } else if let Turn::Terminal(u) = child.turn() {
                edge.apply(u)
            } else {
                continue;
            };
            if value.of(p) == maximum {
                return Some(m.action);
            }
        }
        Some(fallback)
    }
}

/// Search with a random playout from each new leaf. Indexed moves are uniform, generated moves use the game's proposal distribution. Returns
/// [`Error::DepthLimit`] if a simulation cannot finish within `max_depth`.
pub fn rollouts<G: Game>(
    observer: Player,
    config: Config,
    sample: impl FnMut(&mut Rng) -> G,
) -> Result<Outcome<G::Action>, Error> {
    let mut session = Session::new(observer, config)?;
    let mut suffix = Vec::new();
    session.run::<false>(config.simulations, sample, |state, rng, depth, moves| {
        _session::playout(state, rng, depth, config.max_depth, moves, &mut suffix)
    })?;
    session.outcome().ok_or(Error::InvalidRoot)
}

/// Search from one observer's information. `sample` draws a fresh world from the observer's belief, including at the first simulation. For perfect information it can simply return a copy of the root. `evaluate` estimates returns in player coordinates at a new decision, after a new joint move, or at the depth cap. The last two cases may yield a chance state.
pub fn search<G: Game>(
    observer: Player,
    config: Config,
    sample: impl FnMut(&mut Rng) -> G,
    mut evaluate: impl FnMut(&G, &mut Rng) -> G::Utility,
) -> Result<Outcome<G::Action>, Error> {
    let mut session = Session::new(observer, config)?;
    session.run::<false>(config.simulations, sample, |state, rng, _, _| {
        Ok(Continuation::new(evaluate(state, rng)))
    })?;
    session.outcome().ok_or(Error::InvalidRoot)
}

fn count<G: Game>(state: &G, p: Player) -> Result<Option<usize>, Error> {
    if state.generated(p) {
        return Ok(None);
    }
    let n = state.action_count(p);
    (n > 0).then_some(Some(n)).ok_or(Error::NoActions)
}

fn players<U: Utility>(turn: Turn<U>) -> Result<std::ops::Range<Player>, Error> {
    match turn {
        Turn::Decision(p) if p < U::PLAYERS => Ok(p..p + 1),
        Turn::Simultaneous if U::PLAYERS > 1 => Ok(0..U::PLAYERS),
        _ => Err(Error::InvalidPlayer),
    }
}
