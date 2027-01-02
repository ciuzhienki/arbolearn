//! Reusable information sets, random streams, and scratch space for the current decision.

use super::_bandit::{Bandit, Selection, Shuffle};
use super::_math::Math;
use super::{
    Backup, Config, Continuation, Error, Game, Move, Outcome, Player, Rng, Turn, Utility, count,
    index, players,
};
use std::collections::HashMap;

#[cfg(test)]
mod _returns;

/// A search that can pause between simulations at a single information set.
///
/// Supply the same world distribution and evaluator on each call. Borrow stateful callbacks with `&mut` to keep their state across chunks. Reading a report consumes no random numbers.
pub struct Session<G: Game> {
    observer: Player,
    config: Config,
    math: Math,
    completed: u32,
    rng: Rng,
    worlds: Rng,
    shuffle: Shuffle,
    weights: Vec<f64>,
    ids: HashMap<(Player, G::Key), usize>,
    nodes: Vec<Bandit<G::Action>>,
    root: Option<(G::Key, usize)>,
    edges: usize,
    path: Vec<PathEntry<G::Action>>,
    // End of the action group before each rewarded move. Chance adds no action and a joint move adds several.
    rewards: Vec<(usize, Backup<G::Utility>)>,
    moves: Vec<G::Action>,
}

struct PathEntry<A> {
    player: Player,
    joint: bool,
    node: usize,
    choice: Selection<A>,
    payoff: f64,
}

impl<G: Game> Session<G> {
    /// Start an empty search. The first successful sample fixes the observer's information key.
    ///
    /// # Errors
    ///
    /// Invalid budgets, depth, exploration, or payoff limits return [`Error::InvalidConfig`]. An unknown observer returns [`Error::InvalidPlayer`]. No callback runs here.
    pub fn new(observer: Player, config: Config) -> Result<Self, Error> {
        super::check_uct(config.simulations, config.max_depth, config.exploration)?;
        let (lo, hi) = config.joint_range;
        if hi <= lo || !(hi - lo).is_finite() {
            return Err(Error::InvalidConfig);
        }
        if observer >= G::Utility::PLAYERS {
            return Err(Error::InvalidPlayer);
        }
        let mut rng = Rng::new(config.seed);
        let worlds = rng.fork();
        Ok(Self {
            observer,
            config,
            math: Math::Native,
            completed: 0,
            rng,
            worlds,
            shuffle: Shuffle::default(),
            weights: Vec::new(),
            ids: HashMap::new(),
            nodes: Vec::new(),
            root: None,
            edges: 0,
            path: Vec::new(),
            rewards: Vec::new(),
            moves: Vec::new(),
        })
    }

    /// Start a session with a portable logarithm and exponential for UCT and EXP3-IX.
    ///
    /// Use this for seeded replays across platforms such as Linux and WebAssembly. The game, sampler, and evaluator must still return identical data and consume the same random draws. Generated proposals receive a platform-sized `usize` seed. Use the same target width or reduce it to a shared width first. The native math used by [`Self::new`] can give a different trajectory.
    ///
    /// # Errors
    ///
    /// The same configuration and player checks as [`Self::new`].
    pub fn new_portable(observer: Player, config: Config) -> Result<Self, Error> {
        let mut session = Self::new(observer, config)?;
        session.math = Math::Portable;
        Ok(session)
    }

    /// Number of successful simulations since the session began.
    #[must_use]
    pub fn completed(&self) -> u32 {
        self.completed
    }

    /// Number of simulations left in the current budget.
    #[must_use]
    pub fn remaining(&self) -> u32 {
        self.config.simulations - self.completed
    }

    /// Raise the total budget without restarting the search. Smaller totals have no effect.
    pub fn extend_to(&mut self, total: u32) {
        self.config.simulations = self.config.simulations.max(total);
    }

    /// Iterate over the observer's visited actions without allocating a report.
    pub fn policy(&self) -> impl Iterator<Item = Move<G::Action>> + '_ {
        self.root
            .as_ref()
            .and_then(|(_, id)| self.nodes.get(*id))
            .into_iter()
            .flat_map(Bandit::policy)
    }

    /// Snapshot the policy and graph sizes. There is no policy before the first completed simulation.
    #[must_use]
    pub fn outcome(&self) -> Option<Outcome<G::Action>> {
        let root = self.nodes.get(self.root.as_ref()?.1)?;
        Some(Outcome {
            policy: root.policy().collect(),
            information_sets: self.nodes.len(),
            edges: self.edges,
        })
    }

    /// Run up to `limit` more simulations using random playouts. Return the number completed by this call. A zero limit or exhausted budget consumes no samples.
    ///
    /// # Errors
    ///
    /// As in [`super::rollouts`]. If a simulation fails, its random draws and tree edits are discarded. Earlier successes remain visible through [`Self::completed`] and [`Self::outcome`]. Any side effects of caller code remain the caller's responsibility.
    pub fn rollouts(
        &mut self,
        limit: u32,
        sample: impl FnMut(&mut Rng) -> G,
    ) -> Result<u32, Error> {
        let cap = self.config.max_depth;
        let mut suffix = Vec::new();
        self.run::<true>(limit, sample, |state, rng, depth, moves| {
            playout(state, rng, depth, cap, moves, &mut suffix)
        })
    }

    /// Run up to `limit` more simulations using a leaf evaluator. The returned count excludes earlier calls.
    ///
    /// # Errors
    ///
    /// As in [`super::search`]. A failed simulation leaves the session at the last successful one, as for [`Self::rollouts`].
    pub fn search(
        &mut self,
        limit: u32,
        sample: impl FnMut(&mut Rng) -> G,
        mut evaluate: impl FnMut(&G, &mut Rng) -> G::Utility,
    ) -> Result<u32, Error> {
        self.run::<true>(limit, sample, |state, rng, _, _| {
            Ok(Continuation::new(evaluate(state, rng)))
        })
    }

    pub(super) fn run<const RESUME: bool>(
        &mut self,
        limit: u32,
        mut sample: impl FnMut(&mut Rng) -> G,
        mut evaluate: impl FnMut(
            &mut G,
            &mut Rng,
            u32,
            &mut Vec<G::Action>,
        ) -> Result<Continuation<G::Utility>, Error>,
    ) -> Result<u32, Error> {
        let count = self.remaining().min(limit);
        for _ in 0..count {
            let attempt;
            let s = if RESUME {
                attempt = Attempt::new(self);
                &mut *attempt.session
            } else {
                &mut *self
            };
            let state = sample(&mut s.worlds);
            let (payoff, joint) = s.trace::<RESUME>(state, &mut evaluate)?;
            s.commit::<RESUME>(payoff, joint)?;
        }
        Ok(count)
    }

    /// Every successful world has the same key for the observer at the root. Keep that key once and compare it directly, including on a possible revisit lower in the tree.
    fn information_set(
        &mut self,
        player: Player,
        key: G::Key,
        count: Option<usize>,
        joint: bool,
        at_root: bool,
    ) -> Result<usize, Error> {
        if player == self.observer {
            match self.root.as_ref() {
                Some((known, id)) if *known == key => return Ok(*id),
                Some(_) if at_root => return Err(Error::InconsistentRoot),
                None if at_root => {
                    let id = self.nodes.len();
                    self.nodes.push(Bandit::new(count, joint, self.math));
                    self.root = Some((key, id));
                    return Ok(id);
                }
                _ => {}
            }
        }
        Ok(*self.ids.entry((player, key)).or_insert_with(|| {
            self.nodes.push(Bandit::new(count, joint, self.math));
            self.nodes.len() - 1
        }))
    }

    fn trace<const RESUME: bool>(
        &mut self,
        mut state: G,
        evaluate: &mut impl FnMut(
            &mut G,
            &mut Rng,
            u32,
            &mut Vec<G::Action>,
        ) -> Result<Continuation<G::Utility>, Error>,
    ) -> Result<(Continuation<G::Utility>, bool), Error> {
        let simulation = self.completed + 1;
        let mut depth = 0;
        let mut played_joint = false;
        self.path.clear();
        self.rewards.clear();
        let value = loop {
            let turn = state.turn();
            if depth == 0 && turn != Turn::Decision(self.observer) && turn != Turn::Simultaneous {
                return Err(Error::InvalidRoot);
            }
            if let Turn::Terminal(value) = turn {
                break Continuation::new(value);
            }
            if depth == self.config.max_depth {
                break evaluate(&mut state, &mut self.rng, depth, &mut self.moves)?;
            }
            self.moves.clear();
            let mut leaf = false;
            if turn == Turn::Chance {
                self.moves
                    .push(state.chance(&mut self.rng).ok_or(Error::MissingChance)?);
            } else {
                let joint = turn == Turn::Simultaneous;
                played_joint |= joint;
                for p in players(turn)? {
                    let key = state.information(p);
                    let n = count(&state, p)?;
                    let next = self.nodes.len();
                    let id = self.information_set(p, key, n, joint, depth == 0)?;
                    leaf |= id == next;
                    let node = self
                        .nodes
                        .get_mut(id)
                        .ok_or(Error::InconsistentInformation)?;
                    node.enter(n, joint, simulation)?;
                    if depth > 0 && leaf && !joint {
                        break;
                    }
                    let choice = node.select::<RESUME>(
                        self.config,
                        &mut self.rng,
                        &mut self.shuffle,
                        &mut self.weights,
                        id,
                        |i| state.action(p, i),
                    )?;
                    self.moves.push(choice.action);
                    self.path.push(PathEntry {
                        player: p,
                        joint,
                        node: id,
                        choice,
                        payoff: 0.0,
                    });
                }
                if depth > 0 && leaf && !joint {
                    break evaluate(&mut state, &mut self.rng, depth, &mut self.moves)?;
                }
            }
            // A joint move is one transition, after all players have selected.
            state.play(&self.moves);
            if let Some(edge) = state.last_transition() {
                edge.check_edge(Error::InvalidDiscount, Error::InvalidUtility)?;
                self.rewards.push((self.path.len(), edge));
                if edge.discount == 0.0 {
                    break Continuation::new(G::Utility::zero());
                }
            }
            depth += 1;
            if depth > 1 && leaf {
                if let Turn::Terminal(value) = state.turn() {
                    break Continuation::new(value);
                }
                break evaluate(&mut state, &mut self.rng, depth, &mut self.moves)?;
            }
        };
        Ok((value, played_joint))
    }

    fn commit<const RESUME: bool>(
        &mut self,
        mut current: Continuation<G::Utility>,
        joint: bool,
    ) -> Result<(), Error> {
        let value = current.value();
        let (lo, hi) = self.config.joint_range;
        let weighted = !self.rewards.is_empty();
        if weighted {
            // Each bandit learns its own return from here, without any prefix reward or discount.
            // Preserve the playout correction through the join to the stored tree.
            finite(value)?;
            let mut pending = self.path.as_mut_slice();
            for &(end, edge) in self.rewards.iter().rev() {
                let (before, after) = pending.split_at_mut(end);
                set_payoffs(after, current.value(), (lo, hi))?;
                current = current.prepend(edge);
                finite(current.value())?;
                pending = before;
            }
            set_payoffs(pending, current.value(), (lo, hi))?;
        } else {
            // Preserve the terminal-only fast path. Finish user callbacks before the first resumable update.
            for p in 0..G::Utility::PLAYERS {
                let payoff = value.of(p);
                if !payoff.is_finite() || (joint && !(lo..=hi).contains(&payoff)) {
                    return Err(Error::InvalidUtility);
                }
            }
            if RESUME {
                for step in &mut self.path {
                    step.payoff = value.of(step.player);
                }
            }
        }
        // Each node can occur only once per simulation. Its proposals still refer to the slots present during selection.
        for step in &self.path {
            let node = self
                .nodes
                .get_mut(step.node)
                .ok_or(Error::InconsistentInformation)?;
            let added = node.update::<RESUME>(
                step.node,
                &mut self.shuffle,
                &step.choice,
                if RESUME || weighted {
                    step.payoff
                } else {
                    value.of(step.player)
                },
                (lo, hi),
            )?;
            self.edges += usize::from(added);
        }
        self.completed += 1;
        Ok(())
    }
}

/// Back out a failed sample, including an unwind inside the game or evaluator. Only new keys and cycle stamps change before commit.
struct Attempt<'a, G: Game> {
    session: &'a mut Session<G>,
    completed: u32,
    previous_nodes: usize,
    rng: Rng,
    worlds: Rng,
}

impl<'a, G: Game> Attempt<'a, G> {
    fn new(session: &'a mut Session<G>) -> Self {
        Self {
            completed: session.completed,
            previous_nodes: session.nodes.len(),
            rng: session.rng.clone(),
            worlds: session.worlds.clone(),
            session,
        }
    }
}

impl<G: Game> Drop for Attempt<'_, G> {
    fn drop(&mut self) {
        let s = &mut self.session;
        if s.completed != self.completed {
            return;
        }
        if s.nodes.len() != self.previous_nodes {
            s.ids.retain(|_, id| *id < self.previous_nodes);
            s.nodes.truncate(self.previous_nodes);
        }
        if self.completed == 0 {
            s.root = None;
        }
        for node in &mut s.nodes {
            node.clear_stamp();
        }
        s.rng.clone_from(&self.rng);
        s.worlds.clone_from(&self.worlds);
    }
}

fn finite<U: Utility>(value: U) -> Result<U, Error> {
    if crate::root::finite(value) {
        Ok(value)
    } else {
        Err(Error::InvalidUtility)
    }
}

fn set_payoffs<A, U: Utility>(
    path: &mut [PathEntry<A>],
    value: U,
    (lo, hi): (f64, f64),
) -> Result<(), Error> {
    for step in path {
        step.payoff = value.of(step.player);
        if step.joint && !(lo..=hi).contains(&step.payoff) {
            return Err(Error::InvalidUtility);
        }
    }
    Ok(())
}

pub(super) fn playout<G: Game>(
    state: &mut G,
    rng: &mut Rng,
    depth: u32,
    cap: u32,
    moves: &mut Vec<G::Action>,
    suffix: &mut Vec<Backup<G::Utility>>,
) -> Result<Continuation<G::Utility>, Error> {
    suffix.clear();
    let finish = |leaf, edges: &[Backup<G::Utility>]| {
        Continuation::new(leaf)
            .back_up(edges.iter().map(|&edge| ((), edge)), |(), _| {})
            .ok_or(Error::InvalidUtility)
    };
    for _ in depth..cap {
        moves.clear();
        match state.turn() {
            Turn::Terminal(value) => return finish(value, suffix),
            Turn::Chance => moves.push(state.chance(rng).ok_or(Error::MissingChance)?),
            turn => {
                for p in players(turn)? {
                    let i = match count(state, p)? {
                        Some(n) => index(rng, n),
                        None => rng.next_u64() as usize,
                    };
                    moves.push(state.action(p, i));
                }
            }
        }
        state.play(moves);
        if let Some(edge) = state.last_transition() {
            edge.check_edge(Error::InvalidDiscount, Error::InvalidUtility)?;
            suffix.push(edge);
            if edge.discount == 0.0 {
                return finish(G::Utility::zero(), suffix);
            }
        }
    }
    match state.turn() {
        Turn::Terminal(value) => finish(value, suffix),
        _ => Err(Error::DepthLimit),
    }
}
