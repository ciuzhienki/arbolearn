//! Fit a discrete initiation set, controller, and termination set from search trajectories. Identities and menus stay frozen during use.

use super::{Call, Command, Controller, Discrete, Invalid, OptionIds, returns};
use crate::rl::{Step, Transition};
use crate::utility::Continuation;
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;

mod _evidence;
mod _validation;
use _evidence::{Example, Score, mean};

/// One primitive trajectory from search or interaction. Keys can be task-independent features, such as a relative position and object status. The gain is an improvement in return over a reference on the same start. Keep negative examples when updating a skill library.
#[derive(Debug, Clone, PartialEq)]
pub struct Demonstration<S, A = usize> {
    /// Primitive state and action before each step.
    pub steps: Vec<(S, A)>,
    pub end: S,
    pub gain: f64,
}

impl<S: Eq + Clone, A: Eq + Clone> Demonstration<S, A> {
    /// Score one contiguous path with the same backups as search. `baseline` is the reference return at the initial state. Supply the value of the final observation at a cutoff. A terminal contributes its reward once and ignores the bootstrap. The resulting demonstration retains the score and observed endpoint. Keep the original rows if a later analysis needs the cause of the boundary.
    ///
    /// Each command shares one gain. Within an episode, use `rows.split_inclusive(|r| r.next.backup(gamma).discount == 0.)` and score each part against its own starting baseline. The action that cuts off future credit still earns its reward. Keep collecting from its successor until the environment reports an episode boundary.
    ///
    /// # Errors
    ///
    /// Rejects empty, illegal or discontinuous paths, invalid discounts, and rewards or scores that are not finite. A command after a zero effective discount returns [`Invalid::Path`]. Each follow-up action must be legal both on arrival and in its recorded decision menu. Reordering or masking unused actions is allowed.
    pub fn from_rows<I>(
        rows: &[Transition<Discrete<S, A>, A, f64, I>],
        gamma: f64,
        baseline: f64,
        bootstrap: f64,
    ) -> Result<Self, Invalid> {
        let last = rows.last().ok_or(Invalid::Path)?;
        returns::discount(gamma).map_err(Invalid::Return)?;
        let mut steps = Vec::with_capacity(rows.len());
        let mut previous: Option<&Step<Discrete<S, A>>> = None;
        for row in rows {
            if previous.is_some_and(|next| {
                next.end.done()
                    || next.backup(gamma).discount == 0.
                    || next.observation.state != row.observation.state
                    || !next.observation.actions.contains(&row.action)
            }) || !row.observation.actions.contains(&row.action)
            {
                return Err(Invalid::Path);
            }
            row.next.raw_edge().check_edge(
                Invalid::Return(returns::Error::InvalidDiscount),
                Invalid::Return(returns::Error::NonFinite),
            )?;
            previous = Some(&row.next);
            steps.push((row.observation.state.clone(), row.action.clone()));
        }
        let leaf = if last.next.backup(gamma).discount == 0. {
            0.
        } else {
            bootstrap
        };
        let path = rows.iter().map(|row| ((), row.next.backup(gamma)));
        let score = Continuation::new(leaf)
            .back_up(path, |_, _| {})
            .ok_or(Invalid::Return(returns::Error::NonFinite))?;
        let gain = returns::finite(score.plus(Continuation::new(-baseline)).value())
            .map_err(Invalid::Return)?;
        Ok(Self {
            steps,
            end: last.next.observation.state.clone(),
            gain,
        })
    }
}

/// A closed-loop option over discrete state keys. A key without a legal continuation returns control to the outer policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill<S, A = usize> {
    pub id: A,
    pub starts: BTreeSet<S>,
    pub policy: BTreeMap<S, A>,
    pub goals: BTreeSet<S>,
}

/// A frozen, capacity-limited library. Refit between collection runs, before encoding replay for a new action vocabulary.
///
/// Pass `&skills` to [`super::Options::new`] or [`super::Combined::new`] to share the same commands across searches and episodes without copying the library. Each executor keeps its own work counters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skills<S, A = usize> {
    entries: Vec<Skill<S, A>>,
    // Keep primitive labels from rejected trajectories and retired IDs unavailable until the next fit.
    reserved: BTreeSet<A>,
}

impl<S, A> OptionIds for Skills<S, A> {
    type Id = A;

    fn option_ids(&self) -> impl Iterator<Item = &A> {
        self.entries.iter().map(|entry| &entry.id)
    }

    fn reserved_ids(&self) -> impl Iterator<Item = &A> {
        self.reserved.iter()
    }
}

impl<S, A> OptionIds for &Skills<S, A> {
    type Id = A;

    fn option_ids(&self) -> impl Iterator<Item = &A> {
        OptionIds::option_ids(*self)
    }

    fn reserved_ids(&self) -> impl Iterator<Item = &A> {
        OptionIds::reserved_ids(*self)
    }
}

fn junction<'a, S: Ord, T: Eq>(
    seen: &mut BTreeMap<&'a S, &'a T>,
    goals: &mut BTreeSet<&'a S>,
    key: &'a S,
    value: &'a T,
) {
    if seen.insert(key, value).is_some_and(|old| old != value) {
        goals.insert(key);
    }
}

// Endpoints and junctions must recur across different positive paths. A loop in one trajectory is insufficient evidence of reuse.
fn landmarks<S: Ord, A: Ord>(examples: &[Demonstration<S, A>], route_only: bool) -> BTreeSet<&S> {
    let mut counts = BTreeMap::new();
    let mut goals = BTreeSet::new();
    let mut incoming = BTreeMap::new();
    let mut outgoing = BTreeMap::new();
    for path in examples.iter().filter(|p| p.gain > 0.) {
        let mut seen = BTreeSet::new();
        let mut last = BTreeMap::new();
        for ((s, a), dest) in path.steps.iter().zip(successors(path)) {
            // Slips and failed attempts that leave the state unchanged do not create a new entrance to a junction.
            if s == dest {
                continue;
            }
            if seen.insert(dest) {
                *counts.entry(dest).or_insert(0usize) += 1;
            }
            if route_only {
                last.insert(s, dest);
            } else {
                junction(&mut incoming, &mut goals, dest, s);
            }
            junction(&mut outgoing, &mut goals, s, a);
        }
        // Following last departures skips closed walks. Only entrances change.
        // Keep all command conflicts, including a return with hidden state.
        if route_only && let Some((first, _)) = path.steps.first() {
            let mut state = first;
            while state != &path.end
                && let Some(next) = last.remove(state)
            {
                junction(&mut incoming, &mut goals, next, state);
                state = next;
            }
        }
        if seen.contains(&path.end) {
            goals.insert(&path.end);
        }
    }
    goals.retain(|s| counts.get(s).is_some_and(|&n| n >= 2));
    goals
}

fn successors<S, A>(path: &Demonstration<S, A>) -> impl Iterator<Item = &S> {
    path.steps
        .iter()
        .skip(1)
        .map(|(s, _)| s)
        .chain(std::iter::once(&path.end))
}

// Keep keys and actions borrowed until a skill actually receives a slot.
struct Proposal<'a, S, A> {
    score: f64,
    starts: BTreeSet<&'a S>,
    goals: BTreeSet<&'a S>,
    policy: BTreeMap<&'a S, &'a A>,
}

impl<'a, S: Ord, A: Ord> Proposal<'a, S, A> {
    fn fit(goal: &'a S, examples: &[Example<'a, S, A>]) -> Result<Option<Self>, Invalid> {
        let score = mean(examples.iter().map(|e| &e.score))?;
        if score <= 0. {
            return Ok(None);
        }
        // Reduce one action at a time with the root's exact mean. Keeping an accumulator per command would require 560 bytes per pair.
        let mut votes = BTreeMap::<&S, BTreeMap<&A, (Vec<&Score>, bool)>>::new();
        for example in examples {
            let mut seen = BTreeSet::new();
            // One vote per key and path, using the last departure. This removes repeated votes from retries before reaching the goal.
            for (distance, (s, a)) in example.steps.iter().rev().enumerate() {
                if s == goal || !seen.insert(s) {
                    continue;
                }
                let (vote, start) = votes.entry(s).or_default().entry(a).or_default();
                vote.push(&example.score);
                *start |= distance > 0 && example.success;
            }
        }
        let mut starts = BTreeSet::new();
        let mut policy = BTreeMap::new();
        for (s, actions) in votes {
            // Deterministic ties favor the lowest action ID.
            let mut best = None;
            for (action, (gains, start)) in actions {
                let value = mean(gains.iter().copied())?;
                if value > 0. && best.is_none_or(|(_, q, _)| value > q) {
                    best = Some((action, value, start));
                }
            }
            if let Some((action, _, start)) = best {
                if start {
                    starts.insert(s);
                }
                policy.insert(s, action);
            }
        }
        // Locally optimal labels from two good trajectories can create a closed cycle. Trace selected commands backward through observed successful transitions. A loop with an observed exit can still reach the goal.
        let mut parents = BTreeMap::<&S, Vec<&S>>::new();
        for example in examples.iter().filter(|e| e.success) {
            let mut next = goal;
            for (s, action) in example.steps.iter().rev() {
                if policy.get(s).copied() == Some(action) && s != next {
                    parents.entry(next).or_default().push(s);
                }
                next = s;
            }
        }
        let mut frontier = vec![goal];
        let mut supported = BTreeSet::new();
        while let Some(next) = frontier.pop() {
            if let Some(previous) = parents.remove(next) {
                frontier.extend(previous.into_iter().filter(|s| supported.insert(*s)));
            }
        }
        policy.retain(|s, _| supported.contains(s));
        starts.retain(|s| supported.contains(s));
        Ok((!starts.is_empty()).then(|| Self {
            score,
            starts,
            policy,
            goals: BTreeSet::from([goal]),
        }))
    }

    // Every start survived the same support test as its chosen command.
    // Peers that would immediately disagree here can never be compatible.
    fn entries(&self) -> impl Iterator<Item = (&'a S, &'a A)> + '_ {
        self.starts
            .iter()
            .filter_map(|&s| self.policy.get(s).map(|&a| (s, a)))
    }

    // The index already established a shared start. Only scan the incoming proposal, even when the retained policy has grown large.
    fn compatible(&self, other: &Self) -> bool {
        other.goals.iter().all(|s| !self.policy.contains_key(s))
            && other
                .policy
                .iter()
                .all(|(s, a)| !self.goals.contains(s) && self.policy.get(s).is_none_or(|b| a == b))
    }
}

impl<S: Ord + Clone, A: Ord + Clone> Skills<S, A> {
    /// Discover recurring endpoints and junctions of improving paths. Split at those goals, learn actions by mean gain, and initiate only where a successful multi-step suffix was observed. Options with zero or negative mean gain are discarded. In score order each slot takes one candidate and all compatible controllers connected by shared starts, including starts found during merging. Ties prefer the lowest goal key. Reordering valid demonstrations preserves the result.
    ///
    /// Include failed attempts. A scored record contributes to a goal if it reaches that goal or if an improving trajectory first reaches it after exactly the same state-action history as the complete record. Only actual positive arrivals establish routes. A trajectory votes at most once per goal, even when it continues to other goals.
    ///
    /// `slots` supplies free action IDs and imposes a resource ceiling. Extra slots stay unused. For example, pass `4..8` for up to four skills alongside four primitive controls.
    ///
    /// # Errors
    ///
    /// Rejects malformed examples or used slots that alias one another or a primitive action in the demonstrations.
    pub fn discover(
        paths: &[Demonstration<S, A>],
        slots: impl IntoIterator<Item = A>,
    ) -> Result<Self, Invalid> {
        Self::fit(paths, slots, false, Self::primitives(paths)?)
    }

    fn primitives(paths: &[Demonstration<S, A>]) -> Result<BTreeSet<A>, Invalid> {
        let mut primitives = BTreeSet::<&A>::new();
        for p in paths {
            returns::finite(p.gain).map_err(Invalid::Return)?;
            if p.steps.is_empty() {
                return Err(Invalid::Path);
            }
            primitives.extend(p.steps.iter().map(|(_, a)| a));
        }
        Ok(primitives.into_iter().cloned().collect())
    }

    fn fit(
        paths: &[Demonstration<S, A>],
        slots: impl IntoIterator<Item = A>,
        route_only: bool,
        mut reserved: BTreeSet<A>,
    ) -> Result<Self, Invalid> {
        let goals = landmarks(paths, route_only);
        let mut proposals: Vec<_> = _evidence::group(paths, &goals)?
            .into_iter()
            .filter_map(|(goal, examples)| Proposal::fit(goal, &examples).transpose())
            .collect::<Result<_, _>>()?;
        proposals.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut shared = BTreeMap::<(&S, &A), Vec<usize>>::new();
        for (i, p) in proposals.iter().enumerate() {
            for entry in p.entries() {
                shared.entry(entry).or_default().push(i);
            }
        }
        let mut pending = proposals.into_iter().map(Some).collect::<Vec<_>>();
        let mut entries = Vec::new();
        let mut slots = slots.into_iter();
        for seed in 0..pending.len() {
            let Some(mut retained) = pending.get_mut(seed).and_then(Option::take) else {
                continue;
            };
            let Some(id) = slots.next() else { break };
            if !reserved.insert(id.clone()) {
                return Err(Invalid::Collision);
            }
            // A later candidate can connect otherwise disjoint policies. Expand only newly learned starts. Conflicts persist as the policy grows, so each peer needs at most one check per retained skill.
            let mut seen = BTreeSet::new();
            let mut frontier = BTreeSet::new();
            let mut enqueue = |key: (&S, &A), queue: &mut BTreeSet<usize>| {
                if let Some(peers) = shared.get(&key) {
                    queue.extend(
                        peers
                            .iter()
                            .copied()
                            .filter(|&i| i > seed && seen.insert(i)),
                    );
                }
            };
            for entry in retained.entries() {
                enqueue(entry, &mut frontier);
            }
            while let Some(index) = frontier.pop_first() {
                let Some(peer) = pending
                    .get_mut(index)
                    .and_then(|p| p.take_if(|other| retained.compatible(other)))
                else {
                    continue;
                };
                for entry in peer.entries() {
                    if retained.starts.insert(entry.0) {
                        enqueue(entry, &mut frontier);
                    }
                }
                retained.goals.extend(peer.goals);
                retained.policy.extend(peer.policy);
            }
            entries.push(Skill {
                id,
                starts: retained.starts.into_iter().cloned().collect(),
                goals: retained.goals.into_iter().cloned().collect(),
                policy: retained
                    .policy
                    .into_iter()
                    .map(|(s, a)| (s.clone(), a.clone()))
                    .collect(),
            });
        }
        Ok(Self { entries, reserved })
    }

    pub fn entries(&self) -> &[Skill<S, A>] {
        &self.entries
    }

    /// Join two learned controllers in sequence. Each goal of the first must start the second. Overlapping commands must agree because the policy sees only the current key. Validate a new composition on fresh experience before retaining it.
    ///
    /// # Errors
    ///
    /// Rejects missing or incompatible controllers and reused IDs.
    pub fn compose(&mut self, id: A, first: &A, second: &A) -> Result<(), Invalid> {
        if self.reserved.contains(&id) {
            return Err(Invalid::Collision);
        }
        let a = self
            .entries
            .iter()
            .find(|p| p.id == *first)
            .ok_or(Invalid::Incompatible)?;
        let b = self
            .entries
            .iter()
            .find(|p| p.id == *second)
            .ok_or(Invalid::Incompatible)?;
        if !a.goals.is_subset(&b.starts)
            || b.goals.iter().any(|s| a.policy.contains_key(s))
            || a.policy
                .iter()
                .any(|(s, x)| b.policy.get(s).is_some_and(|y| x != y))
        {
            return Err(Invalid::Incompatible);
        }
        let mut policy = a.policy.clone();
        policy.extend(b.policy.clone());
        self.reserved.insert(id.clone());
        self.entries.push(Skill {
            id,
            starts: a.starts.clone(),
            goals: b.goals.clone(),
            policy,
        });
        Ok(())
    }
}

impl<S: Ord, A: Eq + Clone> Controller<S, A> for Skills<S, A> {
    type Error = Infallible;

    fn offer(&self, observation: &Discrete<S, A>, out: &mut Vec<A>) {
        Controller::offer(&self, observation, out);
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, S, A>],
        out: &mut Vec<Command<A>>,
    ) -> Result<(), Self::Error> {
        Controller::commands(&mut &*self, calls, out)
    }
}

impl<S: Ord, A: Eq + Clone> Controller<S, A> for &Skills<S, A> {
    type Error = Infallible;

    fn offer(&self, observation: &Discrete<S, A>, out: &mut Vec<A>) {
        for p in &self.entries {
            if p.starts.contains(&observation.state)
                && p.policy
                    .get(&observation.state)
                    .is_some_and(|a| observation.actions.contains(a))
            {
                out.push(p.id.clone());
            }
        }
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, S, A>],
        out: &mut Vec<Command<A>>,
    ) -> Result<(), Self::Error> {
        for call in calls {
            let state = &call.observation.state;
            let next = self
                .entries
                .iter()
                .find(|p| p.id == *call.option)
                .filter(|p| !p.goals.contains(state))
                .and_then(|p| p.policy.get(state))
                .filter(|a| call.observation.actions.contains(a));
            out.push(next.map_or(Command::Finish, |a| Command::Act(a.clone())));
        }
        Ok(())
    }
}
