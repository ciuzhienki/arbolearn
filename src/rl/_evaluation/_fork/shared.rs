//! Evaluate each distinct action prefix once, even after the first split.

use super::*;

/// Complete episodes from one start, in the order of the supplied policies.
#[derive(Clone, Debug, PartialEq)]
pub struct SharedEpisodes<R = f64> {
    pub episodes: Vec<Episode<R>>,
    /// Actual calls to [`Env::step`]. A macro action counts once regardless
    /// of its duration or the number of policies that selected it together.
    pub transitions: usize,
}

impl<R> SharedEpisodes<R> {
    /// Total decisions by all policies, counting each shared step once per policy.
    #[must_use]
    pub fn logical_steps(&self) -> usize {
        self.episodes.iter().map(|episode| episode.steps).sum()
    }
}

impl EpisodeStart {
    /// Evaluate a group of fixed policies from one reset. Policies with the
    /// same action history share a simulator. At a disagreement each distinct
    /// action gets its own branch. Branches never rejoin.
    ///
    /// Each policy keeps its own memory and the random stream it would see
    /// in [`Self::evaluate`]. As in [`Self::paired`], the environment must clone
    /// independently, equal actions must have identical effects including on
    /// hidden state and randomness, and policies must have no shared side effects.
    /// If the simulator distinguishes `0.0` and `-0.0`, use an action type
    /// whose equality compares the bit patterns.
    ///
    /// # Errors
    ///
    /// An empty slice or a zero time limit returns [`EvalError::EmptyBudget`].
    /// Any failure of [`Self::evaluate`] aborts the group. Policies may have
    /// advanced, but no partial results are returned.
    pub fn shared<E, P>(
        &self,
        env: E,
        policies: &mut [P],
        max_steps: usize,
    ) -> Trial<SharedEpisodes<E::Reward>, E::Error, P::Error>
    where
        E: Env<Observation: Clone, Action: PartialEq, Reward: Utility> + Clone,
        P: Policy<E::Observation, Action = E::Action>,
    {
        let prefix = Prefix::new(self, env, max_steps)?;
        let mut episodes = vec![
            Episode {
                reward: E::Reward::zero(),
                steps: 0,
                end: End::Continuing,
            };
            policies.len()
        ];
        let mut members = policies.iter_mut().zip(&mut episodes);
        let group = Group {
            first: members.next().ok_or(EvalError::EmptyBudget)?,
            peers: members.map(|member| (member, None)).collect(),
        };
        let mut open = vec![(prefix, group)];
        let mut transitions = 0;
        while let Some((mut path, mut group)) = open.pop() {
            loop {
                if group.peers.is_empty() {
                    let before = path.runner.elapsed();
                    let (policy, slot) = group.first;
                    *slot = continue_episode(&mut path.runner, policy, path.total, |_, _, _| {})?;
                    transitions += slot.steps - before;
                    break;
                }
                let (_, decision, rng) = path
                    .runner
                    .propose(&mut group)
                    .map_err(EvalError::Interaction)?;
                transitions += 1 + decision.info.len();
                for (action, other, stream) in decision.info {
                    let mut branch = path.clone();
                    if let Some(end) = branch.advance(&action, stream)? {
                        other.complete(end);
                    } else {
                        open.push((branch, other));
                    }
                }
                if let Some(end) = path.advance(&decision.action, rng)? {
                    group.complete(end);
                    break;
                }
            }
        }
        Ok(SharedEpisodes {
            episodes,
            transitions,
        })
    }
}

// Move each policy with its output slot. The runner owns the first policy's
// stream. Peers copy its initial state before any policy draws.
type Member<'a, P, R> = (&'a mut P, &'a mut Episode<R>);

struct Group<'a, P, R> {
    first: Member<'a, P, R>,
    peers: Vec<(Member<'a, P, R>, Option<Rng>)>,
}

impl<P, R: Copy> Group<'_, P, R> {
    fn complete(self, episode: Episode<R>) {
        *self.first.1 = episode;
        for ((_, slot), _) in self.peers {
            *slot = episode;
        }
    }
}

impl<O, P: Policy<O, Action: PartialEq>, R> Policy<O> for Group<'_, P, R> {
    type Action = P::Action;
    type Info = Vec<(P::Action, Self, Rng)>;
    type Error = P::Error;

    fn reset(&mut self) {
        self.first.0.reset();
        for ((policy, _), stream) in &mut self.peers {
            policy.reset();
            *stream = None;
        }
    }

    fn act(
        &mut self,
        obs: &O,
        rng: &mut Rng,
    ) -> Result<Decision<Self::Action, Self::Info>, Self::Error> {
        let initial = rng.clone();
        let action = self.first.0.act(obs, rng)?.action;
        let mut forks = Self::Info::new();
        // Retain the original vector on agreement. Allocate only at splits.
        let mut kept = 0;
        while let Some(((policy, _), stream)) = self.peers.get_mut(kept) {
            let stream = stream.get_or_insert_with(|| initial.clone());
            let next = policy.act(obs, stream)?.action;
            if next == action {
                kept += 1;
            } else if let Some((_, group, _)) = forks.iter_mut().find(|(a, _, _)| *a == next) {
                group.peers.push(self.peers.swap_remove(kept));
            } else {
                let rng = stream.clone();
                let (first, _) = self.peers.swap_remove(kept);
                forks.push((
                    next,
                    Self {
                        first,
                        peers: vec![],
                    },
                    rng,
                ));
            }
        }
        Ok(Decision {
            action,
            info: forks,
        })
    }
}

#[cfg(test)]
mod tests;
