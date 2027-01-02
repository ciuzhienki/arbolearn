//! Play a common prefix once, keeping all policy and environment streams.

use super::*;
use crate::rl::{_runner::Proposal, Decision};
use std::ops::ControlFlow::{self, Break, Continue};

mod shared;
pub use shared::SharedEpisodes;

type Trial<T, E, P> = Result<T, EvalError<E, P>>;

/// Two ordinary evaluations from the same start, in argument order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairedEpisodes<R = f64> {
    /// Decisions shared before the first disagreement. The simulator ran
    /// `episodes[0].steps + episodes[1].steps - common_steps` transitions.
    /// Each macro action counts as one outer decision.
    pub common_steps: usize,
    pub episodes: [Episode<R>; 2],
}

impl EpisodeStart {
    /// Evaluate two policies on the same trial. Share one simulator until
    /// their actions differ, then clone it once to finish both episodes.
    /// Both policies act at every step on their own path. Each has the
    /// same random stream it would have in a separate [`Self::evaluate`],
    /// even when one consumes more draws before the first difference.
    ///
    /// The environment clone must preserve the full simulator state and
    /// evolve independently. Policies must reset their memory and have no
    /// shared side effects. Only use action equality when it implies the
    /// same transition, including hidden state and random draws. For example,
    /// `0.0 == -0.0` even if a simulator uses the sign bit. In that case use
    /// [`Self::paired_by`] with a comparison of the actions' bit patterns.
    ///
    /// For a slice of policies use [`Self::shared`]. For all four combinations
    /// of first and later recommendations from a joint policy use [`Self::cross`].
    ///
    /// # Errors
    ///
    /// The checks of [`Self::evaluate`] apply to both paths. A failure can
    /// leave either policy advanced. No incomplete pair is returned.
    pub fn paired<E, L, R>(
        &self,
        env: E,
        left: &mut L,
        right: &mut R,
        max_steps: usize,
    ) -> Trial<PairedEpisodes<E::Reward>, E::Error, L::Error>
    where
        E: Env<Observation: Clone, Action: PartialEq, Reward: Utility> + Clone,
        L: Policy<E::Observation, Action = E::Action>,
        R: Policy<E::Observation, Action = E::Action, Error = L::Error>,
    {
        self.paired_by(env, left, right, max_steps, PartialEq::eq)
    }

    /// Like [`Self::paired`], taking the left action for both controllers
    /// whenever `same` reports that their effects are interchangeable.
    ///
    /// # Errors
    ///
    /// The same checks as [`Self::paired`] apply.
    pub fn paired_by<E, L, R>(
        &self,
        env: E,
        left: &mut L,
        right: &mut R,
        max_steps: usize,
        same: impl Fn(&E::Action, &E::Action) -> bool,
    ) -> Trial<PairedEpisodes<E::Reward>, E::Error, L::Error>
    where
        E: Env<Observation: Clone, Reward: Utility> + Clone,
        L: Policy<E::Observation, Action = E::Action>,
        R: Policy<E::Observation, Action = E::Action, Error = L::Error>,
    {
        let mut prefix = Prefix::new(self, env, max_steps)?;
        let mut policies = Both {
            left,
            right,
            other: None,
        };
        match prefix.play(&mut policies, &same)? {
            Break(episode) => Ok(PairedEpisodes {
                common_steps: episode.steps,
                episodes: [episode; 2],
            }),
            Continue((_, decision, rng)) => {
                let [a, b] = decision.action;
                Ok(PairedEpisodes {
                    common_steps: prefix.runner.elapsed(),
                    episodes: [
                        prefix.clone().finish(&a, rng, left)?,
                        prefix.finish(&b, decision.info, right)?,
                    ],
                })
            }
        }
    }
}

// Runner tracks the first action stream. Copy it before the first draw
// only. The second stream must survive agreement on earlier actions.
struct Both<'a, L, R> {
    left: &'a mut L,
    right: &'a mut R,
    other: Option<Rng>,
}

impl<O, L, R> Policy<O> for Both<'_, L, R>
where
    L: Policy<O>,
    R: Policy<O, Action = L::Action, Error = L::Error>,
{
    type Action = [L::Action; 2];
    type Info = Rng;
    type Error = L::Error;

    fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
        self.other = None;
    }

    fn act(&mut self, obs: &O, rng: &mut Rng) -> Result<Decision<Self::Action, Rng>, Self::Error> {
        let other = self.other.get_or_insert_with(|| rng.clone());
        let a = self.left.act(obs, rng)?.action;
        let b = self.right.act(obs, other)?.action;
        Ok(Decision {
            action: [a, b],
            info: other.clone(),
        })
    }
}

#[derive(Clone)]
pub(super) struct Prefix<E: Env<Observation: Clone, Reward: Utility>> {
    pub(super) runner: Runner<E>,
    pub(super) total: Continuation<E::Reward>,
}

type Progress<E, P> = ControlFlow<Episode<<E as Env>::Reward>, Proposal<E, P>>;

impl<E: Env<Observation: Clone, Reward: Utility>> Prefix<E> {
    pub(super) fn new<P>(
        start: &EpisodeStart,
        env: E,
        max_steps: usize,
    ) -> Trial<Self, E::Error, P> {
        let limit = NonZeroUsize::new(max_steps).ok_or(EvalError::EmptyBudget)?;
        Ok(Self {
            runner: Runner::from_seeds(env, start.0.clone()).with_time_limit(limit),
            total: Continuation::new(E::Reward::zero()),
        })
    }

    /// Stop with a complete shared episode or two unplayed proposals.
    pub(super) fn play<P>(
        &mut self,
        policy: &mut P,
        same: &impl Fn(&E::Action, &E::Action) -> bool,
    ) -> Trial<Progress<E, P>, E::Error, P::Error>
    where
        P: Policy<E::Observation, Action = [E::Action; 2]>,
    {
        loop {
            let (obs, decision, rng) = self
                .runner
                .propose(policy)
                .map_err(EvalError::Interaction)?;
            let [a, b] = &decision.action;
            if !same(a, b) {
                return Ok(Continue((obs, decision, rng)));
            }
            if let Some(end) = self.advance(a, rng)? {
                return Ok(Break(end));
            }
        }
    }

    pub(super) fn advance<P>(
        &mut self,
        action: &E::Action,
        rng: Rng,
    ) -> Trial<Option<Episode<E::Reward>>, E::Error, P> {
        let (score, last) = self
            .runner
            .score_step(action, rng)
            .map_err(EvalError::Interaction)?;
        self.total = record(self.total, score)?;
        Ok(last.map(|next| Episode {
            reward: self.total.value(),
            steps: self.runner.elapsed(),
            end: next.end,
        }))
    }

    fn finish<P>(
        mut self,
        action: &E::Action,
        rng: Rng,
        policy: &mut P,
    ) -> EpisodeResult<E::Reward, E::Error, P::Error>
    where
        P: Policy<E::Observation, Action = E::Action>,
    {
        if let Some(end) = self.advance(action, rng)? {
            Ok(end)
        } else {
            continue_episode(&mut self.runner, policy, self.total, |_, _, _| {})
        }
    }
}

#[cfg(test)]
mod tests;
