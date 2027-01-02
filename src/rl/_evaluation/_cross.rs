//! Branch a real episode at the first differing recommendation.

use super::{_fork::Prefix, *};
use crate::rl::Decision;
use std::ops::ControlFlow::{Break, Continue};

/// One path through a crossed policy comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intervention<R = f64> {
    /// Entire episode, including the common prefix.
    pub episode: Episode<R>,
    /// Decisions at which the second action was played and differed from the first.
    pub changes: usize,
}

/// Four outcomes obtained from [`EpisodeStart::cross`].
#[derive(Clone, Debug, PartialEq)]
pub struct Crossed<O, A, I = (), R = f64> {
    /// Number of actions taken before the first disagreement. If the two
    /// controllers always agree this is the whole episode length.
    pub common_steps: usize,
    /// The observation, recommendations and policy data at that disagreement.
    pub fork: Option<(O, Decision<[A; 2], I>)>,
    /// `paths[first][later]` plays recommendation `first` once at the fork
    /// and recommendation `later` thereafter. Indices 0 and 1 refer to the
    /// order in the policy's action pair. The diagonal runs each controller
    /// throughout the episode.
    pub paths: [[Intervention<R>; 2]; 2],
}

/// The four paths or the first failure in any branch.
pub type CrossResult<E, P> = Result<
    Crossed<
        <E as Env>::Observation,
        <E as Env>::Action,
        <P as Policy<<E as Env>::Observation>>::Info,
        <E as Env>::Reward,
    >,
    EvalError<<E as Env>::Error, <P as Policy<<E as Env>::Observation>>::Error>,
>;

impl EpisodeStart {
    /// Separate the effect of the first changed action from that of using
    /// a different controller in all later states. The policy returns two
    /// recommendations from the same observation, for example from two
    /// visit counts in a single search. To evaluate just two independent
    /// policies, sharing the same prefix, use [`Self::paired`].
    ///
    /// Play the common prefix once. At the first difference, clone the
    /// simulator and apply each action once with the same dynamics stream.
    /// After each action continue with each controller on its own copy.
    /// All paths retain the original step limit and reward accumulator.
    ///
    /// Clones of the environment and policy must preserve their current
    /// state and evolve independently. Both recommendations must be valid
    /// after either earlier choice. A pair of recurrent policies that each
    /// assumes its last recommendation was played may violate this contract.
    /// The action generator is shared within a pair. Its consumption is
    /// determined by the joint policy, even if both recommendations agree.
    ///
    /// `PartialEq` must identify actions that have identical effects on
    /// the environment. For a different notion of equality, such as
    /// bitwise equality of continuous controls, use [`Self::cross_by`].
    ///
    /// # Errors
    ///
    /// The same checks as [`Self::evaluate`] apply to every path.
    pub fn cross<E, P>(&self, env: E, policy: P, max_steps: usize) -> CrossResult<E, P>
    where
        E: Env<Observation: Clone, Action: PartialEq, Reward: Utility> + Clone,
        P: Policy<E::Observation, Action = [E::Action; 2]> + Clone,
    {
        self.cross_by(env, policy, max_steps, PartialEq::eq)
    }

    /// As [`Self::cross`] with a custom equivalence relation on actions.
    /// Before the first difference the first action represents both
    /// recommendations. Only group actions with interchangeable effects,
    /// including on hidden simulator state and random draws. The same
    /// relation determines the change counts after the split.
    ///
    /// # Errors
    ///
    /// The same checks as [`Self::cross`] apply.
    pub fn cross_by<E, P>(
        &self,
        env: E,
        policy: P,
        max_steps: usize,
        same: impl Fn(&E::Action, &E::Action) -> bool,
    ) -> CrossResult<E, P>
    where
        E: Env<Observation: Clone, Reward: Utility> + Clone,
        P: Policy<E::Observation, Action = [E::Action; 2]> + Clone,
    {
        self.inspect_fork(env, policy, max_steps, same, |_| {})
    }

    /// As [`Self::cross_by`], also inspect the environment at the first
    /// difference. The callback runs once before either action takes
    /// effect and does not run when both policies agree throughout.
    /// Use it to record hidden simulator coordinates for a separate
    /// diagnostic. Treat the environment as read-only, including any
    /// shared state. The callback may run before a later branch fails.
    ///
    /// # Errors
    ///
    /// The same checks as [`Self::cross`] apply to the complete paths.
    pub fn inspect_fork<E, P>(
        &self,
        env: E,
        mut policy: P,
        max_steps: usize,
        same: impl Fn(&E::Action, &E::Action) -> bool,
        inspect: impl FnOnce(&E),
    ) -> CrossResult<E, P>
    where
        E: Env<Observation: Clone, Reward: Utility> + Clone,
        P: Policy<E::Observation, Action = [E::Action; 2]> + Clone,
    {
        let mut prefix = Prefix::new(self, env, max_steps)?;
        let (obs, decision, rng) = match prefix.play(&mut policy, &same)? {
            Break(episode) => {
                return Ok(Crossed {
                    common_steps: episode.steps,
                    fork: None,
                    paths: [[Intervention {
                        episode,
                        changes: 0,
                    }; 2]; 2],
                });
            }
            Continue(fork) => fork,
        };
        inspect(prefix.runner.env());
        let common_steps = prefix.runner.elapsed();
        let branch = |mut path: Prefix<E>, action, first| {
            if let Some(episode) = path.advance(action, rng.clone())? {
                return Ok([Intervention {
                    episode,
                    changes: first,
                }; 2]);
            }
            Ok([
                finish_path(
                    path.runner.clone(),
                    policy.clone(),
                    path.total,
                    first,
                    false,
                    &same,
                )?,
                finish_path(path.runner, policy.clone(), path.total, first, true, &same)?,
            ])
        };
        let [a, b] = &decision.action;
        let paths = [branch(prefix.clone(), a, 0)?, branch(prefix, b, 1)?];
        Ok(Crossed {
            common_steps,
            fork: Some((obs, decision)),
            paths,
        })
    }
}

type PathResult<R, E, P> = Result<Intervention<R>, EvalError<E, P>>;

fn finish_path<E, P>(
    mut runner: Runner<E>,
    mut policy: P,
    prefix: Continuation<E::Reward>,
    mut changes: usize,
    second: bool,
    same: &impl Fn(&E::Action, &E::Action) -> bool,
) -> PathResult<E::Reward, E::Error, P::Error>
where
    E: Env<Observation: Clone, Reward: Utility>,
    P: Policy<E::Observation, Action = [E::Action; 2]>,
{
    let episode = continue_episode(
        &mut runner,
        &mut |obs: &E::Observation, rng: &mut Rng| {
            let [a, b] = policy.act(obs, rng)?.action;
            changes += usize::from(second && !same(&a, &b));
            Ok(Decision::new(if second { b } else { a }))
        },
        prefix,
        |_, _, _| {},
    )?;
    Ok(Intervention { episode, changes })
}

#[cfg(test)]
mod tests;
