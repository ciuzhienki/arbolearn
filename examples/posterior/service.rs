//! Experimental one-step teacher. The first sample is the action.
//! The returned value is a separate estimate of the posterior mean.
//! A sampled frequency is not the probability of the played action.

pub use crate::sampler;
#[path = "service/comparison.rs"]
mod comparison;
use comparison::Evidence;
#[cfg(test)]
#[path = "service/tests.rs"]
mod tests;

use crate::sampler::behavior::Context;
use arbolearn::rl::control::{ActionProbability, EpsilonGreedy};
use arbolearn::rl::planning::{Model, PlanError, Planner};
use arbolearn::rl::{Decision, Discrete, Policy};
use arbolearn::rng::Rng;
use sampler::{Plan, Training};
use std::hash::Hash;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample<A> {
    pub action: A,
    pub multiplier: u64,
    pub score: f64,
}

#[derive(Debug, PartialEq)]
pub struct Label<A> {
    pub draws: [Sample<A>; 4],
    pub value: f64,
}

/// Both functions and the model must be deterministic and independent of which other actions are evaluated. Supply the prior before inference.
pub struct Teacher<'a, M, A, P, F> {
    pub planner: &'a mut Planner<M, A>,
    pub prior: P,
    pub bounds: (u64, u64),
    pub multiplier: F,
}

// Keep the user's mask intact even when the underlying model unwinds.
struct Mask<'a, M, A> {
    planner: &'a mut Planner<M, A>,
    original: Vec<A>,
}

impl<M, A> Drop for Mask<'_, M, A> {
    fn drop(&mut self) {
        self.planner.spec.exclude = std::mem::take(&mut self.original);
    }
}

pub(crate) fn query<S, A: Copy + Eq, M: Model<S, A, Utility = f64>>(
    planner: &mut Planner<M, A>,
    obs: &Discrete<S, A>,
    live: &[A],
    paid: &[usize],
) -> Result<Vec<(A, f64)>, PlanError> {
    let mut exclude = planner.spec.exclude.clone();
    let mut slots = paid.iter().copied().peekable();
    for (i, &a) in live.iter().enumerate() {
        if slots.peek() == Some(&i) {
            slots.next();
        } else {
            exclude.push(a);
        }
    }
    let original = std::mem::replace(&mut planner.spec.exclude, exclude);
    let guard = Mask { planner, original };
    let mut rows = guard.planner.one_step().values(&[obs])?;
    let row = rows.pop().ok_or(PlanError::NoAction)?;
    Ok(row.values)
}

impl<S, A, M, P, F> Policy<Discrete<S, A>> for Teacher<'_, M, A, P, F>
where
    A: Copy + Eq,
    M: Model<S, A, Utility = f64>,
    P: Fn(&Discrete<S, A>, A) -> u64,
    F: Fn(A, f64) -> u64,
{
    type Action = A;
    type Info = Label<A>;
    type Error = PlanError;

    fn act(
        &mut self,
        obs: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<Decision<A, Label<A>>, PlanError> {
        self.ask(obs, rng)?.act(rng)
    }
}

/// Estimate a gradient, a change in expected score, and the conditional mass of the chosen action.
pub struct ForTraining<T> {
    teacher: T,
    exploration: EpsilonGreedy,
    coupled: bool,
}

impl<T> ForTraining<T> {
    pub fn new(teacher: T) -> Self {
        Self {
            teacher,
            exploration: EpsilonGreedy::GREEDY,
            coupled: false,
        }
    }

    /// Couple play to the first prior ticket. This changes the random stream and the information used to record behavior. Uniform exploration can subsequently replace the action.
    #[must_use]
    pub fn with_coupling(mut self) -> Self {
        self.coupled = true;
        self
    }

    /// Configure exploration here, before wrapping in `Collector::new`. A separate outer mixture may need a base mass below the binary64 range even when the final probability is ordinary.
    #[must_use]
    pub fn with_exploration(mut self, exploration: EpsilonGreedy) -> Self {
        self.exploration = exploration;
        self
    }
}

#[derive(Debug)]
pub struct Step<A> {
    /// The four original posterior proposals before coupling or exploration.
    pub draws: [Sample<A>; 4],
    pub training: Training,
    /// First prior ticket for the play proposal.
    pub reference: Sample<A>,
    /// Estimate of the posterior score minus the prior score, before any external exploration.
    pub gain: f64,
    context: Evidence<A>,
    exploration: EpsilonGreedy,
}

impl<S, A, M, P, F> Policy<Discrete<S, A>> for ForTraining<Teacher<'_, M, A, P, F>>
where
    A: Copy + Eq + Hash,
    M: Model<S, A, Utility = f64>,
    P: Fn(&Discrete<S, A>, A) -> u64,
    F: Fn(A, f64) -> u64,
{
    type Action = A;
    type Info = Step<A>;
    type Error = PlanError;

    fn act(
        &mut self,
        obs: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<Decision<A, Step<A>>, PlanError> {
        // Exploration can choose any observed action. Keep hard exclusions out of the observation.
        if self
            .teacher
            .planner
            .spec
            .exclude
            .iter()
            .any(|a| obs.actions.contains(a))
        {
            return Err(PlanError::InvalidPolicy);
        }
        let e = self.exploration.epsilon();
        if e > 0. && e / obs.actions.len() as f64 == 0. {
            return Err(PlanError::InvalidPolicy);
        }
        let batch = self.teacher.ask(obs, rng)?;
        let training = batch
            .plan
            .training(&batch.m, &batch.scores)
            .map_err(|_| PlanError::InvalidPolicy)?;
        let mut trial = rng.clone();
        let choice = batch.compare(
            &obs.actions,
            training,
            self.exploration,
            self.coupled,
            &mut trial,
        )?;
        let action = if e == 0. {
            choice.action
        } else {
            // Draw the mixture after play. The behavior mass integrates over the final play and exploration draws.
            let scores: Vec<_> = obs
                .actions
                .iter()
                .map(|a| f64::from(*a == choice.action))
                .collect();
            self.exploration
                .choose(obs, &scores, &mut trial)
                .map_err(|_| PlanError::InvalidPolicy)?
                .action
        };
        *rng = trial;
        Ok(Decision {
            action,
            info: choice.info,
        })
    }
}

impl<S, A: Copy + Eq, T> ActionProbability<Discrete<S, A>, A, Step<A>> for ForTraining<T> {
    fn action_probability(
        &self,
        obs: &Discrete<S, A>,
        decision: &Decision<A, Step<A>>,
        action: &A,
    ) -> Option<f64> {
        let info = &decision.info;
        let e = info.exploration.epsilon();
        if e == 0. {
            return info.context.probability(action);
        }
        if !obs.actions.contains(action) {
            return Some(0.);
        }
        info.context
            .mixed(action, 1. - e, e / obs.actions.len() as f64)
    }
}

impl<A: Copy + Eq, M, P, F> Teacher<'_, M, A, P, F> {
    fn ask<S>(&mut self, obs: &Discrete<S, A>, rng: &Rng) -> Result<Batch<A>, PlanError>
    where
        M: Model<S, A, Utility = f64>,
        P: Fn(&Discrete<S, A>, A) -> u64,
        F: Fn(A, f64) -> u64,
    {
        let live: Vec<_> = obs
            .actions
            .iter()
            .copied()
            .filter(|a| !self.planner.spec.exclude.contains(a))
            .collect();
        if live.is_empty() {
            return Err(PlanError::NoAction);
        }
        let prior: Vec<_> = live.iter().map(|&a| (self.prior)(obs, a)).collect();
        prepare(&live, &prior, self.bounds, rng, &self.multiplier, |paid| {
            query(self.planner, obs, &live, paid)
        })
    }
}

/// Apply the same teacher directly to an already validated legal menu.
/// The caller supplies distinct actions in prior order. Return one deterministic (action, score) per requested slot, in request order.
pub fn four<A: Copy + Eq>(
    actions: &[A],
    prior: &[u64],
    (low, high): (u64, u64),
    rng: &mut Rng,
    multiplier: impl Fn(A, f64) -> u64,
    evaluate: impl FnOnce(&[usize]) -> Result<Vec<(A, f64)>, PlanError>,
) -> Result<Decision<A, Label<A>>, PlanError> {
    prepare(actions, prior, (low, high), rng, multiplier, evaluate)?.act(rng)
}

struct Batch<A> {
    plan: Plan,
    replies: Vec<(A, f64)>,
    m: Vec<u64>,
    scores: Vec<f64>,
    trial: Rng,
}

fn prepare<A: Copy + Eq>(
    actions: &[A],
    prior: &[u64],
    (low, high): (u64, u64),
    rng: &Rng,
    multiplier: impl Fn(A, f64) -> u64,
    evaluate: impl FnOnce(&[usize]) -> Result<Vec<(A, f64)>, PlanError>,
) -> Result<Batch<A>, PlanError> {
    if actions.len() != prior.len() {
        return Err(PlanError::InvalidPolicy);
    }
    let mut trial = rng.clone();
    let mut next = || trial.next_u64();
    let plan = Plan::draw(prior, low, high, 4, &mut next).map_err(|_| PlanError::InvalidPolicy)?;
    let replies = evaluate(plan.needs())?;
    if replies.len() != plan.needs().len()
        || replies
            .iter()
            .zip(plan.needs())
            .any(|(&(a, q), &i)| Some(&a) != actions.get(i) || !(-1.0..=1.0).contains(&q))
    {
        return Err(PlanError::InvalidPolicy);
    }
    let m: Vec<_> = replies.iter().map(|&(a, q)| multiplier(a, q)).collect();
    let scores: Vec<_> = replies.iter().map(|&(_, q)| q).collect();
    Ok(Batch {
        plan,
        replies,
        m,
        scores,
        trial,
    })
}

impl<A: Copy> Batch<A> {
    fn act(self, rng: &mut Rng) -> Result<Decision<A, Label<A>>, PlanError> {
        let value = self
            .plan
            .value(&self.m, &self.scores)
            .map_err(|_| PlanError::InvalidPolicy)?;
        let draws = self.draw(rng)?;
        Ok(Decision {
            action: draws[0].action,
            info: Label { draws, value },
        })
    }

    fn draw(self, rng: &mut Rng) -> Result<[Sample<A>; 4], PlanError> {
        let Self {
            plan,
            replies,
            m,
            mut trial,
            ..
        } = self;
        let won = plan
            .finish(&m, &mut || trial.next_u64())
            .map_err(|_| PlanError::InvalidPolicy)?;
        let sample = |&i: &usize| scored(&replies, &m, i);
        let [a, b, c, d] = won.as_slice() else {
            return Err(PlanError::InvalidPolicy);
        };
        let draws = [sample(a)?, sample(b)?, sample(c)?, sample(d)?];
        *rng = trial;
        Ok(draws)
    }
}

fn scored<A: Copy>(replies: &[(A, f64)], m: &[u64], i: usize) -> Result<Sample<A>, PlanError> {
    let &(action, score) = replies.get(i).ok_or(PlanError::InvalidPolicy)?;
    let &multiplier = m.get(i).ok_or(PlanError::InvalidPolicy)?;
    Ok(Sample {
        action,
        multiplier,
        score,
    })
}
