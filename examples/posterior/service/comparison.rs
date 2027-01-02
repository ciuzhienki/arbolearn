//! Condition either on the endpoint word or on the two proposals before the final transfer.

use super::{Batch, Context, Decision, EpsilonGreedy, PlanError, Rng, Step, Training, scored};
use crate::sampler::Pair;

#[derive(Debug)]
pub(super) enum Evidence<A> {
    Word(Context<A>),
    Pair { first: A, winner: A, pair: Pair },
}

impl<A: Copy + Eq> Evidence<A> {
    pub(super) fn probability(&self, action: &A) -> Option<f64> {
        self.mixed(action, 1., 0.)
    }

    pub(super) fn mixed(&self, action: &A, keep: f64, uniform: f64) -> Option<f64> {
        match self {
            Self::Word(ctx) => ctx.mixed(action, keep, uniform),
            Self::Pair {
                first,
                winner,
                pair,
            } => {
                // The smallest positive coin probability is at least the reciprocal of the squared upper bound.
                let base = if first == action {
                    pair.probability(pair.first())
                } else if winner == action {
                    pair.probability(pair.winner())
                } else {
                    0.
                };
                Some(keep * base + uniform)
            }
        }
    }
}

impl<A: Copy + Eq> Batch<A> {
    pub(super) fn compare(
        self,
        actions: &[A],
        training: Training,
        exploration: EpsilonGreedy,
        coupled: bool,
        rng: &mut Rng,
    ) -> Result<Decision<A, Step<A>>, PlanError> {
        let Self {
            plan,
            replies,
            m,
            scores,
            mut trial,
        } = self;
        let word = if coupled {
            None
        } else {
            Some(Context::new(actions, &plan, &m).map_err(|_| PlanError::InvalidPolicy)?)
        };
        let gain = plan
            .improvement(&m, &scores)
            .map_err(|_| PlanError::InvalidPolicy)?;
        let pairs = plan
            .paired(&m, &mut || trial.next_u64())
            .map_err(|_| PlanError::InvalidPolicy)?;
        let &[first, b, c, d] = pairs.as_slice() else {
            return Err(PlanError::InvalidPolicy);
        };
        let resolve = |i| scored(&replies, &m, i);
        let reference = resolve(first.first())?;
        let winner = resolve(first.winner())?;
        let draws = [
            winner,
            resolve(b.winner())?,
            resolve(c.winner())?,
            resolve(d.winner())?,
        ];
        let (action, context) = if let Some(context) = word {
            (winner.action, Evidence::Word(context))
        } else {
            let played = resolve(first.play(&mut || trial.next_u64()))?;
            (
                played.action,
                Evidence::Pair {
                    first: reference.action,
                    winner: winner.action,
                    pair: first,
                },
            )
        };
        *rng = trial;
        Ok(Decision {
            action,
            info: Step {
                draws,
                training,
                reference,
                gain,
                context,
                exploration,
            },
        })
    }
}
