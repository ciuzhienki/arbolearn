//! Frozen PPO snapshots are also batch predictors and samplers for the search tree.

use super::{Categorical, Error, Gaussian, LatentAction, Rng};
use arbolearn::rl::Discrete;
use arbolearn::rl::planning::{Proposal, proposals::Prediction};

/// `Ppo::policy` samples the same latent draw as the actor. With `Ppo::greedy` every draw is the mode in latent space, so it offers no exploration.
impl<S: AsRef<[f32]>, M, const D: usize> Proposal<S> for Gaussian<M, D> {
    type Action = [f32; D];
    type Candidate = LatentAction<D>;
    type Parameters = [f32; D];
    type Error = Error;

    fn predict(&mut self, states: &[&S], out: &mut Vec<Prediction<[f32; D]>>) -> Result<(), Error> {
        let predictions = Gaussian::predict(self, states)?;
        out.extend(predictions.into_iter().map(|estimate| Prediction {
            policy: estimate.location,
            value: f64::from(estimate.value),
        }));
        Ok(())
    }

    fn draw(
        &self,
        _: &S,
        location: &[f32; D],
        _: usize,
        rng: &mut Rng,
    ) -> Result<LatentAction<D>, Error> {
        LatentAction::new(self.sample_latent(*location, rng)?)
    }

    fn action(&self, candidate: LatentAction<D>) -> Self::Action {
        candidate.action()
    }
}

/// Draw legal slots with replacement. A greedy snapshot assigns its full prior to the first mode, even for an enumerated decision. Each repeated slot has its own search statistics. `CategoricalPpo::distill` sums their target probabilities.
impl<S: AsRef<[f32]>, M> Proposal<Discrete<S, usize>> for Categorical<M> {
    type Action = usize;
    type Candidate = usize;
    type Parameters = Vec<f64>;
    type Error = Error;

    fn predict(
        &mut self,
        states: &[&Discrete<S, usize>],
        out: &mut Vec<Prediction<Vec<f64>>>,
    ) -> Result<(), Error> {
        let predictions = Categorical::predict(self, states)?;
        for mut estimate in predictions {
            self.apply_mode(&mut estimate.probabilities)?;
            out.push(Prediction {
                policy: estimate.probabilities,
                value: f64::from(estimate.value),
            });
        }
        Ok(())
    }

    fn draw(
        &self,
        state: &Discrete<S, usize>,
        policy: &Vec<f64>,
        _: usize,
        rng: &mut Rng,
    ) -> Result<usize, Error> {
        let (i, _) = self
            .selection()
            .draw(policy.iter().copied(), rng)
            .ok_or(Error::Output)?;
        state.actions.get(i).copied().ok_or(Error::ActionSlot)
    }

    fn action(&self, candidate: usize) -> usize {
        candidate
    }
}
