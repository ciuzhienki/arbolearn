//! Fixed-variance diagonal Gaussian policies with a bounded action transform.

use super::Error;
use arbolearn::rl::{BatchInput, BatchPolicy, Decision, Policy};
use arbolearn::rng::Rng;
use std::sync::Arc;

/// A location in unconstrained coordinates, plus the predicted return.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate<const D: usize> {
    pub location: [f32; D],
    pub value: f32,
}

/// Data saved by a frozen policy for the next PPO update. Keeping the draw before `tanh` avoids inverting a saturated action (which could equal exactly -1 or 1 in floating point).
#[derive(Clone, Debug)]
pub struct Draw<const D: usize> {
    pub(super) estimate: Estimate<D>,
    pub(super) latent: [f32; D],
    pub(super) version: Option<Arc<()>>,
}

impl<const D: usize> Draw<D> {
    pub fn estimate(&self) -> Estimate<D> {
        self.estimate
    }
    pub fn latent(&self) -> &[f32; D] {
        &self.latent
    }
}

/// A frozen snapshot. Sampled actions and deterministic test actions both lie in `[-1, 1]^D`. Rescale them in the environment when physical units differ.
#[derive(Clone, Debug)]
pub struct Gaussian<M, const D: usize> {
    pub(super) head: crate::_inference::Inference<M>,
    pub(super) deviation: f32,
    pub(super) version: Option<Arc<()>>,
}
type Choice<const D: usize> = Decision<[f32; D], Draw<D>>;

#[cfg(feature = "cuda-graph")]
impl<M: crate::_capture::Snapshot, const D: usize> crate::PrepareCudaGraph for Gaussian<M, D> {
    type Prepared = Gaussian<crate::Captured<M>, D>;

    fn prepare_cuda_graph(self, ordinal: usize, rows: usize) -> Result<Self::Prepared, Error> {
        Ok(Gaussian {
            head: self.head.capture(ordinal, rows)?,
            version: self.version,
            deviation: self.deviation,
        })
    }
}

impl<M, const D: usize> Gaussian<M, D> {
    /// Predict one location and one value per observation, using a single batch.
    ///
    /// # Errors
    ///
    /// Rejects malformed features or a wrong-shaped or non-finite model output.
    pub fn predict<S: AsRef<[f32]>>(&self, observations: &[&S]) -> Result<Vec<Estimate<D>>, Error> {
        self.estimates(observations.iter().copied())
    }

    fn estimates<'a, S: AsRef<[f32]> + 'a>(
        &self,
        observations: impl ExactSizeIterator<Item = &'a S>,
    ) -> Result<Vec<Estimate<D>>, Error> {
        let scores = self.head.features(observations.map(Ok))?;
        scores
            .chunks_exact(D + 1)
            .map(|row| {
                let (&value, location) = row.split_last().ok_or(Error::Output)?;
                Ok(Estimate {
                    location: location.try_into().map_err(|_| Error::Output)?,
                    value,
                })
            })
            .collect()
    }

    pub(super) fn sample_latent(
        &self,
        location: [f32; D],
        rng: &mut Rng,
    ) -> Result<[f32; D], Error> {
        let mut latent = location;
        if self.version.is_some() {
            for pair in latent.chunks_mut(2) {
                for (sample, z) in pair.iter_mut().zip(rng.normal_pair()) {
                    *sample += self.deviation * z as f32;
                    if !sample.is_finite() {
                        return Err(Error::Output);
                    }
                }
            }
        }
        Ok(latent)
    }

    fn choose(&self, estimate: Estimate<D>, rng: &mut Rng) -> Result<Choice<D>, Error> {
        let latent = self.sample_latent(estimate.location, rng)?;
        Ok(Decision {
            action: latent.map(f32::tanh),
            info: Draw {
                estimate,
                latent,
                version: self.version.clone(),
            },
        })
    }
}

impl<S: AsRef<[f32]>, M, const D: usize> Policy<S> for Gaussian<M, D> {
    type Action = [f32; D];
    type Info = Draw<D>;
    type Error = Error;
    fn act(&mut self, obs: &S, rng: &mut Rng) -> Result<Choice<D>, Error> {
        let estimate = self.predict(&[obs])?.pop().ok_or(Error::Output)?;
        self.choose(estimate, rng)
    }
}

impl<S: AsRef<[f32]>, M, const D: usize> BatchPolicy<S> for Gaussian<M, D> {
    type Action = [f32; D];
    type Info = Draw<D>;
    type Error = Error;
    fn act_batch(&mut self, inputs: &mut [BatchInput<S>]) -> Result<Vec<Choice<D>>, Error> {
        let estimates = self.estimates(inputs.iter().map(BatchInput::observation))?;
        inputs
            .iter_mut()
            .zip(estimates)
            .map(|(item, estimate)| self.choose(estimate, item.parts().1))
            .collect()
    }
}
