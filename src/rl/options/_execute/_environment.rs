//! Connect the shared option executor to a real environment.

use super::{Controller, Discrete, End, Error, Info, Input, Lane, Options, Outcome, Row, Utility};
use crate::rl::{Env, options::append_options};
use crate::rng::{Rng, mix64};
use crate::utility::Continuation;
use std::num::NonZeroUsize;

impl<C> Options<C> {
    /// Wrap real dynamics. Each reset derives an option stream from `seed`
    /// and the incoming reset generator state without advancing that generator.
    /// Reusing both inputs replays the stream, regardless of earlier episode lengths. [`crate::rl::Runner`] supplies a fresh reset stream per episode.
    /// Use [`Self::nested`] for inner executors to separate their policy draws even with identical seeds. Independently constructed wrappers at the same level must use distinct seeds for independent draws.
    pub fn environment<E: Env>(self, inner: E, seed: u64) -> OptionEnv<E, C> {
        OptionEnv {
            inner,
            options: self,
            current: None,
            offers: Vec::new(),
            last: None,
            stream_key: mix64(seed.wrapping_add(u64::from_be_bytes(*b"options\0"))),
            seeds: Rng::new(seed),
            primitive_limit: None,
            elapsed: 0,
        }
    }
}

// Info exposes the rounded sum. Keep just its correction so an outer decision or episode can accumulate the two parts without rounding again.
#[derive(Clone, Copy, Debug)]
struct Completed<R> {
    info: Info<R>,
    correction: R,
}

/// A real environment exposing primitive actions and options. Construct with [`Options::environment`]. A direct call can retry after [`Error::Cancelled`] without moving the environment or consuming a seed. Through [`crate::rl::Runner`], every environment error triggers a reset before the next action. A runner's time limit counts decisions.
#[derive(Clone, Debug)]
pub struct OptionEnv<E: Env, C> {
    pub inner: E,
    pub options: Options<C>,
    current: Option<E::Observation>,
    offers: Vec<E::Action>,
    last: Option<Completed<E::Reward>>,
    stream_key: u64,
    seeds: Rng,
    primitive_limit: Option<NonZeroUsize>,
    elapsed: usize,
}

impl<E: Env, C> OptionEnv<E, C> {
    /// The current observation with only the underlying environment's actions. Use it to sample a primitive fallback without inferring the menu boundary from option IDs. Returns `None` before reset or when another reset is required. A rejected action leaves the observation available for retry.
    #[must_use]
    pub fn primitive_observation(&self) -> Option<&E::Observation> {
        self.current.as_ref()
    }

    /// Actual elapsed steps and raw reward of the last successful call. Cleared at reset and on error.
    pub fn last(&self) -> Option<&Info<E::Reward>> {
        self.last.as_ref().map(|last| &last.info)
    }

    /// Truncate an episode after this many primitive transitions, including steps inside options. The final step keeps its bootstrap and menu. Set before reset or choose a limit beyond the current [`Self::elapsed`].
    #[must_use]
    pub fn with_primitive_limit(mut self, limit: NonZeroUsize) -> Self {
        self.primitive_limit = Some(limit);
        self
    }

    /// Primitive steps completed since the last reset. Every successful inner step counts, even if a later controller call or validation fails. A dynamics error counts as a submitted request in [`crate::rl::options::Work`] only.
    ///
    /// One step here means one call to the wrapped environment. When it repeats actions, set a physical time limit below the repetition.
    pub fn elapsed(&self) -> usize {
        self.elapsed
    }
}

impl<S: Clone, A: Clone + Eq, E, C> OptionEnv<E, C>
where
    E: Env<Observation = Discrete<S, A>, Action = A>,
    C: Controller<S, A>,
{
    // Keep the original for the next call. Size the policy's copy for the complete menu before cloning the primitives.
    fn present(&mut self, raw: Discrete<S, A>) -> Result<Discrete<S, A>, super::Invalid> {
        let offered = self.options.offers(&raw, &mut self.offers);
        let mut actions = Vec::with_capacity(raw.actions.len() + offered.len());
        actions.extend_from_slice(&raw.actions);
        let menu = append_options(Discrete::new(raw.state.clone(), actions), offered)?;
        self.current = Some(raw);
        Ok(menu)
    }
}

impl<
    S: Clone,
    A: Eq + Clone,
    E: Env<Observation = Discrete<S, A>, Action = A, Reward: Utility>,
    C: Controller<S, A>,
> Env for OptionEnv<E, C>
{
    type Observation = Discrete<S, A>;
    type Action = A;
    type Reward = E::Reward;
    type Error = Error<E::Error, C::Error>;

    fn step_reward_sum(&self) -> Option<Continuation<E::Reward>> {
        self.last.map(|last| Continuation {
            high: last.info.reward_sum,
            low: last.correction,
        })
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error> {
        self.current = None;
        self.last = None;
        self.elapsed = 0;
        // Use all four reset words. Distinct streams can share their next draw, and the inner reset may consume any number of draws.
        let episode = rng
            .state()
            .into_iter()
            .fold(self.stream_key, |key, word| mix64(key.wrapping_add(word)));
        let observation = self.inner.reset(rng).map_err(Error::Dynamics)?;
        let menu = self.present(observation).map_err(Error::Menu)?;
        self.seeds = Rng::new(episode);
        Ok(menu)
    }

    fn step(&mut self, action: &A, rng: &mut Rng) -> Result<Row<S, A, E::Reward>, Self::Error> {
        self.last = None;
        let current = self.current.as_ref().ok_or(Error::NeedsReset)?;
        let remaining = self
            .primitive_limit
            .map(|n| {
                NonZeroUsize::new(n.get().saturating_sub(self.elapsed)).ok_or(Error::NeedsReset)
            })
            .transpose()?;
        let primitive = self.options.admit(0, current, action, &mut self.offers)?;
        let mut input = Input::new(
            self.current.take().ok_or(Error::NeedsReset)?,
            action.clone(),
            self.seeds.next_u64(),
        );
        input.remaining = remaining;
        let lane = Lane::new(input, &self.options, primitive);
        let lane = self.options.execute(lane, |_, a| {
            let row = self.inner.step(a, rng).map_err(Error::Dynamics)?;
            self.elapsed = self.elapsed.saturating_add(1);
            let score = row.score(&self.inner);
            Ok((row, score))
        })?;
        let (Outcome { mut next, info }, score) = lane.finish(0)?;
        match next.end {
            End::Terminated => next.observation.actions.clear(),
            End::Truncated => {
                let ids = self.options.offers(&next.observation, &mut self.offers);
                next.observation = append_options(next.observation, ids).map_err(Error::Menu)?;
            }
            End::Continuing => {
                next.observation = self.present(next.observation).map_err(Error::Menu)?;
            }
        }
        self.last = Some(Completed {
            info,
            correction: score.low,
        });
        Ok(next)
    }
}
