//! Online models start each call from new observations. Keep RNG commits,
//! off-policy queries, and utility coordinates identical across backends.

use super::*;

/// Arithmetic for visits and backups in an online tree. Network inputs,
/// model parameters and transition calculations keep their own precision.
/// The resulting search columns are widened to `f64`. Both `f32` modes
/// reject predictions that overflow and any positive normalized prior
/// that rounds to zero, including predictions on the last search step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TreePrecision {
    /// Double-precision tree, the default.
    #[default]
    F64,
    /// Single-precision tree.
    F32,
    /// Single-precision tree with a residual per deterministic edge.
    /// See [`crate::F32Table::with_compensated_backups`].
    F32Compensated,
}

// One dispatch per batch. The caller owns the model session and can lend
// non-Clone handles to either search, without storing a boxed policy.
pub(super) trait Prepared<E, T> {
    fn topology(&self) -> &dyn Topology;
    fn outcomes(&mut self, roots: &[Root], config: Config) -> Result<Vec<Outcome>, E>;
    fn forest(&mut self, roots: &[Root], config: Config) -> Result<T, E>;
}

pub(super) trait Live<S> {
    type Error: From<Error>;
    type Utility: Utility;
    type Retained;

    fn with_batch<T>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        run: impl FnOnce(&mut dyn Prepared<Self::Error, Self::Retained>) -> Result<T, Self::Error>,
    ) -> Result<T, Self::Error>;

    fn options(&self) -> Decisions;

    fn evaluate<'a>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        streams: impl Iterator<Item = &'a Rng>,
    ) -> Result<PolicyBatch<Outcome>, Self::Error> {
        if observations.is_empty() {
            return Ok(Vec::new().into());
        }
        let options = self.options();
        self.with_batch(observations, |batch| {
            let roots = options.live_roots(batch.topology(), observations, streams)?;
            let out = batch.outcomes(&roots, options.config)?;
            Ok(options.label(batch.topology(), &roots, out)?)
        })
    }

    fn retain<'a>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        streams: impl Iterator<Item = &'a Rng>,
        read: Option<&mut tree::Read>,
    ) -> Result<Self::Retained, Self::Error> {
        let options = self.options();
        self.with_batch(observations, |batch| {
            let table = batch.topology();
            let roots = options.live_roots(table, observations, streams)?;
            if let Some(read) = read {
                read.capture(table, &roots)?;
            }
            batch.forest(&roots, options.config)
        })
    }

    fn choose_one(
        &mut self,
        obs: &Discrete<S, usize>,
        rng: &mut Rng,
    ) -> Result<(Choice, arbolearn::root::PolicyCost), Self::Error> {
        let options = self.options();
        options
            .target
            .check_for::<Self::Utility>()
            .map_err(|_| Error::Config)?;
        let results = self.evaluate(&[obs], std::iter::once(&*rng))?;
        options
            .choose(results, std::iter::once(rng))?
            .into_rows()
            .next()
            .ok_or_else(|| Error::Dimensions.into())
    }

    fn choose_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, usize>>],
    ) -> Result<PolicyBatch<Choice>, Self::Error> {
        let options = self.options();
        options
            .target
            .check_for::<Self::Utility>()
            .map_err(|_| Error::Config)?;
        let (observations, streams): (Vec<_>, Vec<_>) =
            inputs.iter_mut().map(|input| input.parts()).unzip();
        let results = self.evaluate(&observations, streams.iter().map(|r| &**r))?;
        Ok(options.choose(results, streams.into_iter())?)
    }

    fn read_actions(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
    ) -> Result<PolicyBatch<ActionEstimate<Self::Utility>>, Self::Error> {
        let options = self.options();
        options
            .target
            .check_for::<Self::Utility>()
            .map_err(|_| Error::Config)?;
        let mut observations = Vec::with_capacity(queries.len());
        let mut streams = Vec::with_capacity(queries.len());
        for (row, query) in queries.iter().enumerate() {
            Decisions::check_query(row, query)?;
            observations.push(query.observation);
            streams.push(Rng::new(query.seed));
        }
        let outcomes = self.evaluate(&observations, streams.iter())?;
        Ok(options.estimates(queries, outcomes, crate::results::coordinates)?)
    }
}
