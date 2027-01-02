//! Dispatch once per forest. Standard policies keep their fused kernels.
//! A typed scorer sees visited root evidence and never calls the model.

use super::*;
use arbolearn::search::{TreeBackend, TreeEvidence, TreeSelector};
use std::marker::PhantomData;

pub(super) enum Prepared<U> {
    Standard(Trees, TreeReadout, Vec<f64>),
    Scored(Vec<Ranked<U>>),
    Stored(stored::Rows),
}

pub(super) fn run<U: Utility, E: From<Error>>(
    rules: impl TreeProgram,
    search: impl FnOnce(&mut Read) -> Result<Trees, E>,
) -> Result<Prepared<U>, E> {
    rules.apply_to(Batch(search, PhantomData))
}

struct Batch<S, U>(S, PhantomData<fn() -> U>);

impl<U: Utility, E: From<Error>, S: FnOnce(&mut Read) -> Result<Trees, E>> TreeBackend
    for Batch<S, U>
{
    type Output = Result<Prepared<U>, E>;

    fn target(self, target: Target) -> Self::Output {
        let mut read = Read {
            priors: (!matches!(target, Target::Weighted(_))).then(Vec::new),
            actors: Some(Vec::new()),
            ..Read::default()
        };
        let trees = (self.0)(&mut read)?;
        Ok(Prepared::Stored(stored::Rows::new::<U>(
            trees, read, target,
        )?))
    }

    fn read(self, rules: TreeReadout) -> Self::Output {
        let mut read = Read {
            priors: matches!(rules.root(), BranchRule::Prior(_)).then(Vec::new),
            ..Read::default()
        };
        let trees = (self.0)(&mut read)?;
        Ok(Prepared::Standard(
            trees,
            rules,
            read.priors.unwrap_or_default(),
        ))
    }

    fn select<F: Fn(TreeEvidence<N>) -> f64, const N: usize>(
        self,
        selector: TreeSelector<F, N>,
    ) -> Self::Output {
        let mut read = Read {
            priors: Some(Vec::new()),
            ..Read::default()
        };
        let trees = (self.0)(&mut read)?;
        let priors = read.priors.ok_or(Error::Dimensions)?;
        let rules = selector.profiles();
        let roots = match trees {
            Trees::Host(mut forest, workers) => forest.revalue_profiles(rules, &priors, workers)?,
            #[cfg(feature = "cuda")]
            Trees::Cuda(mut forest) => forest.revalue_profiles(rules, &priors)?,
        };
        Ok(Prepared::Scored(ranked::evaluate(roots, selector)?))
    }
}

impl<U: Utility> Prepared<U> {
    pub(super) fn collect(
        self,
        options: Decisions,
        streams: Vec<&mut Rng>,
    ) -> Result<PolicyBatch<Row<U>>, Error> {
        match self {
            Self::Stored(rows) => rows.collect(options, streams),
            Self::Standard(trees, rules, priors) => trees.collect(rules, &priors, options, streams),
            Self::Scored(rows) => {
                if streams.len() != rows.len() {
                    return Err(Error::Dimensions);
                }
                options.validate_sampling(rows.iter().map(|row| row.evaluation.slots().len()))?;
                rows.into_iter()
                    .zip(streams)
                    .enumerate()
                    .map(|(row, (result, rng))| {
                        let info = result.evaluation.targets();
                        let decision = choose(options, row, result.played, info, rng)?;
                        Ok((decision, result.evaluation.cost()))
                    })
                    .collect()
            }
        }
    }
    pub(super) fn estimates(
        self,
        slots: &[Option<usize>],
    ) -> Result<PolicyBatch<ActionEstimate<U>>, Error> {
        match self {
            Self::Stored(rows) => rows.estimates(slots),
            Self::Standard(trees, rules, priors) => trees.estimates(rules, &priors, slots),
            Self::Scored(rows) => {
                if slots.len() != rows.len() {
                    return Err(Error::Dimensions);
                }
                rows.into_iter()
                    .zip(slots)
                    .enumerate()
                    .map(|(row, (result, &slot))| {
                        let evaluation = result.evaluation;
                        let estimate = evaluation.estimate(slot).map_err(|e| row_error(row, e))?;
                        Ok((estimate, evaluation.cost()))
                    })
                    .collect()
            }
        }
    }
}
