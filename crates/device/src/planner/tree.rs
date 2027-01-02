//! Share the same tree-policy contract across the host and CUDA drivers.

use super::*;
use crate::{
    Forest,
    forest::ranked::{self, Ranked},
    targets::row_error,
};
use arbolearn::search::TreeProgram;
mod project;
mod stored;
use arbolearn::{
    rl::planning::SearchLane,
    root::{BranchRule, TreeReadout, read_payoff},
};

pub(super) type Row<U> = Decision<usize, TrainingTargets<usize, U>>;

// The private collection format marks unvisited slots with -1. This
// distinguishes them from visited actions whose target probability is zero.
// A CUDA read can then omit both visit counts and the original Q planes.
pub(crate) struct PlayRows<C> {
    pub actions: usize,
    pub players: usize,
    pub recommendations: Vec<i64>,
    pub weights: C,
    // A priced CUDA transfer can retain the four-word trailer after
    // the V matrix. Read only the matrix when building decisions.
    pub payoffs: C,
    pub costs: Vec<arbolearn::root::PolicyCost>,
}

pub(super) enum Trees {
    Host(Forest, usize),
    #[cfg(feature = "cuda")]
    Cuda(Box<crate::cuda::CudaForest>),
}

// Capture the initial policy before releasing the model. Ordinary
// reads without priors skip both the allocation and the copy.
#[derive(Default)]
pub(super) struct Read {
    priors: Option<Vec<f64>>,
    actors: Option<Vec<usize>>,
    single: bool,
}

impl Read {
    pub(super) fn capture(&mut self, table: &dyn Topology, roots: &[Root]) -> Result<(), Error> {
        self.single = table.single_precision();
        if let Some(actors) = &mut self.actors {
            actors.reserve(roots.len());
            for (row, root) in roots.iter().enumerate() {
                actors.push(table.actor(root.state).ok_or(Error::Root { row })?);
            }
        }
        if let Some(priors) = &mut self.priors {
            priors.reserve(crate::table::size(roots.len(), table.actions())?);
            for root in roots {
                table.append_prior(root, priors);
            }
        }
        Ok(())
    }
}

impl Trees {
    fn collect<U: Utility>(
        self,
        rules: TreeReadout,
        priors: &[f64],
        options: Decisions,
        streams: Vec<&mut Rng>,
    ) -> Result<PolicyBatch<Row<U>>, Error> {
        match self {
            Self::Host(mut forest, workers) => {
                let (mut labels, costs) = match rules.root() {
                    BranchRule::Prior(update) if update.charges() => forest
                        .prior_decisions(rules.interior(), priors, update, workers)?
                        .into_priced_labels(),
                    _ => (forest.read_labels(rules, priors, workers)?, Vec::new()),
                };
                let report = forest.into_columns();
                if report.visits.len() != labels.policy.len() {
                    return Err(Error::Dimensions);
                }
                for (&count, p) in report.visits.iter().zip(&mut labels.policy) {
                    if count == 0 {
                        *p = -1.;
                    }
                }
                PlayRows {
                    actions: labels.actions,
                    players: labels.players,
                    recommendations: report.action,
                    weights: labels.policy,
                    payoffs: labels.value,
                    costs,
                }
                .choose(options, streams)
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(forest) => forest.read_play(rules, priors)?.choose(options, streams),
        }
    }

    fn estimates<U: Utility>(
        mut self,
        rules: TreeReadout,
        priors: &[f64],
        slots: &[Option<usize>],
    ) -> Result<arbolearn::rl::PolicyBatch<ActionEstimate<U>>, Error> {
        match &mut self {
            Self::Host(forest, workers) => forest.read_estimates(rules, priors, slots, *workers),
            #[cfg(feature = "cuda")]
            Self::Cuda(forest) => forest.read_estimates(rules, priors, slots),
        }
    }
}

pub(super) trait Build<S> {
    type Failure: From<Error>;

    fn tree_options(&self) -> Decisions;
    fn trees<'a>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        streams: impl Iterator<Item = &'a Rng>,
        read: &mut Read,
    ) -> Result<Trees, Self::Failure>;

    fn collect_trees<U: Utility>(
        &mut self,
        lanes: &mut [SearchLane<'_, Discrete<S, usize>>],
        rules: impl TreeProgram + Copy,
    ) -> Result<PolicyBatch<Row<U>>, Self::Failure> {
        if lanes.is_empty() {
            return Ok(Vec::new().into());
        }
        rules.check_utility::<U>().map_err(|_| Error::Config)?;
        let mut options = self.tree_options();
        if options.play == Play::Improved {
            // A tree reader replaces the inner planner's teaching rule.
            options.target = rules.root_rule().map(Target::from).unwrap_or_default();
        }
        let (obs, streams): (Vec<_>, Vec<_>) = lanes.iter_mut().map(SearchLane::parts).unzip();
        let prepared = project::run(rules, |read| {
            self.trees(&obs, streams.iter().map(|rng| &**rng), read)
        })?;
        Ok(prepared.collect(options, streams)?)
    }

    fn query_trees<U: Utility>(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
        rules: impl TreeProgram + Copy,
    ) -> Result<arbolearn::rl::PolicyBatch<ActionEstimate<U>>, Self::Failure> {
        if queries.is_empty() {
            return Ok(arbolearn::rl::PolicyBatch::from(Vec::new()));
        }
        rules.check_utility::<U>().map_err(|_| Error::Config)?;
        let mut observations = Vec::with_capacity(queries.len());
        let mut streams = Vec::with_capacity(queries.len());
        let mut slots = Vec::with_capacity(queries.len());
        for (row, query) in queries.iter().enumerate() {
            Decisions::check_query(row, query)?;
            observations.push(query.observation);
            streams.push(Rng::new(query.seed));
            slots.push(query.action.copied());
        }
        let prepared = project::run(rules, |read| {
            self.trees(&observations, streams.iter(), read)
        })?;
        Ok(prepared.estimates(&slots)?)
    }
}

impl<C: AsRef<[f64]>> PlayRows<C> {
    fn choose<U: Utility>(
        self,
        options: Decisions,
        streams: Vec<&mut Rng>,
    ) -> Result<PolicyBatch<Row<U>>, Error> {
        let rows = streams.len();
        let width = self.actions;
        let players = self.players;
        if players != usize::from(U::PLAYERS)
            || players == 0
            || width == 0
            || self.recommendations.len() != rows
            || self.weights.as_ref().len() != rows * width
            || (!self.costs.is_empty() && self.costs.len() != rows)
        {
            return Err(Error::Dimensions);
        }

        let (payoffs, trailer) = self
            .payoffs
            .as_ref()
            .split_at_checked(rows * players)
            .ok_or(Error::Dimensions)?;
        if !trailer.is_empty() && trailer.len() != 4 * self.costs.len() {
            return Err(Error::Dimensions);
        }
        options.validate_sampling(
            self.weights
                .as_ref()
                .chunks_exact(width)
                .map(|row| row.iter().filter(|&&p| p != -1.).count()),
        )?;
        streams
            .into_iter()
            .zip(self.recommendations)
            .zip(self.weights.as_ref().chunks_exact(width))
            .zip(payoffs.chunks_exact(players))
            .enumerate()
            .map(|(row, (((rng, a), weights), values))| {
                let invalid = || Error::Root { row };
                let recommended = usize::try_from(a)
                    .ok()
                    .filter(|&a| a < width)
                    .ok_or_else(invalid)?;
                let info = TrainingTargets {
                    value: Some(read_payoff(values).map_err(|_| invalid())?),
                    policy: weights
                        .iter()
                        .enumerate()
                        .filter_map(|(a, &p)| (p != -1.).then_some((a, p)))
                        .collect(),
                };
                let decision = choose(options, row, recommended, info, rng)?;
                let cost = self.costs.get(row).copied().unwrap_or_default();
                Ok((decision, cost))
            })
            .collect()
    }
}

fn choose<U: Utility>(
    options: Decisions,
    row: usize,
    recommended: usize,
    info: TrainingTargets<usize, U>,
    rng: &mut Rng,
) -> Result<Row<U>, Error> {
    // The original stream was only peeked at when constructing the root.
    if options.config.gumbel_scale > 0. {
        rng.next_u64();
    }
    let action = options
        .play
        .choose(Some(recommended), &info, rng)
        .ok_or(Error::Root { row })?;
    Ok(Decision { action, info })
}

#[cfg(test)]
#[test]
fn a_late_underflow_precedes_even_the_first_tree_draw() {
    let options = Decisions {
        config: Config {
            gumbel_scale: 0.3,
            ..Config::default()
        },
        target: arbolearn::root::Rule::EpsilonGreedy(f64::from_bits(1)).into(),
        play: Play::Improved,
    };
    let rows = PlayRows {
        actions: 2,
        players: 1,
        recommendations: vec![0, 0],
        weights: vec![1., -1., 1., 0.],
        payoffs: vec![1., 1.],
        costs: Vec::new(),
    };
    let mut streams = [Rng::new(1), Rng::new(2)];
    let original = streams.clone();
    assert_eq!(
        rows.choose::<f64>(options, streams.iter_mut().collect()),
        Err(Error::Config)
    );
    assert_eq!(streams, original);
}
