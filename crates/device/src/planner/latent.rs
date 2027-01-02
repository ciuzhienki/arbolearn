//! A live policy for the hidden states of a single-agent recurrent network.

use super::*;
use crate::nn::LatentNetwork;
use arbolearn::rl::latent::State;
use arbolearn::rl::planning::{SearchLane, TreePlanner, TreeSearch};
use arbolearn::search::TreeProgram;
use std::num::NonZeroUsize;
use tree::{Build, Row, Trees};

type Encoded<U> = Discrete<State<U>, usize>;

enum Network<'a, U> {
    Cpu(&'a LatentNetwork<U>, NonZeroUsize),
    #[cfg(feature = "cuda")]
    Cuda(&'a crate::cuda::CudaLatentNetwork<U>),
}

/// Plan directly on the latest [`State`] returned by
/// [`arbolearn::rl::latent::Weights::environment`]. Every call builds fresh roots.
/// The network stays packed between decisions. Like [`Planner`], this policy
/// retains the [`Outcome`] for supervision and supports trajectory reanalysis.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, latent::{Shape, Weights}};
/// use arbolearn::rng::Rng;
/// use arbolearn_device::{Config, nn::LatentNetwork};
///
/// let shape = Shape::new(2, 8, 3)?;
/// let weights = Weights::new(shape, vec![0.; shape.parameters()])?;
/// let network = LatentNetwork::new(&weights, 0.99)?;
/// let mut policy = network.planner(Config { budget: 8, ..Config::default() });
/// let first = weights.encode(&[1., 0.], None)?;
/// let mut rng = Rng::new(3);
/// let obs = Discrete::new(first, [0, 2]);
/// let choice = policy.act(&obs, &mut rng)?;
/// assert_eq!(choice.info.visits[1], 0);
/// let next = weights.encode(&[0., 1.], Some((&obs.state, choice.action, 1.)))?;
/// let forced = policy.act(&Discrete::new(next, [1]), &mut rng)?;
/// assert_eq!(forced.action, 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct LatentPlanner<'a, U = f64> {
    network: Network<'a, U>,
    precision: TreePrecision,
    pub config: Config,
    pub play: Play,
    pub target: Target,
}

impl<U: Utility> LatentNetwork<U> {
    /// Plan from newly encoded observations with one CPU worker.
    pub fn planner(&self, config: Config) -> LatentPlanner<'_, U> {
        self.planner_parallel(config, NonZeroUsize::MIN)
    }

    /// Distribute independent trees across up to `workers` CPU threads.
    pub fn planner_parallel(&self, config: Config, workers: NonZeroUsize) -> LatentPlanner<'_, U> {
        LatentPlanner::new(Network::Cpu(self, workers), config)
    }
}

#[cfg(feature = "cuda")]
impl<U: Utility> crate::cuda::CudaLatentNetwork<U> {
    /// Plan from new observations without uploading the parameters again.
    pub fn planner(&self, config: Config) -> LatentPlanner<'_, U> {
        LatentPlanner::new(Network::Cuda(self), config)
    }
}

impl<'a, U: Utility> LatentPlanner<'a, U> {
    fn new(network: Network<'a, U>, config: Config) -> Self {
        Self {
            network,
            precision: TreePrecision::default(),
            config,
            play: Play::Recommended,
            target: Target::Improved,
        }
    }

    /// Select visit and backup precision, keeping the encoder and
    /// simulated dynamics unchanged.
    #[must_use]
    pub fn with_precision(mut self, precision: TreePrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Relabel the visited slots as in [`Planner::with_rule`].
    #[must_use]
    pub fn with_rule(self, rule: impl Into<arbolearn::root::BranchRule>) -> Self {
        self.with_target(rule.into().into())
    }

    #[must_use]
    pub fn with_target(mut self, target: Target) -> Self {
        self.target = target;
        self
    }

    /// Apply a separate critic to the original encoded observation.
    #[must_use]
    pub fn with_critic<C>(self, critic: C) -> PolicyWithCritic<Self, C> {
        PolicyWithCritic::new(self, critic)
    }
}

impl<U: Utility> LatentPlanner<'_, U> {
    /// Revalue visited states after each search. Collection and replay
    /// share the same root rule and keep the original network resident.
    #[must_use]
    pub fn with_tree_policy<R: Copy + TreeProgram>(self, policy: R) -> TreePlanner<Self, R> {
        TreePlanner {
            inner: self,
            policy,
        }
    }
}

impl<U: Utility> Build<State<U>> for LatentPlanner<'_, U> {
    type Failure = Error;

    fn tree_options(&self) -> Decisions {
        self.options()
    }

    fn trees<'a>(
        &mut self,
        observations: &[&Encoded<U>],
        streams: impl Iterator<Item = &'a Rng>,
        read: &mut tree::Read,
    ) -> Result<Trees, Error> {
        self.retain(observations, streams, Some(read))
    }
}

impl<U: Utility, R: Copy + TreeProgram> TreeSearch<Encoded<U>, R> for LatentPlanner<'_, U> {
    type Action = usize;
    type Utility = U;
    type Error = Error;

    fn play(&self) -> Play {
        self.play
    }

    fn incomplete_tree_batch() -> Error {
        Error::Dimensions
    }

    fn search_trees(
        &mut self,
        lanes: &mut [SearchLane<'_, Encoded<U>>],
        policy: R,
    ) -> Result<Vec<Row<U>>, Error> {
        self.search_tree_costs(lanes, policy)
            .map(PolicyBatch::into_estimates)
    }

    fn search_tree_costs(
        &mut self,
        lanes: &mut [SearchLane<'_, Encoded<U>>],
        policy: R,
    ) -> Result<PolicyBatch<Row<U>>, Error> {
        self.collect_trees(lanes, policy)
    }

    fn estimate_trees(
        &mut self,
        queries: &[ActionQuery<'_, Encoded<U>, usize>],
        policy: R,
    ) -> Result<Vec<ActionEstimate<U>>, Error> {
        self.query_trees(queries, policy)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    fn estimate_tree_costs(
        &mut self,
        queries: &[ActionQuery<'_, Encoded<U>, usize>],
        policy: R,
    ) -> Result<arbolearn::rl::PolicyBatch<ActionEstimate<U>>, Error> {
        self.query_trees(queries, policy)
    }
}

impl<F: crate::recurrent::Engine> Prepared<Error, Trees>
    for (Recurrent<crate::nn::Latent, F>, NonZeroUsize)
{
    fn topology(&self) -> &dyn Topology {
        &self.0.table
    }

    fn outcomes(&mut self, roots: &[Root], config: Config) -> Result<Vec<Outcome>, Error> {
        self.0.search_parallel(roots, config, self.1.get())
    }

    fn forest(&mut self, roots: &[Root], config: Config) -> Result<Trees, Error> {
        let workers = self.1.get();
        Ok(Trees::Host(
            self.0.search_forest(roots, config, workers)?,
            workers,
        ))
    }
}

#[cfg(feature = "cuda")]
impl<F> Prepared<Error, Trees> for crate::cuda::CudaModel<'_, crate::nn::Latent, F>
where
    F: Precision + cubecl::prelude::Float + cubecl::prelude::CubeElement,
{
    fn topology(&self) -> &dyn Topology {
        self.root_table()
    }

    fn outcomes(&mut self, roots: &[Root], config: Config) -> Result<Vec<Outcome>, Error> {
        self.search(roots, config)
    }

    fn forest(&mut self, roots: &[Root], config: Config) -> Result<Trees, Error> {
        Ok(Trees::Cuda(Box::new(self.search_forest(roots, config)?)))
    }
}

impl<U: Utility> Live<State<U>> for LatentPlanner<'_, U> {
    type Error = Error;
    type Utility = U;

    fn options(&self) -> Decisions {
        Decisions {
            config: self.config,
            play: self.play,
            target: self.target,
        }
    }

    type Retained = Trees;

    fn with_batch<T>(
        &mut self,
        observations: &[&Encoded<U>],
        run: impl FnOnce(&mut dyn Prepared<Error, Trees>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let rows = observations.iter().copied();
        let precision = self.precision;
        match self.network {
            Network::Cpu(network, workers) => {
                if precision == TreePrecision::F64 {
                    return run(&mut (network.prepare(rows)?, workers));
                }
                let mut batch = network.prepare_f32(rows)?;
                if precision == TreePrecision::F32Compensated {
                    batch = batch.with_compensated_backups();
                }
                run(&mut (batch, workers))
            }
            #[cfg(feature = "cuda")]
            Network::Cuda(network) => {
                if precision == TreePrecision::F64 {
                    return run(&mut network.prepare(rows)?);
                }
                let mut batch = network.prepare_f32(rows)?;
                if precision == TreePrecision::F32Compensated {
                    batch = batch.with_compensated_backups();
                }
                run(&mut batch)
            }
        }
    }
}

impl<U: Utility> Policy<Encoded<U>> for LatentPlanner<'_, U> {
    type Action = usize;
    type Info = Outcome;
    type Error = Error;

    fn act(&mut self, obs: &Encoded<U>, rng: &mut Rng) -> Result<Choice, Error> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &Encoded<U>,
        rng: &mut Rng,
    ) -> Result<arbolearn::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        self.choose_one(obs, rng)
    }
}

impl<U: Utility> BatchPolicy<Encoded<U>> for LatentPlanner<'_, U> {
    type Action = usize;
    type Info = Outcome;
    type Error = Error;

    fn act_batch(&mut self, inputs: &mut [BatchInput<Encoded<U>>]) -> Result<Vec<Choice>, Error> {
        self.act_batch_with_costs(inputs)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Encoded<U>>],
    ) -> Result<arbolearn::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        self.choose_batch(inputs)
    }
}

impl<U: Utility> ActionEvaluator<Encoded<U>, usize, U> for LatentPlanner<'_, U> {
    type Error = Error;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Encoded<U>, usize>],
    ) -> Result<Vec<ActionEstimate<U>>, Error> {
        self.read_actions(queries).map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Encoded<U>, usize>],
    ) -> Result<PolicyBatch<ActionEstimate<U>>, Error> {
        self.read_actions(queries)
    }
}

impl<U: Utility> ActionProbability<Encoded<U>, usize, Outcome> for LatentPlanner<'_, U> {
    fn action_probability(&self, _: &Encoded<U>, choice: &Choice, action: &usize) -> Option<f64> {
        self.play
            .slot_probability(choice.action, &choice.info.improved, *action)
    }
}

impl<U: Utility, V> ActionProbability<Encoded<U>, usize, TrainingTargets<usize, V>>
    for LatentPlanner<'_, U>
{
    fn action_probability(
        &self,
        _: &Encoded<U>,
        choice: &Decision<usize, TrainingTargets<usize, V>>,
        action: &usize,
    ) -> Option<f64> {
        self.play.probability(choice, action, |a| *a)
    }
}
