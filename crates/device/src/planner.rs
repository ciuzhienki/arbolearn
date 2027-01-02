//! Use fixed-width search from scalar runners, batched evaluators, and runner pools.
use crate::{
    BatchedModel, CallbackError, Config, Error, Expansion, Outcome, PackedTable, Recurrent, Root,
    StateScalar, Table, TransitionBatch, TypedDynamics, plan::Precision,
};
use arbolearn::rl::PolicyBatch;
use arbolearn::rl::control::{ActionProbability, PolicyWithCritic};
use arbolearn::rl::planning::{Play, Target};
use arbolearn::rl::{
    ActionEstimate, ActionEvaluator, ActionQuery, BatchInput, BatchPolicy, Decision, Discrete,
    Policy,
};
use arbolearn::rng::Rng;
use arbolearn::root::TrainingTargets;
use arbolearn::utility::Utility;

mod decisions;
use decisions::{Decisions, Topology};
mod latent;
pub use latent::LatentPlanner;
mod live;
pub use live::TreePrecision;
use live::{Live, Prepared};
mod model;
mod prepared;
mod tree;
pub use model::{ModelError, ModelPlanner};
pub use prepared::ForestPlanner;
#[cfg(feature = "cuda")]
pub(crate) use tree::PlayRows;

type Observation = Discrete<usize, usize>;
type Choice = Decision<usize, Outcome>;
type Run<'a, E> = dyn Fn(&[Root]) -> Result<Vec<Outcome>, E> + Send + Sync + 'a;

/// A policy for discrete state and action IDs. Each recorded decision carries the entire [`Outcome`] for supervision. A live observation may mask model actions.
/// Use it directly as an [`ActionEvaluator`] for scalar or vector rewards. The requested utility must represent all model coordinates. Use [`Self::for_player`] for a scalar projection of a multi-player table.
/// Noisy halving consumes one random word per successful call from each lane.
/// Sampling the improved policy usually consumes one more word. Resolving a probability boundary can consume more. Deterministic recommendations leave the lane streams alone.
pub struct Planner<'a, E = Error> {
    table: &'a dyn Topology,
    config: Config,
    run: Box<Run<'a, E>>,
    /// Play the original recommendation, sample the target, or execute its first mode.
    pub play: Play,
    /// Override only the training distribution and expected values. See [`Self::with_rule`].
    pub target: Target,
}

impl<'a, E: From<Error>> Planner<'a, E> {
    pub(crate) fn new(
        table: &'a PackedTable<impl Precision>,
        config: Config,
        run: impl Fn(&[Root]) -> Result<Vec<Outcome>, E> + Send + Sync + 'a,
    ) -> Self {
        Self {
            table,
            config,
            run: Box::new(run),
            play: Play::Recommended,
            target: Target::Improved,
        }
    }

    /// Evaluate a common target rule on the visited slots, using the acting player's scores. Every player's value is evaluated under that same distribution. Allocation, the original `Outcome::action`, and [`Play::Recommended`] are unchanged.
    ///
    /// An explicit rule requires a visited action at every decision. Enable [`Config::search_single_action`] if there can be just one legal action. The default uses the engine's own completed policy.
    #[must_use]
    pub fn with_rule(self, rule: impl Into<arbolearn::root::BranchRule>) -> Self {
        self.with_target(rule.into().into())
    }

    /// Label the engine's improved policy, the action it recommends, or an explicit weighting of visited scores. Recommendations use completed Q values.
    #[must_use]
    pub fn with_target(mut self, target: Target) -> Self {
        self.target = target;
        self
    }

    /// Keep the action and training distribution. Value the latter with a separate [`arbolearn::rl::control::Scorer`] in the original player coordinates. The returned policy converts [`Outcome`] to [`TrainingTargets`] and drops the search statistics. Reanalysis can then read the critic for a legal move even when search did not visit it.
    #[must_use]
    pub fn with_critic<C>(self, critic: C) -> PolicyWithCritic<Self, C> {
        PolicyWithCritic::new(self, critic)
    }

    fn evaluate(&self, roots: &[Root]) -> Result<PolicyBatch<Outcome>, E> {
        self.target.check_parameters().map_err(|_| Error::Config)?;
        self.decisions()
            .label(self.table, roots, (self.run)(roots)?)
            .map_err(E::from)
    }

    fn decisions(&self) -> Decisions {
        Decisions {
            config: self.config,
            target: self.target,
            play: self.play,
        }
    }

    fn root(&self, row: usize, observation: &Observation, rng: &Rng) -> Result<Root, Error> {
        self.decisions()
            .root(self.table, row, observation.state, observation, rng)
    }

    /// Re-evaluate recorded actions under the improved policy in one fixed player coordinate. Use this with [`arbolearn::rl::returns::reanalyze_returns`] for scalar rewards. Each query supplies a seed, including when the original policy sampled a different action.
    pub fn for_player(
        &self,
        player: usize,
    ) -> impl ActionEvaluator<Observation, usize, Error = E> + '_ {
        PlayerReader {
            planner: self,
            player,
        }
    }

    fn estimates<U: Utility>(
        &self,
        queries: &[ActionQuery<'_, Observation, usize>],
        read: impl Fn(&[f64]) -> Option<U>,
    ) -> Result<PolicyBatch<ActionEstimate<U>>, E> {
        if queries.is_empty() {
            return Ok(Vec::new().into());
        }
        let roots = queries
            .iter()
            .enumerate()
            .map(|(row, q)| {
                Decisions::check_query(row, q)?;
                self.root(row, q.observation, &Rng::new(q.seed))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.decisions()
            .estimates(queries, self.evaluate(&roots)?, read)
            .map_err(E::from)
    }
}

struct PlayerReader<'p, 'a, E> {
    planner: &'p Planner<'a, E>,
    player: usize,
}

impl<E: From<Error>> ActionEvaluator<Observation, usize> for PlayerReader<'_, '_, E> {
    type Error = E;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<Vec<ActionEstimate>, E> {
        self.evaluate_action_costs(queries)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<PolicyBatch<ActionEstimate>, E> {
        let players = self.planner.table.players();
        if self.player >= players {
            return Err(E::from(Error::Config));
        }
        let batch = self
            .planner
            .estimates(queries, |v| v.get(self.player).copied())?;
        if !matches!(self.planner.target, Target::Prior(_)) {
            return Ok(batch);
        }
        batch
            .into_rows()
            .map(|(v, cost)| {
                let price = cost
                    .for_player(players, self.player)
                    .map_err(|_| E::from(Error::Config))?;
                Ok((v, price))
            })
            .collect()
    }
}

impl<E: From<Error>, U: Utility> ActionEvaluator<Observation, usize, U> for Planner<'_, E> {
    type Error = E;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<Vec<ActionEstimate<U>>, E> {
        self.evaluate_action_costs(queries)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<PolicyBatch<ActionEstimate<U>>, E> {
        if usize::from(U::PLAYERS) != self.table.players() {
            return Err(Error::Dimensions.into());
        }
        if !queries.is_empty() {
            self.target.check_for::<U>().map_err(|_| Error::Config)?;
        }
        self.estimates(queries, |v| arbolearn::root::read_payoff(v).ok())
    }
}

impl<E: From<Error>> Policy<Observation> for Planner<'_, E> {
    type Action = usize;
    type Info = Outcome;
    type Error = E;
    fn act(&mut self, observation: &Observation, rng: &mut Rng) -> Result<Choice, E> {
        self.act_with_cost(observation, rng)
            .map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        observation: &Observation,
        rng: &mut Rng,
    ) -> Result<arbolearn::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        let root = self.root(0, observation, rng)?;
        let decision = self
            .decisions()
            .choose(self.evaluate(&[root])?, std::iter::once(rng))?
            .into_rows()
            .next()
            .ok_or(Error::Dimensions)?;
        Ok(decision)
    }
}

impl<E: From<Error>> BatchPolicy<Observation> for Planner<'_, E> {
    type Action = usize;
    type Info = Outcome;
    type Error = E;
    fn act_batch(&mut self, inputs: &mut [BatchInput<Observation>]) -> Result<Vec<Choice>, E> {
        self.act_batch_with_costs(inputs)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Observation>],
    ) -> Result<arbolearn::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        if inputs.is_empty() {
            return Ok(Vec::new().into());
        }
        let roots = inputs
            .iter_mut()
            .enumerate()
            .map(|(i, input)| {
                let (obs, rng) = input.parts();
                self.root(i, obs, rng)
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.decisions()
            .choose(
                self.evaluate(&roots)?,
                inputs.iter_mut().map(|input| input.parts().1),
            )
            .map_err(E::from)
    }
}

impl<M: TypedDynamics<S>, S: StateScalar, F: crate::recurrent::Engine> Recurrent<M, F, S> {
    /// Use prediction indices as observations, with recurrent transitions below the roots.
    pub fn planner(&self, config: Config) -> Planner<'_> {
        self.planner_parallel(config, 1)
    }

    /// Plan independent rows with up to `workers` CPU threads. A zero limit fails on the first nonempty batch.
    pub fn planner_parallel(&self, config: Config, workers: usize) -> Planner<'_> {
        Planner::new(&self.table, config, move |roots| {
            self.search_parallel(roots, config, workers)
        })
    }
}

impl<S: Sync, F: crate::recurrent::Engine> BatchedModel<S, F> {
    /// Use a fallible batch predictor for collection, evaluation, and trajectory reanalysis. As in [`Table::planner`], observations index the initial predictions. The callback may use arbitrary state below the root. Model errors remain available as [`CallbackError::Model`].
    pub fn planner<'a, E>(
        &'a self,
        config: Config,
        predict: impl Fn(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>
        + Send
        + Sync
        + 'a,
    ) -> Planner<'a, CallbackError<E>> {
        Planner::new(&self.table, config, move |roots| {
            self.search(roots, config, &predict)
        })
    }

    /// As [`Self::planner`] with a fresh deterministic prediction cache for each search batch. See [`Self::search_cached`] for the contract on equal keys.
    pub fn planner_cached<'a, K: Eq + std::hash::Hash, E>(
        &'a self,
        config: Config,
        key: impl Fn(&S) -> K + Send + Sync + 'a,
        predict: impl Fn(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>
        + Send
        + Sync
        + 'a,
    ) -> Planner<'a, CallbackError<E>> {
        Planner::new(&self.table, config, move |roots| {
            self.search_cached(roots, config, &key, &predict)
        })
    }
}

impl<E> ActionProbability<Observation, usize, Outcome> for Planner<'_, E> {
    fn action_probability(&self, _: &Observation, choice: &Choice, action: &usize) -> Option<f64> {
        self.play
            .slot_probability(choice.action, &choice.info.improved, *action)
    }
}

impl<S, M> ActionProbability<Discrete<S, usize>, usize, Outcome> for ModelPlanner<M> {
    fn action_probability(
        &self,
        _: &Discrete<S, usize>,
        choice: &Choice,
        action: &usize,
    ) -> Option<f64> {
        self.play
            .slot_probability(choice.action, &choice.info.improved, *action)
    }
}

impl<E, U> ActionProbability<Observation, usize, TrainingTargets<usize, U>> for Planner<'_, E> {
    fn action_probability(
        &self,
        _: &Observation,
        choice: &Decision<usize, TrainingTargets<usize, U>>,
        action: &usize,
    ) -> Option<f64> {
        self.play.probability(choice, action, |a| *a)
    }
}

impl<S, M, U> ActionProbability<Discrete<S, usize>, usize, TrainingTargets<usize, U>>
    for ModelPlanner<M>
{
    fn action_probability(
        &self,
        _: &Discrete<S, usize>,
        choice: &Decision<usize, TrainingTargets<usize, U>>,
        action: &usize,
    ) -> Option<f64> {
        self.play.probability(choice, action, |a| *a)
    }
}
