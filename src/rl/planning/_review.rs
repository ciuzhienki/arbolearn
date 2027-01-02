//! Read a completed model tree while all the model handles are still live.

use super::{
    BatchInput, BatchPolicy, Discrete, Lane, Model, ModelPlanner, PlanError, Policy, Rng,
    TargetDecision, TrainingTargets, TreePlanner,
};
use crate::model::ModelSearch;
use crate::rl::{PricedDecision, PricedDecisions};
use crate::root::TreeReadout;
use crate::search::TreeReader;
use std::fmt::Debug;

/// A last check of an action before the real step. See
/// [`ModelPlanner::with_review`]. This is a policy for collection.
/// The targets describe the original planner. A reviewed action
/// can have zero probability under that teacher. Do not use its
/// target probability as the behavior probability of this policy.
pub struct Reviewed<'a, M, A, F, R = TreeReadout> {
    planner: ModelPlanner<'a, M, A>,
    reader: Option<R>,
    review: F,
}

impl<'a, M, A> ModelPlanner<'a, M, A> {
    /// Review the chosen action using the observation, the completed
    /// model tree and the original decision, for example with
    /// [`super::SurvivalGuard`]. The callback can keep the action or
    /// choose another allowed root action. It cannot change the tree,
    /// the training targets or the KL charge on the teacher's value.
    ///
    /// The usual inference limits, play rule and search seeds still
    /// apply. The callback runs in input order after the searches
    /// complete. An error, including a masked action, leaves all caller
    /// streams unchanged and retires the model handles. As with model
    /// inference, side effects of the callback itself are not undone.
    #[must_use]
    pub fn with_review<S, F>(self, review: F) -> Reviewed<'a, M, A, F>
    where
        M: Model<S, A>,
        A: Copy + Eq + Debug,
        F: FnMut(
            &Discrete<S, A>,
            &ModelSearch<M::Handle, A, M::Utility>,
            &TargetDecision<A, M::Utility>,
        ) -> Result<A, PlanError>,
    {
        Reviewed {
            planner: self,
            reader: None,
            review,
        }
    }
}

impl<'a, M, A, R: TreeReader + Copy> TreePlanner<ModelPlanner<'a, M, A>, R> {
    /// Run [`ModelPlanner::with_review`] after the chosen tree readout.
    #[must_use]
    pub fn with_review<S, F>(self, review: F) -> Reviewed<'a, M, A, F, R>
    where
        M: Model<S, A>,
        A: Copy + Eq + Debug,
        F: FnMut(
            &Discrete<S, A>,
            &ModelSearch<M::Handle, A, M::Utility>,
            &TargetDecision<A, M::Utility>,
        ) -> Result<A, PlanError>,
    {
        Reviewed {
            planner: self.inner,
            reader: Some(self.policy),
            review,
        }
    }
}

impl<S, A, M, F, R> Policy<Discrete<S, A>> for Reviewed<'_, M, A, F, R>
where
    M: Model<S, A>,
    A: Copy + Eq + Debug,
    R: TreeReader + Copy,
    F: FnMut(
        &Discrete<S, A>,
        &ModelSearch<M::Handle, A, M::Utility>,
        &TargetDecision<A, M::Utility>,
    ) -> Result<A, PlanError>,
{
    type Action = A;
    type Info = TrainingTargets<A, M::Utility>;
    type Error = PlanError;

    fn act(
        &mut self,
        observation: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<TargetDecision<A, M::Utility>, PlanError> {
        self.act_with_cost(observation, rng)
            .map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        observation: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<PricedDecision<A, Self::Info>, PlanError> {
        Lane::one(observation, rng, PlanError::NoAction, |lanes| {
            self.planner.plan_with(lanes, self.reader, &mut self.review)
        })
    }
}

impl<S, A, M, F, R> BatchPolicy<Discrete<S, A>> for Reviewed<'_, M, A, F, R>
where
    M: Model<S, A>,
    A: Copy + Eq + Debug,
    R: TreeReader + Copy,
    F: FnMut(
        &Discrete<S, A>,
        &ModelSearch<M::Handle, A, M::Utility>,
        &TargetDecision<A, M::Utility>,
    ) -> Result<A, PlanError>,
{
    type Action = A;
    type Info = TrainingTargets<A, M::Utility>;
    type Error = PlanError;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<Vec<TargetDecision<A, M::Utility>>, PlanError> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<PricedDecisions<A, Self::Info>, PlanError> {
        Lane::batch(inputs, PlanError::NoAction, |lanes| {
            self.planner.plan_with(lanes, self.reader, &mut self.review)
        })
    }
}
