//! Use an existing batched score policy to evaluate live decisions inside a recurrent tree.

use super::{_guided::Visible, Discrete, Model, PlanError, PriorScope};
use crate::model::{Evaluator, Input, Prediction, Transition};
use crate::rl::PolicyBatch;
use crate::rl::control::{
    DecisionRule, DoubleError, DoublePolicy, Scorer, Scores, ValueError, ValuePolicy,
};
use crate::root::PolicyCost;
use crate::utility::{Player, Utility};

#[cfg(test)]
mod _tests;

/// Which fields of a decision prediction come from the scoring policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreUse {
    /// Use the action probabilities and keep the original value. Appropriate for policy logits.
    Prior,
    /// Use the expected return and keep the original prior.
    Value,
    /// Use the policy and its accompanying value together.
    Both,
}

/// A scorer must return one score per supplied action in the supplied order and in the right player's coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreError<E> {
    Evaluation(E),
    /// The evaluator left a required field empty or supplied invalid weights or values.
    Invalid {
        row: usize,
    },
    /// First misaligned observation, player, action or policy cost in the compact batch.
    Misaligned {
        row: usize,
    },
}

impl<E> From<E> for ScoreError<E> {
    fn from(error: E) -> Self {
        Self::Evaluation(error)
    }
}

impl<E: std::fmt::Debug> std::fmt::Display for ScoreError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Evaluation(e) => write!(f, "leaf evaluation failed ({e:?})"),
            Self::Invalid { row } => write!(f, "invalid leaf prediction in row {row}"),
            Self::Misaligned { row } => {
                write!(f, "misaligned leaf prediction or cost in score row {row}")
            }
        }
    }
}
impl<E: std::fmt::Debug> std::error::Error for ScoreError<E> {}

/// One live decision in a [`LeafEvaluator`] call. The state is a clone of a rules position or a model handle. A cloned handle borrows the same prediction and does not transfer its ownership.
pub struct Leaf<'a, H, A, U = f64> {
    pub observation: &'a Discrete<H, A>,
    pub player: Player,
    /// Fill in observation order with finite nonnegative weights, at least one positive. Empty entries start as NaN. Extreme weights are rescaled before conversion to `f32`.
    pub priors: &'a mut [f64],
    /// The critic prediction in fixed player coordinates, initially absent.
    pub value: Option<U>,
}

pub(super) fn peak(weights: &[f64]) -> Option<f64> {
    crate::rng::weight_peak(weights.iter().copied()).map(|(_, peak)| peak)
}

impl<H, A, U: Utility> Leaf<'_, H, A, U> {
    fn aligned(&self, row: &Scores<A, U>) -> bool
    where
        A: Eq,
    {
        self.player == row.player
            && row
                .values
                .iter()
                .map(|(a, _)| a)
                .eq(self.observation.actions.iter())
    }

    fn prepare(&mut self, fields: ScoreUse) -> bool {
        if fields != ScoreUse::Prior && !self.value.is_some_and(crate::root::finite) {
            return false;
        }
        if fields != ScoreUse::Value {
            let Some(max) = peak(self.priors) else {
                return false;
            };
            if max < f64::from(f32::MIN_POSITIVE) || max > f64::from(f32::MAX) {
                for x in &mut *self.priors {
                    *x /= max;
                }
            }
            return self.observation.actions.len() == self.priors.len();
        }
        true
    }
}

/// Supply policy weights, a critic prediction, or both for each live decision. Use [`super::GameLeaves`] in a rules search or [`Scored`] for a recurrent model, including at the initial root. Batch order and action order must stay fixed. Implement this trait for a snapshot, use a closure, or pass a [`ValuePolicy`] to derive both fields from a row of action scores.
pub trait LeafEvaluator<H, A, U: Utility = f64> {
    type Error;
    fn evaluate_leaves(
        &mut self,
        batch: &mut [Leaf<'_, H, A, U>],
    ) -> Result<(), ScoreError<Self::Error>>;

    /// Check any extra requirements for sampling a leaf with this many legal actions.
    /// The default accepts any valid weights. Implementations that promise exploration
    /// can reject a width at which a positive probability would round to zero.
    /// Labels, mode selection and recorded-action queries skip this check.
    ///
    /// # Errors
    ///
    /// Return an error if the evaluator's sampling rule cannot be used at this width.
    fn check_leaf_sampling(&self, _eligible: usize) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Predict the same leaves and report the current decision charge
    /// already subtracted from each value. Return one cost per input in
    /// order, or an empty vector when all charges are zero.
    ///
    /// [`super::LeafProposal`] uses these charges when it acts as the
    /// policy or supplies a baseline for replay. Inside a search the
    /// value itself already includes any charge at the leaf.
    ///
    /// # Errors
    ///
    /// As for [`Self::evaluate_leaves`].
    fn evaluate_leaf_costs(
        &mut self,
        batch: &mut [Leaf<'_, H, A, U>],
    ) -> Result<Vec<PolicyCost>, ScoreError<Self::Error>> {
        self.evaluate_leaves(batch)?;
        Ok(Vec::new())
    }
}

// Both predictors have checked their row count. Reuse the selector
// when there is no critic and release each row as soon as it is read.
fn write_scores<H, A: Eq, U: Utility, E>(
    batch: &mut [Leaf<'_, H, A, U>],
    scores: impl Iterator<Item = (Option<Scores<A, U>>, Scores<A, U>)>,
    rule: &impl DecisionRule<Discrete<H, A>, A>,
    failure: impl Fn(crate::root::Error) -> E,
) -> Result<Vec<PolicyCost>, ScoreError<E>> {
    let n = batch.len();
    let mut weights = Vec::new();
    let mut costs = Vec::new();
    for (row, ((select, critic), leaf)) in scores.zip(batch).enumerate() {
        let select = select.as_ref().unwrap_or(&critic);
        if !leaf.aligned(&critic) {
            return Err(ScoreError::Misaligned { row });
        }
        let (value, cost) = select
            .sweep_with_cost(leaf.observation, rule, &critic, &mut weights, leaf.priors)
            .map_err(|e| ScoreError::Evaluation(failure(e)))?;
        leaf.value = Some(value);
        if !cost.is_zero() {
            costs.resize(n, PolicyCost::default());
            *costs.get_mut(row).ok_or(ScoreError::Misaligned { row })? = cost;
        }
    }
    Ok(costs)
}

impl<H, A, U: Utility, E, F> LeafEvaluator<H, A, U> for F
where
    F: FnMut(&mut [Leaf<'_, H, A, U>]) -> Result<(), E>,
{
    type Error = E;
    fn evaluate_leaves(&mut self, batch: &mut [Leaf<'_, H, A, U>]) -> Result<(), ScoreError<E>> {
        self(batch).map_err(ScoreError::Evaluation)
    }
}

impl<
    H,
    A: Eq,
    U: Utility,
    C: Scorer<Discrete<H, A>, Action = A, Utility = U>,
    R: DecisionRule<Discrete<H, A>, A>,
> LeafEvaluator<H, A, U> for ValuePolicy<C, R>
{
    type Error = ValueError<C::Error>;

    fn check_leaf_sampling(&self, eligible: usize) -> Result<(), Self::Error> {
        if let crate::root::BranchRule::Weighted(rule) = self.rule.branch_rule() {
            rule.validate_sampling(eligible)
                .map_err(ValueError::Target)?;
        }
        Ok(())
    }

    fn evaluate_leaves(
        &mut self,
        batch: &mut [Leaf<'_, H, A, U>],
    ) -> Result<(), ScoreError<Self::Error>> {
        self.evaluate_leaf_costs(batch).map(drop)
    }

    fn evaluate_leaf_costs(
        &mut self,
        batch: &mut [Leaf<'_, H, A, U>],
    ) -> Result<Vec<PolicyCost>, ScoreError<Self::Error>> {
        let inputs: Vec<_> = batch.iter().map(|leaf| leaf.observation).collect();
        let scores = self.predict(&inputs).map_err(ScoreError::Evaluation)?;
        write_scores(batch, scores.into_rows(), &self.rule, ValueError::Target)
    }
}

impl<
    H,
    A: Eq,
    U: Utility,
    S: Scorer<Discrete<H, A>, Action = A, Utility = U>,
    C: Scorer<Discrete<H, A>, Action = A, Utility = U>,
    R: DecisionRule<Discrete<H, A>, A>,
> LeafEvaluator<H, A, U> for DoublePolicy<S, C, R>
{
    type Error = DoubleError<S::Error, C::Error>;

    fn check_leaf_sampling(&self, eligible: usize) -> Result<(), Self::Error> {
        LeafEvaluator::<H, A, U>::check_leaf_sampling(&self.selector, eligible)
            .map_err(DoubleError::Selector)
    }

    fn evaluate_leaves(
        &mut self,
        batch: &mut [Leaf<'_, H, A, U>],
    ) -> Result<(), ScoreError<Self::Error>> {
        self.evaluate_leaf_costs(batch).map(drop)
    }

    fn evaluate_leaf_costs(
        &mut self,
        batch: &mut [Leaf<'_, H, A, U>],
    ) -> Result<Vec<PolicyCost>, ScoreError<Self::Error>> {
        let inputs: Vec<_> = batch.iter().map(|leaf| leaf.observation).collect();
        let scores = self.predict(&inputs).map_err(ScoreError::Evaluation)?;
        write_scores(batch, scores.into_rows(), &self.selector.rule, |e| {
            DoubleError::Selector(ValueError::Target(e))
        })
    }
}

type LeafBatch<'a, H, A, U, E> = Result<Vec<Leaf<'a, H, A, U>>, ScoreError<E>>;
type PricedLeaves<'a, H, A, U, E> = Result<PolicyBatch<Leaf<'a, H, A, U>>, ScoreError<E>>;

// Only commit a batch after all predictions pass validation. Both the live tree and proposals use one probability buffer across successive batches.
pub(super) fn evaluate<'a, H, A, U: Utility, C: LeafEvaluator<H, A, U>>(
    evaluator: &mut C,
    rows: impl ExactSizeIterator<Item = (&'a Discrete<H, A>, Player)> + Clone,
    fields: ScoreUse,
    scratch: &'a mut Vec<f64>,
) -> LeafBatch<'a, H, A, U, C::Error> {
    evaluate_batch(evaluator, rows, fields, scratch, false).map(PolicyBatch::into_estimates)
}

pub(super) fn evaluate_batch<'a, H, A, U: Utility, C: LeafEvaluator<H, A, U>>(
    evaluator: &mut C,
    rows: impl ExactSizeIterator<Item = (&'a Discrete<H, A>, Player)> + Clone,
    fields: ScoreUse,
    scratch: &'a mut Vec<f64>,
    priced: bool,
) -> PricedLeaves<'a, H, A, U, C::Error> {
    if rows.len() == 0 {
        return Ok(Vec::new().into());
    }
    let mut width = 0usize;
    for (row, (obs, _)) in rows.clone().enumerate() {
        width = width
            .checked_add(obs.actions.len())
            .ok_or(ScoreError::Invalid { row })?;
    }
    scratch.clear();
    scratch
        .try_reserve(width)
        .map_err(|_| ScoreError::Invalid { row: 0 })?;
    scratch.resize(width, f64::NAN);
    let mut remaining = scratch.as_mut_slice();
    let mut batch = Vec::with_capacity(rows.len());
    for (observation, player) in rows.clone() {
        let (priors, rest) = remaining.split_at_mut(observation.actions.len());
        remaining = rest;
        batch.push(Leaf {
            observation,
            player,
            priors,
            value: None,
        });
    }
    let costs = if priced {
        evaluator.evaluate_leaf_costs(&mut batch)?
    } else {
        evaluator.evaluate_leaves(&mut batch)?;
        Vec::new()
    };
    for (row, (leaf, (view, player))) in batch.iter_mut().zip(rows).enumerate() {
        if !std::ptr::eq(leaf.observation, view) || leaf.player != player {
            return Err(ScoreError::Misaligned { row });
        }
        if let Some(cost) = costs.get(row)
            && (cost.actor().is_some_and(|p| p != usize::from(player))
                || cost.is_transfer() && U::PLAYERS != 2)
        {
            return Err(ScoreError::Misaligned { row });
        }
        if !leaf.prepare(fields) {
            return Err(ScoreError::Invalid { row });
        }
    }
    let row = batch.len().min(costs.len());
    PolicyBatch::from_columns(batch, costs).ok_or(ScoreError::Misaligned { row })
}

/// Evaluate a [`LeafEvaluator`] once per batch of new decisions. The scorer receives a clone of each live model handle as its state. An initial prediction can contain extra moves. Only the observed actions contribute to the root probabilities and value. Restrictions added later by a search specification affect allocation only.
///
/// Rewards, discounts, chance predictions and terminal payoffs stay as supplied by the model. If an afterstate represents a full expectation under the old values, update that estimate in the underlying model as well. Use [`ScoreUse::Prior`] for logits without a return interpretation.
///
/// ```
/// use arbolearn::rl::{Discrete, Step, control::{QTable, ValuePolicy},
///     planning::{Deterministic, OneStep, ScoreUse, Scored}};
/// use arbolearn::root::Rule;
///
/// let mut q = QTable::default();
/// q.set(1, 0, 6.)?;
/// let step = |s: &i32, a: i32| Ok::<_, ()>(Step::new(Discrete::new(s + a, [0, 1]), 1.));
/// let model = Deterministic::new(0.5, step, |_| 0.)?;
/// let mut guided = Scored::new(model, ValuePolicy::new(&q, Rule::GREEDY), ScoreUse::Both);
/// let root = Discrete::new(0, [0, 1]);
/// let rows = OneStep::new(&mut guided).values(&[&root])?;
/// assert_eq!(rows[0].values, [(0, 1.), (1, 4.)]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct Scored<M, C, E> {
    pub inner: M,
    pub policy: C,
    pub scope: PriorScope,
    pub fields: ScoreUse,
    error: Option<ScoreError<E>>,
    probabilities: Vec<f64>,
}

impl<M, C, E> Scored<M, C, E> {
    pub fn new<H, A, U: Utility>(inner: M, policy: C, fields: ScoreUse) -> Self
    where
        M: Evaluator<H, A, U>,
        C: LeafEvaluator<H, A, U, Error = E>,
    {
        Self {
            inner,
            policy,
            fields,
            scope: PriorScope::All,
            error: None,
            probabilities: Vec::new(),
        }
    }

    /// A failed batch invalidates its decision priors so normal validation retires every handle. Read the original cause here before the next inference.
    pub fn last_error(&self) -> Option<&ScoreError<E>> {
        self.error.as_ref()
    }

    fn children<H: Clone, A: Copy + Eq, U: Utility>(
        &mut self,
        count: usize,
        out: &mut [Transition<H, A, U>],
    ) where
        C: LeafEvaluator<H, A, U, Error = E>,
    {
        if self.scope != PriorScope::Root && out.len() == count {
            self.guide(out.iter_mut().map(|t| (&mut t.child, None)));
        }
    }

    fn guide<'a, H: Clone + 'a, A: Copy + Eq + 'a, U: Utility + 'a>(
        &mut self,
        rows: impl Iterator<Item = (&'a mut Prediction<H, A, U>, Option<&'a [A]>)>,
    ) where
        C: LeafEvaluator<H, A, U, Error = E>,
    {
        let mut views = Vec::new();
        let mut decisions = Vec::new();
        for (node, observed) in rows {
            if let Some(row) = Visible::new(node, observed) {
                views.push(Discrete::new(
                    row.handle.clone(),
                    row.actions().collect::<Vec<_>>(),
                ));
                decisions.push(row);
            }
        }
        let inputs = views
            .iter()
            .zip(&decisions)
            .map(|(view, node)| (view, node.player));
        match evaluate(
            &mut self.policy,
            inputs,
            self.fields,
            &mut self.probabilities,
        ) {
            Ok(batch) => {
                for (mut node, leaf) in decisions.into_iter().zip(batch) {
                    if self.fields != ScoreUse::Prior
                        && let Some(value) = leaf.value
                    {
                        *node.value = value;
                    }
                    if self.fields != ScoreUse::Value {
                        node.write(leaf.priors);
                    }
                }
            }
            Err(error) => {
                self.error = Some(error);
                for node in decisions {
                    node.priors.fill(f32::NAN);
                }
            }
        }
    }
}

impl<H: Clone, A: Copy + Eq, U: Utility, M, C, E> Evaluator<H, A, U> for Scored<M, C, E>
where
    M: Evaluator<H, A, U>,
    C: LeafEvaluator<H, A, U, Error = E>,
{
    fn evaluate(&mut self, inputs: &[&Input<H, A>], out: &mut Vec<Transition<H, A, U>>) {
        self.error = None;
        self.inner.evaluate(inputs, out);
        self.children(inputs.len(), out);
    }

    fn evaluate_borrowed(&mut self, inputs: &[Input<&H, A>], out: &mut Vec<Transition<H, A, U>>) {
        self.error = None;
        self.inner.evaluate_borrowed(inputs, out);
        self.children(inputs.len(), out);
    }
}

impl<S, A: Copy + Eq, M: Model<S, A>, C, E> Model<S, A> for Scored<M, C, E>
where
    C: LeafEvaluator<M::Handle, A, M::Utility, Error = E>,
{
    type Handle = M::Handle;
    type Utility = M::Utility;

    fn initial(
        &mut self,
        observations: &[&Discrete<S, A>],
        out: &mut Vec<Prediction<Self::Handle, A, Self::Utility>>,
    ) {
        self.error = None;
        self.inner.initial(observations, out);
        if self.scope != PriorScope::Interior && out.len() == observations.len() {
            self.guide(
                out.iter_mut()
                    .zip(observations)
                    .map(|(row, obs)| (row, Some(obs.actions.as_slice()))),
            );
        }
    }

    fn incomplete_batch(&self) -> PlanError {
        self.inner.incomplete_batch()
    }

    fn release(&mut self, handle: Self::Handle) {
        self.inner.release(handle);
    }
}
