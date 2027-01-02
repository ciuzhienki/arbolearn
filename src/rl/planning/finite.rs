//! Compile an [`Mdp`] into the same decision and chance nodes for host and device search.

mod _scores;
mod _targets;
#[cfg(test)]
mod _tests;

use super::Model;
use crate::model::{
    ActionBreakdown, Evaluator, ExplainError, Input, ModelOutcome, Prediction, Transition,
};
use crate::rl::{
    Discrete,
    mdp::{Branch, Mdp},
};
use crate::utility::Backup;

/// A weighted action at a decision or an outcome at a chance node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub action: usize,
    pub prior: f64,
    pub next: usize,
    pub reward: f64,
    pub discount: f64,
}

impl Edge {
    fn backup(&self) -> Backup<f64> {
        Backup {
            reward: self.reward,
            discount: self.discount,
        }
    }
}

/// Empty edges indicate termination. The terminal payoff is already in the reward.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub value: f64,
    pub chance: bool,
    pub edges: Vec<Edge>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Dimensions,
    Discount,
    State(usize),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dimensions => {
                f.write_str("expected one finite value and one policy row per state")
            }
            Self::Discount => f.write_str("expected a discount between zero and one"),
            Self::State(state) => {
                write!(
                    f,
                    "unavailable transition, invalid priors, or nonfinite estimate at state {state}"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

/// Fixed dynamics, bootstrap estimates and priors for [`super::Planner::recurrent`].
///
/// State IDs and action slots match the MDP. Each stochastic action adds a chance afterstate with zero incoming reward and unit incoming discount. The real reward and discount apply once, on the sampled outcome. A deterministic action needs a single edge.
///
/// [`ValuePolicy`](crate::rl::control::ValuePolicy) and [`super::Planner`] can borrow the same graph. The [`Scorer`](crate::rl::control::Scorer) reads the stored child values directly, including chance expectations. Like [`super::OneStep`], it ignores priors and follows the observation's action order and mask. Use [`super::Planner::recurrent`] to search beyond that first layer.
///
/// ```
/// use arbolearn::rl::{Discrete, control::ValuePolicy, evaluate, mdp::{Branch, Mdp}, planning::{FiniteModel, Planner}};
/// use arbolearn::root::Rule;
/// let task = Mdp::new(0, vec![
///     vec![vec![Branch::new(0.5, 0, 0.), Branch::new(0.5, 1, 1.)], vec![Branch::new(1., 1, 0.6)]],
///     vec![vec![], vec![]],
/// ])?;
/// let model = FiniteModel::new(&task, 0.5, Some(&[1., 0.]))?;
/// let mut policy = ValuePolicy::new(&model, Rule::Argmax);
/// let row = policy.targets(&[&Discrete::new(0, [1, 0])])?;
/// assert_eq!(row[0].policy, [(1, 0.), (0, 1.)]);
/// assert_eq!(row[0].value, Some(0.75));
///
/// // Compare the two policies on the same starts, using 32 visits per search.
/// let mut planner = Planner::new(&model, 32);
/// let direct = evaluate(task.clone(), &mut policy, 7, 16, 8)?;
/// let searched = evaluate(task, &mut planner.recurrent(), 7, 16, 8)?;
/// let change = searched.paired_rewards(&direct)?;
/// assert!(change.mean_delta.is_finite());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct FiniteModel {
    nodes: Vec<Node>,
    states: usize,
    width: usize,
}

impl FiniteModel {
    /// Compile uniform priors. Omit estimates for zero bootstrap values. Terminal values are always zero.
    ///
    /// # Errors
    ///
    /// Rejects invalid discounts, inconsistent dimensions, and estimates that are not finite.
    pub fn new(mdp: &Mdp, gamma: f64, estimates: Option<&[f64]>) -> Result<Self, Error> {
        Self::compile(mdp, gamma, estimates, None)
    }

    /// Supply one row of nonnegative weights per state, including zeros for all unavailable slots. All-zero legal rows have uniform priors.
    ///
    /// # Errors
    ///
    /// Checks the priors and all inputs of [`Self::new`].
    pub fn with_policy(
        mdp: &Mdp,
        gamma: f64,
        estimates: &[f64],
        priors: &[Vec<f64>],
    ) -> Result<Self, Error> {
        Self::compile(mdp, gamma, Some(estimates), Some(priors))
    }

    /// Install a new critic without rebuilding the graph. Supply one estimate per MDP state, including a finite placeholder for each terminal. This sets terminal values to zero and recomputes every chance expectation from the new estimates in one pass.
    ///
    /// Returns the complete value column in [`Self::nodes`] order for a matching device table. The graph retains its existing rewards, discounts, and priors, including any previously centered rewards or lookahead priors. To change those, apply the relevant transformation to the original graph.
    ///
    /// # Errors
    ///
    /// A wrong length or non-finite estimate returns [`Error::Dimensions`]. An overflowing expectation returns [`Error::State`] with the afterstate index. Either failure leaves every prediction unchanged.
    pub fn update_values(&mut self, estimates: &[f64]) -> Result<Vec<f64>, Error> {
        if estimates.len() != self.states || !estimates.iter().all(|v| v.is_finite()) {
            return Err(Error::Dimensions);
        }
        let mut values = Vec::with_capacity(self.nodes.len());
        let (states, afterstates) = self.nodes.split_at(self.states);
        values.extend(states.iter().zip(estimates).map(
            |(node, &v)| {
                if node.edges.is_empty() { 0. } else { v }
            },
        ));
        for node in afterstates {
            // Every outcome returns to an MDP state. The incoming decision already accounted for the afterstate edge.
            let edges = node.edges.iter().map(|e| (e.prior, e.next, e.backup()));
            let expected =
                Mdp::expected_edges(edges, |s| values.get(s).copied().unwrap_or(f64::NAN))
                    .map_err(|_| Error::State(values.len()))?;
            values.push(expected);
        }
        for (node, &value) in self.nodes.iter_mut().zip(&values) {
            node.value = value;
        }
        Ok(values)
    }

    /// Compute priors from one Bellman sweep on the frozen estimates. Use the expected value of a chance afterstate without changing its probabilities. Search still starts with the original estimates.
    ///
    /// # Errors
    ///
    /// Checks the inputs of [`Self::new`] and rejects overflow in any action value.
    pub fn with_lookahead(
        mdp: &Mdp,
        gamma: f64,
        estimates: &[f64],
        rule: crate::rl::control::Boltzmann,
    ) -> Result<Self, Error> {
        let mut model = Self::new(mdp, gamma, Some(estimates))?;
        let mut weights = Vec::with_capacity(mdp.actions());
        for state in 0..model.states {
            let error = Error::State(state);
            let node = model.nodes.get(state).ok_or(error)?;
            if node.edges.is_empty() {
                continue;
            }
            weights.clear();
            for e in &node.edges {
                weights.push(model.score(state, e)?);
            }
            rule.normalize(&mut weights).map_err(|_| error)?;
            let node = model.nodes.get_mut(state).ok_or(error)?;
            for (edge, &weight) in node.edges.iter_mut().zip(&weights) {
                edge.prior = weight;
            }
        }
        Ok(model)
    }

    fn score(&self, state: usize, edge: &Edge) -> Result<f64, Error> {
        let child = self.nodes.get(edge.next).ok_or(Error::State(state))?;
        let value = edge.backup().apply(child.value);
        value
            .is_finite()
            .then_some(value)
            .ok_or(Error::State(state))
    }

    /// Center each chance outcome on its known one-step expectation. This changes individual simulated rewards while preserving the expected Bellman update for **any** continuation, up to rounding. It leaves the real [`Mdp`], discounts, deterministic edges, and all node values untouched.
    ///
    /// For an outcome with reward `r`, discount `d`, and successor estimate `v`, take `u = r + d v`. The afterstate already stores `z = E[u]`. Adding the control variate `z - u` to the reward makes every first backup equal to `z`. Later search adds the discounted changes to the visited successors. A partial set of outcomes can still give a biased estimate of these changes.
    ///
    /// Use with risk-neutral expected returns and a fixed model. Preserve original rewards for replay, risk measures, and path comparisons. Applying this method twice gives the same model. It takes one pass through the chance edges, with no extra per-visit cost.
    ///
    /// # Errors
    ///
    /// Returns [`Error::State`] if a centered reward cannot be represented.
    pub fn center_chance(mut self) -> Result<Self, Error> {
        let (states, afterstates) = self.nodes.split_at_mut(self.states);
        for (index, node) in afterstates.iter_mut().enumerate() {
            let error = Error::State(self.states + index);
            for edge in &mut node.edges {
                let estimate = states.get(edge.next).ok_or(error)?.value;
                edge.reward =
                    crate::utility::Backup::from_target(node.value, estimate, edge.discount).reward;
                if !edge.reward.is_finite() {
                    return Err(error);
                }
            }
        }
        Ok(self)
    }

    /// Use these state and afterstate values as the reference in [`ModelOutcome::explain`]. Compile a separate [`FiniteModel`] with the result of [`Mdp::value_iteration`] to compare a fitted critic with the optimal continuation. The reference never participates in the search.
    ///
    /// Both models must use the same state, action, and outcome indices. This follows those indices and reads actual rewards, discounts, and visit allocation from the supplied outcome. Different payoffs or transition probabilities can contribute to the choice and chance terms.
    ///
    /// # Errors
    ///
    /// Rejects a missing reference transition and propagates any failure of the explanation.
    pub fn explain(
        &self,
        start: usize,
        outcome: &ModelOutcome<'_, usize, f64>,
    ) -> Result<Vec<ActionBreakdown<usize>>, ExplainError<Error>> {
        if start >= self.nodes.len() {
            return Err(ExplainError::Reference(Error::State(start)));
        }
        outcome.explain(&start, |&parent, edge| {
            let next = self
                .edge(parent, edge.action)
                .ok_or(Error::State(parent))?
                .next;
            let value = self.nodes.get(next).ok_or(Error::State(next))?.value;
            Ok((next, value))
        })
    }

    fn edge(&self, parent: usize, action: usize) -> Option<&Edge> {
        let edges = &self.nodes.get(parent)?.edges;
        let index = edges.binary_search_by_key(&action, |e| e.action).ok()?;
        edges.get(index)
    }

    /// MDP states including terminals, followed by any chance afterstates.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// The number of slots needed for the widest decision or chance node.
    pub fn width(&self) -> usize {
        self.width
    }

    fn compile(
        mdp: &Mdp,
        gamma: f64,
        estimates: Option<&[f64]>,
        priors: Option<&[Vec<f64>]>,
    ) -> Result<Self, Error> {
        if !(0.0..=1.0).contains(&gamma) {
            return Err(Error::Discount);
        }
        if estimates.is_some_and(|v| v.len() != mdp.states() || !v.iter().all(|x| x.is_finite()))
            || priors.is_some_and(|p| p.len() != mdp.states())
        {
            return Err(Error::Dimensions);
        }
        let value = |state| {
            if mdp.legal(state).is_none_or(|a| a.is_empty()) {
                0.0
            } else {
                estimates.and_then(|v| v.get(state).copied()).unwrap_or(0.0)
            }
        };
        let transition = |action, prior, b: &Branch| Edge {
            action,
            prior,
            next: b.next,
            reward: b.reward,
            discount: gamma * b.discount,
        };
        let mut nodes = Vec::with_capacity(mdp.states());
        let mut chance = Vec::new();
        let mut width = mdp.actions();
        for state in 0..mdp.states() {
            let weights = priors.and_then(|p| p.get(state));
            if weights.is_some_and(|w| w.len() != mdp.actions()) {
                return Err(Error::State(state));
            }
            let mut edges = Vec::new();
            for action in 0..mdp.actions() {
                let weight = weights.and_then(|w| w.get(action)).copied();
                let Some(dist) = mdp.outcomes(state, action) else {
                    if weight.is_some_and(|w| w != 0.0) {
                        return Err(Error::State(state));
                    }
                    continue;
                };
                let prior = weight.unwrap_or(1.0);
                if !prior.is_finite() || prior < 0.0 {
                    return Err(Error::State(state));
                }
                if let [b] = dist {
                    edges.push(transition(action, prior, b));
                } else {
                    let next = mdp.states() + chance.len();
                    width = width.max(dist.len());
                    let expected =
                        Mdp::expected(dist, gamma, value).map_err(|_| Error::State(state))?;
                    chance.push(Node {
                        chance: true,
                        value: expected,
                        edges: dist
                            .iter()
                            .enumerate()
                            .map(|(i, b)| transition(i, b.probability, b))
                            .collect(),
                    });
                    edges.push(Edge {
                        action,
                        prior,
                        next,
                        reward: 0.0,
                        discount: 1.0,
                    });
                }
            }
            nodes.push(Node {
                value: value(state),
                chance: false,
                edges,
            });
        }
        nodes.extend(chance);
        Ok(Self {
            nodes,
            states: mdp.states(),
            width,
        })
    }

    fn predict(&self, handle: usize) -> Option<Prediction<usize, usize, f64>> {
        let node = self.nodes.get(handle)?;
        let value = node.value;
        Some(if node.edges.is_empty() {
            Prediction::Terminal(value)
        } else if node.chance {
            Prediction::Chance {
                handle,
                value,
                outcomes: node.edges.iter().map(|e| (e.action, e.prior)).collect(),
            }
        } else {
            // Scale before narrowing to the engine's f32 priors, including subnormal input rows.
            let peak = node.edges.iter().map(|e| e.prior).fold(0.0, f64::max);
            Prediction::Decision {
                handle,
                player: 0,
                value,
                actions: node.edges.iter().map(|e| e.action).collect(),
                priors: node
                    .edges
                    .iter()
                    .map(|e| {
                        if peak > 0.0 {
                            (e.prior / peak) as f32
                        } else {
                            1.0
                        }
                    })
                    .collect(),
            }
        })
    }
}

impl Model<usize, usize> for &FiniteModel {
    type Handle = usize;
    type Utility = f64;

    fn incomplete_batch(&self) -> super::PlanError {
        super::PlanError::Model
    }

    fn initial(
        &mut self,
        observations: &[&Discrete<usize, usize>],
        out: &mut Vec<Prediction<usize, usize, f64>>,
    ) {
        out.extend(
            observations
                .iter()
                .filter(|o| o.state < self.states)
                .filter_map(|o| self.predict(o.state)),
        );
    }
}

impl Evaluator<usize, usize, f64> for &FiniteModel {
    fn evaluate(
        &mut self,
        batch: &[&Input<usize, usize>],
        out: &mut Vec<Transition<usize, usize, f64>>,
    ) {
        out.extend(
            batch
                .iter()
                .filter_map(|i| self.transition(i.parent, i.action)),
        );
    }

    fn evaluate_borrowed(
        &mut self,
        batch: &[Input<&usize, usize>],
        out: &mut Vec<Transition<usize, usize, f64>>,
    ) {
        out.extend(
            batch
                .iter()
                .filter_map(|i| self.transition(*i.parent, i.action)),
        );
    }
}

// Owning the graph changes when the critic can be updated. Inference always reads a shared snapshot.
impl Model<usize, usize> for FiniteModel {
    type Handle = usize;
    type Utility = f64;

    fn incomplete_batch(&self) -> super::PlanError {
        <&Self as Model<usize, usize>>::incomplete_batch(&self)
    }

    fn initial(
        &mut self,
        observations: &[&Discrete<usize, usize>],
        out: &mut Vec<Prediction<usize, usize, f64>>,
    ) {
        (&*self).initial(observations, out);
    }
}

impl Evaluator<usize, usize, f64> for FiniteModel {
    fn evaluate(
        &mut self,
        batch: &[&Input<usize, usize>],
        out: &mut Vec<Transition<usize, usize, f64>>,
    ) {
        (&*self).evaluate(batch, out);
    }

    fn evaluate_borrowed(
        &mut self,
        batch: &[Input<&usize, usize>],
        out: &mut Vec<Transition<usize, usize, f64>>,
    ) {
        (&*self).evaluate_borrowed(batch, out);
    }
}

impl FiniteModel {
    fn transition(&self, state: usize, action: usize) -> Option<Transition<usize, usize, f64>> {
        let edge = self.edge(state, action)?;
        Some(Transition {
            reward: edge.reward,
            discount: edge.discount,
            child: self.predict(edge.next)?,
        })
    }
}
