//! Use action values or logits as priors on recurrent decisions.

use super::{Discrete, Model, PlanError, check_observed};
use crate::model::{Evaluator, Input, Prediction, Transition};
use crate::rl::control::Boltzmann;
use crate::utility::{Player, Utility};

// Both scorers must see exactly the same moves. Keep model order even when the observation lists those moves in a different order.
pub(super) struct Visible<'a, H, A, U> {
    pub handle: &'a H,
    pub player: Player,
    pub value: &'a mut U,
    pub priors: &'a mut [f32],
    actions: &'a [A],
    slots: Option<Vec<usize>>,
}

impl<'a, H, A: Copy + Eq, U: Utility> Visible<'a, H, A, U> {
    pub fn new(node: &'a mut Prediction<H, A, U>, observed: Option<&[A]>) -> Option<Self> {
        // Leave invalid predictions untouched for the planner to diagnose.
        if !matches!(node, Prediction::Decision { .. }) || node.check().is_err() {
            return None;
        }
        let Prediction::Decision {
            handle,
            player,
            value,
            actions,
            priors,
        } = node
        else {
            return None;
        };
        let slots = if let Some(mask) = observed {
            check_observed(mask, actions).ok()?;
            (mask.len() != actions.len()).then(|| {
                actions
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| mask.contains(a).then_some(i))
                    .collect()
            })
        } else {
            None
        };
        Some(Self {
            handle,
            player: *player,
            value,
            actions,
            priors,
            slots,
        })
    }

    pub fn actions(&self) -> impl Iterator<Item = A> + '_ {
        let n = self.slots.as_ref().map_or(self.actions.len(), Vec::len);
        (0..n).filter_map(|i| {
            let index = self
                .slots
                .as_ref()
                .and_then(|s| s.get(i))
                .copied()
                .unwrap_or(i);
            self.actions.get(index).copied()
        })
    }

    pub fn write(&mut self, probabilities: &[f64]) {
        if let Some(slots) = &self.slots {
            self.priors.fill(0.);
            for (&i, &p) in slots.iter().zip(probabilities) {
                if let Some(x) = self.priors.get_mut(i) {
                    *x = p as f32;
                }
            }
        } else {
            for (x, &p) in self.priors.iter_mut().zip(probabilities) {
                *x = p as f32;
            }
        }
    }
}

/// Which decisions receive guidance. Chance probabilities are never changed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum PriorScope {
    #[default]
    All,
    Root,
    Interior,
}

/// Replace model priors with a softmax over scores from a frozen policy or action-value function. The score sees the model handle, the acting player, and one legal action. Supply a finite score in that player's coordinates.
/// At the root only actions in the observation receive scores. An invalid score fails search through the usual prior validation.
///
/// Use [`PriorScope::Interior`] to improve simulated play while preserving the model's candidate selection and priors at the real decision.
#[derive(Debug, Clone)]
pub struct Guided<M, F> {
    pub inner: M,
    pub scope: PriorScope,
    root_rule: Boltzmann,
    interior_rule: Boltzmann,
    score: F,
    scores: Vec<f64>,
}

impl<M, F> Guided<M, F> {
    pub fn new<H, A, U>(inner: M, rule: Boltzmann, score: F) -> Self
    where
        M: Evaluator<H, A, U>,
        F: FnMut(&H, Player, A) -> f64,
    {
        Self {
            inner,
            root_rule: rule,
            interior_rule: rule,
            score,
            scope: PriorScope::All,
            scores: Vec::new(),
        }
    }

    /// Use a different temperature on simulated decisions. The initial
    /// prediction still uses the rule passed to [`Self::new`]. A larger
    /// interior temperature spreads probability more evenly. This method
    /// leaves [`Self::scope`] and the scoring function unchanged.
    #[must_use]
    pub fn with_interior_rule(mut self, rule: Boltzmann) -> Self {
        self.interior_rule = rule;
        self
    }

    fn guide<H, A: Copy + Eq, U: Utility>(
        &mut self,
        p: &mut Prediction<H, A, U>,
        observed: Option<&[A]>,
    ) where
        F: FnMut(&H, Player, A) -> f64,
    {
        let Some(mut node) = Visible::new(p, observed) else {
            return;
        };
        self.scores.clear();
        self.scores.extend(
            node.actions()
                .map(|a| (self.score)(node.handle, node.player, a)),
        );
        let rule = if observed.is_some() {
            self.root_rule
        } else {
            self.interior_rule
        };
        if rule.normalize(&mut self.scores).is_err() {
            // Retain every returned handle for the planner's normal cleanup.
            node.priors.fill(f32::NAN);
            return;
        }
        node.write(&self.scores);
    }
}

impl<H, A: Copy + Eq, U: Utility, M, F> Evaluator<H, A, U> for Guided<M, F>
where
    M: Evaluator<H, A, U>,
    F: FnMut(&H, Player, A) -> f64,
{
    fn evaluate(&mut self, batch: &[&Input<H, A>], out: &mut Vec<Transition<H, A, U>>) {
        self.inner.evaluate(batch, out);
        self.children(batch.len(), out);
    }

    fn evaluate_borrowed(&mut self, batch: &[Input<&H, A>], out: &mut Vec<Transition<H, A, U>>)
    where
        H: Clone,
    {
        self.inner.evaluate_borrowed(batch, out);
        self.children(batch.len(), out);
    }
}

impl<M, F> Guided<M, F> {
    fn children<H, A: Copy + Eq, U: Utility>(
        &mut self,
        count: usize,
        out: &mut [Transition<H, A, U>],
    ) where
        F: FnMut(&H, Player, A) -> f64,
    {
        if self.scope != PriorScope::Root && count == out.len() {
            for step in out {
                self.guide(&mut step.child, None);
            }
        }
    }
}

impl<S, A: Copy + Eq, M, F> Model<S, A> for Guided<M, F>
where
    M: Model<S, A>,
    F: FnMut(&M::Handle, Player, A) -> f64,
{
    type Handle = M::Handle;
    type Utility = M::Utility;
    fn initial(
        &mut self,
        observations: &[&Discrete<S, A>],
        out: &mut Vec<Prediction<Self::Handle, A, Self::Utility>>,
    ) {
        self.inner.initial(observations, out);
        if self.scope != PriorScope::Interior && out.len() == observations.len() {
            for (p, obs) in out.iter_mut().zip(observations) {
                self.guide(p, Some(&obs.actions));
            }
        }
    }
    fn incomplete_batch(&self) -> PlanError {
        self.inner.incomplete_batch()
    }
    fn release(&mut self, handle: Self::Handle) {
        self.inner.release(handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::Step;
    use crate::rl::planning::{Deterministic, OneStep};
    use crate::search::Error;
    use std::cell::Cell;

    #[test]
    fn separate_temperatures_reuse_the_same_score_and_legal_mask() {
        let base = Deterministic::new(
            0.5,
            |&s: &i32, _a| Ok::<_, ()>(Step::new(Discrete::new(s, [0, 1]), 1.)),
            |_s| 3.,
        )
        .unwrap();
        let mut model = Guided::new(base, Boltzmann::new(1.).unwrap(), |_, _, a| f64::from(a))
            .with_interior_rule(Boltzmann::new(4.).unwrap());
        let obs = Discrete::new(5, [0, 1]);
        let mut initial = Vec::new();
        model.initial(&[&obs], &mut initial);
        let mut next = Vec::new();
        model.evaluate(
            &[&Input {
                parent: 5,
                action: 0,
            }],
            &mut next,
        );
        for (prediction, temp) in [(&initial[0], 1.0_f64), (&next[0].child, 4.)] {
            let Prediction::Decision { priors, value, .. } = prediction else {
                panic!("expected a decision");
            };
            assert_eq!(*value, 3.);
            let p = 1. / (1. + (1. / temp).exp());
            assert_eq!(priors, &[p as f32, (1. - p) as f32]);
        }
    }

    #[test]
    fn identical_one_step_values_can_change_the_winner_with_budget() -> Result<(), PlanError> {
        use crate::rl::Policy;
        use crate::rl::planning::{Measured, Planner};
        use crate::rng::Rng;
        use crate::search::Noise;
        use std::num::NonZeroU32;

        let root = Discrete::new(0u32, [0, 1]);
        // The log prior favors action 0 by 0.04. The same two predictions favor action 1 by sqrt(max_visits) * 0.01 / sigma. Repeating the cached visits changes their weight even though no new data arrive.
        for (visits, temperature, limit, winner) in [
            (8, 1., None, 0),
            (32, 1., None, 1),
            (32, 0.5, None, 0),
            (8, 1., Some(4), 0),
            (32, 1., Some(4), 0),
            (128, 1., Some(4), 0),
            (32, 1., Some(64), 1),
        ] {
            let model = Deterministic::new(
                1.,
                |_: &u32, a: u32| Ok::<_, ()>(Step::new(Discrete::new(1 + a, [0, 1]), 0.)),
                |s| match s.state {
                    0 => 0.,
                    1 => 1.,
                    _ => 1.01,
                },
            )?;
            let mut prior = Guided::new(model, Boltzmann::new(temperature).unwrap(), |_, _, a| {
                if a == 0 { 0.04 } else { 0. }
            });
            prior.scope = PriorScope::Root;
            let one = OneStep::new(&mut prior).values(&[&root])?;
            assert_eq!(one[0].values, [(0, 1.), (1, 1.01)]);
            assert_eq!(one[0].greedy(), Some(1));
            let mut planner = Planner::new(Measured::new(prior), visits);
            planner.config.root_scale_limit = limit.and_then(NonZeroU32::new);
            planner.spec.noise = Noise::Zero;
            let choice = planner
                .recurrent()
                .with_horizon(NonZeroU32::MIN)
                .act(&root, &mut Rng::new(11))?;
            assert_eq!(planner.evaluator.counts().recurrent_rows, 2);
            assert_eq!(choice.action, winner);
        }
        Ok(())
    }

    #[test]
    fn change_only_the_selected_decisions() {
        let rule = Boltzmann::new(0.7).unwrap();
        let obs = Discrete::new(1i32, [0, 1]);
        let calls = Cell::new(0);
        let base = Deterministic::new(
            0.5,
            |&s: &i32, a| Ok::<_, ()>(Step::new(Discrete::new(s + a, [0, 1]), 1.)),
            |s| f64::from(s.state),
        )
        .unwrap();
        let mut model = Guided::new(base, rule, |s, player, a| {
            assert_eq!(player, 0);
            calls.set(calls.get() + 1);
            f64::from(*s + a)
        });
        let mut chance = Prediction::Chance {
            handle: 1,
            value: 2.,
            outcomes: vec![(0, 0.4), (1, 0.6)],
        };
        let before = chance.clone();
        model.guide(&mut chance, None);
        assert_eq!(before, chance);
        assert_eq!(calls.get(), 0);
        for (scope, n) in [
            (PriorScope::Root, 2),
            (PriorScope::Interior, 4),
            (PriorScope::All, 6),
        ] {
            calls.set(0);
            model.scope = scope;
            let result = OneStep::new(&mut model).values(&[&obs]).unwrap();
            assert_eq!(result[0].values, [(0, 1.5), (1, 2.)]);
            assert_eq!(calls.get(), n);
            let mut initial = Vec::new();
            model.initial(&[&obs], &mut initial);
            if let Prediction::Decision { priors, .. } = &initial[0] {
                assert_eq!(priors[0] < priors[1], scope != PriorScope::Interior);
            } else {
                panic!("decision expected");
            }
        }
        let mut invalid = Guided::new(model.inner, rule, |_, _, _| f64::INFINITY);
        assert_eq!(
            OneStep::new(&mut invalid).values(&[&obs]),
            Err(PlanError::Search(Error::NonFinitePrior))
        );
    }
}
