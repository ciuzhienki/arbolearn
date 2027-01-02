//! The decision at one fully scored node of a policy tree.

use crate::root::{BranchRule, PriorUpdate, Rule};

/// Apply a tree decision rule to a complete row of action values.
/// Each action has a single visit. A [`PriorUpdate`] on its own uses
/// equal weights. Wrap it in [`ActionPrior`] for state-dependent weights.
///
/// The rule and its weights must remain fixed during planning. A finite
/// planner can reuse the weights each time it visits a state.
pub trait DecisionRule<O, A> {
    /// Weighting rule at every decision being planned.
    fn branch_rule(&self) -> BranchRule;

    /// Nonnegative unnormalized weight. Queried only for a prior update.
    /// Evaluate it by action identity, since root masks can change order.
    fn prior(&self, _observation: &O, _action: &A) -> f64 {
        1.
    }
}

impl<O, A, R: DecisionRule<O, A> + ?Sized> DecisionRule<O, A> for &R {
    fn branch_rule(&self) -> BranchRule {
        R::branch_rule(self)
    }
    fn prior(&self, observation: &O, action: &A) -> f64 {
        R::prior(self, observation, action)
    }
}

impl<O, A> DecisionRule<O, A> for crate::rl::control::EpsilonGreedy {
    fn branch_rule(&self) -> BranchRule {
        Rule::from(*self).into()
    }
}

impl<O, A> DecisionRule<O, A> for Rule {
    fn branch_rule(&self) -> BranchRule {
        (*self).into()
    }
}

impl<O, A> DecisionRule<O, A> for PriorUpdate {
    fn branch_rule(&self) -> BranchRule {
        (*self).into()
    }
}

impl<O, A> DecisionRule<O, A> for BranchRule {
    fn branch_rule(&self) -> BranchRule {
        *self
    }
}

/// An update and a fixed function giving a weight per legal action.
///
/// ```
/// use arbolearn::rl::{Discrete, control::{ActionPrior, QTable, ValuePolicy}};
/// use arbolearn::root::{PriorUpdate, PriorValue};
/// let mut q = QTable::default();
/// q.set(2, 'b', 1.)?;
/// let obs = Discrete::new(2, ['b', 'a']);
/// let update = PriorUpdate::new(3_f64.ln()).with_value(PriorValue::Soft);
/// let rule = ActionPrior::new(update, |_: &Discrete<i32, char>, a: &char| {
///     if *a == 'b' { 1. } else { 3. }
/// });
/// let mut actor = ValuePolicy::new(&q, rule);
/// let row = actor.targets(&[&obs])?.remove(0);
/// assert!((row.policy[0].1 - 0.5).abs() < 1e-14);
/// assert!((row.value.unwrap() - 1.5_f64.ln() / 3_f64.ln()).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ActionPrior<F> {
    pub update: PriorUpdate,
    pub weight: F,
}

impl<F> ActionPrior<F> {
    pub const fn new(update: PriorUpdate, weight: F) -> Self {
        Self { update, weight }
    }
}

impl<O, A, F: Fn(&O, &A) -> f64> DecisionRule<O, A> for ActionPrior<F> {
    fn branch_rule(&self) -> BranchRule {
        self.update.into()
    }

    fn prior(&self, observation: &O, action: &A) -> f64 {
        (self.weight)(observation, action)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::control::{DoubleError, QTable, Scores, ValueError, ValuePolicy};
    use crate::rl::{ActionEvaluator, ActionQuery, Discrete};
    use crate::root::{Error, PriorValue};
    use crate::utility::{GeneralSum, ZeroSum};

    #[test]
    fn check_charges_and_known_support_before_scoring() {
        let elite = BranchRule::Weighted(Rule::Elite(2));
        assert_eq!(elite.validate_for::<f64>(0), Err(Error::NoDecision));
        assert_eq!(elite.validate_for::<f64>(1), Err(Error::InvalidRule));
        assert_eq!(elite.validate_for::<f64>(2), Ok(()));
        let update = PriorUpdate::new(0.).with_value(PriorValue::Transfer);
        let fee = BranchRule::from(update);
        assert_eq!(
            fee.validate_for::<GeneralSum<3>>(1),
            Err(Error::InvalidRule)
        );
        assert_eq!(fee.validate_for::<ZeroSum>(1), Ok(()));
        let source = |_: &[&()]| -> Result<Vec<Scores<u8>>, ()> { panic!("invoked scorer") };
        let mut policy = ValuePolicy::new(source, update);
        let invalid = ValueError::Target(Error::InvalidRule);
        assert!(policy.targets(&[]).unwrap().is_empty());
        assert_eq!(policy.targets(&[&()]), Err(invalid));
        let mut double = policy.with_critic(source);
        assert_eq!(
            double.evaluate_actions(&[ActionQuery {
                observation: &(),
                action: None,
                seed: 7
            }]),
            Err(DoubleError::Selector(ValueError::Target(
                Error::InvalidRule
            )))
        );
        let obs = Discrete::new((), ['a', 'b']);
        let readout = ActionPrior::new(update, |_: &Discrete<(), char>, _: &char| {
            panic!("invoked prior")
        });
        assert_eq!(
            QTable::default().expected_value(&obs, readout),
            Err(crate::rl::control::Error::InvalidRule)
        );
    }
}
