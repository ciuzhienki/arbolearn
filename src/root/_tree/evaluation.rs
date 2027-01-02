use crate::root::{Branch, BranchRule, Conditional, Error, Player, PolicyCost, TrainingTargets};
use crate::utility::{ActionEstimate, Utility};

/// One root policy with values for every slot, including zero probability
/// alternatives. A single expansion, a discrete tree and sampled proposals
/// can all return this same view. See [`BranchRule::evaluate_root`].
#[derive(Debug, Clone, PartialEq)]
pub struct TreeEvaluation<A, U> {
    branches: Vec<Branch<A, U>>,
    policy: Vec<f64>,
    value: U,
    cost: PolicyCost,
}

impl BranchRule {
    /// Reweight a retained root without changing visits or evaluating
    /// the environment. Use [`Branch::new`] for a complete one-step
    /// search. Use the stored counts for a deeper or sampled search.
    ///
    /// Priors, if supplied, follow branch order. A prior update uses
    /// equal weights by default. Other rules ignore the prior values.
    /// This consumes and reuses both buffers. For a value alone or a
    /// separate critic use [`Self::write_values`].
    ///
    /// # Errors
    ///
    /// Rejects a missing decision, invalid rules, non-finite payoffs,
    /// mismatched lengths and invalid priors for a prior update.
    pub fn evaluate_root<A, U: Utility>(
        self,
        player: Player,
        branches: Vec<Branch<A, U>>,
        priors: Option<Vec<f64>>,
    ) -> Result<TreeEvaluation<A, U>, Error> {
        if player >= U::PLAYERS {
            return Err(Error::NoDecision);
        }
        if priors.as_ref().is_some_and(|p| p.len() != branches.len()) {
            return Err(Error::Dimensions);
        }
        let mut policy = priors.unwrap_or_else(|| vec![1.; branches.len()]);
        if self.uses_priors() {
            self.validate_for::<U>(branches.len())?;
            crate::root::_prior::check_inputs(&policy, branches.iter().map(|b| b.value))?;
        }
        let (value, cost) =
            self.price_with(player, &branches, &mut policy, &mut Vec::new(), |v, _| v)?;
        Ok(TreeEvaluation::new(branches, policy, value, cost))
    }
}

impl<A, U> TreeEvaluation<A, U> {
    pub(crate) fn new(
        branches: Vec<Branch<A, U>>,
        policy: Vec<f64>,
        value: U,
        cost: PolicyCost,
    ) -> Self {
        debug_assert_eq!(branches.len(), policy.len());
        Self {
            branches,
            policy,
            value,
            cost,
        }
    }

    /// Slots in search order, including their visits, payoffs and
    /// teaching probabilities. Multiple slots can map to one action.
    pub fn slots(&self) -> impl ExactSizeIterator<Item = (&Branch<A, U>, f64)> + Clone {
        self.branches.iter().zip(self.policy.iter().copied())
    }
}

impl<A, U: Utility> TreeEvaluation<A, U> {
    pub(crate) fn labels(
        branches: &[Branch<A, U>],
        weights: &[f64],
        value: U,
    ) -> TrainingTargets<A, U>
    where
        A: Clone,
    {
        let policy = branches
            .iter()
            .zip(weights)
            .map(|(b, &p)| (b.action.clone(), p))
            .collect();
        TrainingTargets {
            policy,
            value: Some(value),
        }
    }

    /// The policy and its state value, including any charge at the root.
    pub fn targets(&self) -> TrainingTargets<A, U>
    where
        A: Clone,
    {
        Self::labels(&self.branches, &self.policy, self.value)
    }

    /// The root charge already present in the state value. Use it once
    /// when adjusting a recorded reward. Interior charges are part of Q.
    pub fn cost(&self) -> PolicyCost {
        self.cost
    }

    /// The state value under the selected distribution, including the cost.
    pub fn value(&self) -> U {
        self.value
    }

    /// Read the same policy and payoffs without allocating targets.
    /// Use `None` for the state value alone. Repeated actions get their
    /// joint probability and the conditional mean of the matching Qs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoVisits`] for a missing action or an ambiguous completion. See [`Self::estimate_matching`].
    pub fn estimate(&self, action: Option<A>) -> Result<ActionEstimate<U>, Error>
    where
        A: PartialEq,
    {
        match action {
            Some(action) => self.estimate_matching(|a| *a == action),
            None => Ok(ActionEstimate::bootstrap(self.value)),
        }
    }

    /// Read a physical action that may have several local labels.
    /// The probability uses the same normalization as sampling the targets.
    /// Each predicate call sees one slot, in proposal order.
    /// At zero probability use the visit mean, falling back to the
    /// common completion if every matching action is unvisited.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoVisits`] if no slot matches or if the matching slots have neither probability nor visits and disagree on Q.
    pub fn estimate_matching(
        &self,
        mut matches: impl FnMut(&A) -> bool,
    ) -> Result<ActionEstimate<U>, Error> {
        self.try_estimate_matching(|a| Ok::<_, Error>(matches(a)))?
            .ok_or(Error::NoVisits)
    }

    pub(crate) fn try_estimate_matching<E>(
        &self,
        mut matches: impl FnMut(&A) -> Result<bool, E>,
    ) -> Result<Option<ActionEstimate<U>>, E> {
        let Some((_, peak)) = crate::rng::weight_peak(self.policy.iter().copied()) else {
            return Ok(None);
        };
        let mut matched = Conditional::default();
        for (branch, p) in self.slots() {
            let slot = matches(&branch.action)?.then_some((branch.visits, branch.value));
            matched.add(p, peak, slot);
        }
        Ok(matched.estimate(self.value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{PriorUpdate, Rule, Selection};
    use crate::utility::GeneralSum;

    #[test]
    fn direct_projection_needs_no_second_column_before_the_guard() -> Result<(), Error> {
        let rule = BranchRule::Prior(PriorUpdate::new(1.5));
        let branches: Vec<_> = (0..257)
            .map(|i| Branch::new(i, f64::from(i) / 64.))
            .collect();
        let mut weights = vec![1.; branches.len()];
        weights[22] = 0.;
        let mut scratch = Vec::new();
        let (value, cost) =
            rule.price_with(0, &branches, &mut weights, &mut scratch, |mean, policy| {
                assert!(mean > 0.);
                assert_eq!(policy[22].to_bits(), 0);
                1.25
            })?;
        assert_eq!(value.to_bits(), 1.25_f64.to_bits());
        assert!(cost.is_zero());
        assert_eq!(scratch.capacity(), 0);
        Ok(())
    }

    #[test]
    fn retained_priors_preserve_every_bit_of_the_borrowed_projection() -> Result<(), Error> {
        use crate::root::PriorValue;
        let updates = [
            PriorUpdate::new(1.5),
            PriorUpdate::new(f64::MAX).with_max_kl(0.),
            PriorUpdate::new(1.5).with_value(PriorValue::Soft),
            PriorUpdate::reverse_kl(1.5),
            PriorUpdate::reverse_kl(f64::MAX),
            PriorUpdate::reverse_kl(0.),
            PriorUpdate::reverse_kl(0.5).with_max_kl(0.125),
        ];
        for n in [2, 7, 63, 64, 65, 129] {
            let values: Vec<_> = (0..n)
                .map(|i| if i % 2 == 1 { -753. } else { i as f64 })
                .collect();
            for last in [
                0.,
                -0.,
                f64::from(f32::from_bits(1)),
                f64::from(f32::MAX),
                f64::from_bits(1),
                f64::MAX,
            ] {
                for update in updates {
                    let mut priors = vec![1.; n];
                    *priors.last_mut().unwrap() = last;
                    let mut expected = vec![0.; n];
                    let rule = BranchRule::Prior(update);
                    let (value, cost) =
                        rule.write_values(0, &values, None, Some(&priors), &mut expected)?;
                    let branches = values
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| Branch::new(i, x))
                        .collect();
                    let buffer = priors.as_ptr();
                    let row = rule.evaluate_root(0, branches, Some(priors))?;
                    assert_eq!(row.policy.as_ptr(), buffer);
                    assert_eq!(row.value().to_bits(), value.to_bits());
                    assert_eq!(row.cost(), cost);
                    assert!(
                        row.slots()
                            .map(|(_, p)| p.to_bits())
                            .eq(expected.into_iter().map(f64::to_bits))
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn physical_actions_match_the_sampled_row_without_repeating_the_predicate() -> Result<(), Error>
    {
        let visits = BranchRule::from(Rule::Visits);
        let ten = visits.evaluate_root(0, vec![Branch::new('x', 1.); 10], None)?;
        assert_eq!(ten.estimate(Some('x'))?.probability, 1.);
        assert_eq!(ten.estimate(Some('y')), Err(Error::NoVisits));

        let branches =
            [('x', 1, 1.), ('x', 1, 3.), ('y', 7, 7.)].map(|(action, visits, value)| Branch {
                action,
                visits,
                value,
            });
        let root = visits.evaluate_root(0, branches.to_vec(), None)?;
        let targets = root.targets();
        for (action, q) in [('x', 2.), ('y', 7.)] {
            let mut calls = String::new();
            let e = root.estimate_matching(|&a| {
                calls.push(a);
                a == action
            })?;
            assert_eq!(calls, "xxy");
            assert_eq!(e.q, q);
            assert_eq!(
                Some(e.probability),
                targets.probability_of(Selection::Sample, |&a| a == action)
            );
            assert_eq!(root.estimate(Some(action))?, e);
        }
        let greedy = BranchRule::from(Rule::GREEDY).evaluate_root(0, branches.to_vec(), None)?;
        let zero = greedy.estimate(Some('x'))?;
        assert_eq!((zero.probability, zero.q), (0., 2.));
        assert_eq!(greedy.estimate_matching(|_| true)?.q, 7.);
        Ok(())
    }

    #[test]
    fn zero_mass_unvisited_actions_need_one_completion_in_every_coordinate() -> Result<(), Error> {
        let visits = BranchRule::from(Rule::Visits);
        let empty = |y| Branch {
            action: 'a',
            visits: 0,
            value: GeneralSum([2., y]),
        };
        for (x, y) in [(1., 9.), (9., 1.), (1., 1.)] {
            let branches = vec![Branch::new('b', GeneralSum([0., 0.])), empty(x), empty(y)];
            let root = visits.evaluate_root(0, branches, None)?;
            let result = root.estimate(Some('a'));
            if x == y {
                let a = result?;
                assert_eq!((a.probability, a.q), (0., empty(x).value));
            } else {
                assert_eq!(result, Err(Error::NoVisits));
            }
            assert_eq!(root.estimate_matching(|_| true)?.q, GeneralSum([0., 0.]));
        }
        Ok(())
    }

    #[test]
    fn a_full_expansion_and_retained_root_agree_on_all_coordinates() -> Result<(), Error> {
        let q = [
            GeneralSum([1., 4.]),
            GeneralSum([3., 4.]),
            GeneralSum([8., -1.]),
        ];
        let prior = [1., 2., 4.];
        for rule in [
            Rule::Argmax.into(),
            Rule::Visits.into(),
            Rule::Elite(2).into(),
            Rule::GREEDY.into(),
            Rule::Boltzmann(0.5).into(),
            BranchRule::Prior(PriorUpdate::new(0.4)),
        ] {
            for actor in 0..2 {
                let mut policy = [0.; 3];
                let (value, cost) =
                    rule.write_values(actor, &q, None, Some(&prior), &mut policy)?;
                let root = rule.evaluate_root(
                    actor,
                    q.into_iter()
                        .enumerate()
                        .map(|(i, v)| Branch::new(i, v))
                        .collect(),
                    Some(prior.to_vec()),
                )?;
                assert_eq!(value, root.value());
                assert_eq!(cost, root.cost());
                for (i, (_, p)) in root.slots().enumerate() {
                    let action = root.estimate(Some(i))?;
                    assert_eq!((action.q, p), (q[i], policy[i]));
                    assert_eq!(
                        Some(action.probability),
                        Selection::Sample.probability(policy.into_iter(), i)
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn prior_read_checks_the_complete_support_even_for_zero_mass() {
        let rule = BranchRule::Prior(PriorUpdate::new(1.));
        let slots = || vec![Branch::new('a', 1.), Branch::new('a', 3.)];
        assert_eq!(
            rule.evaluate_root(0, slots(), Some(vec![1.])),
            Err(Error::Dimensions)
        );
        assert_eq!(
            rule.evaluate_root(0, slots(), Some(vec![0., -1.])),
            Err(Error::InvalidRule)
        );
        assert_eq!(rule.evaluate_root(1, slots(), None), Err(Error::NoDecision));
        let mut invalid = slots();
        invalid[1].value = f64::NAN;
        assert_eq!(
            rule.evaluate_root(0, invalid, Some(vec![1., 0.])),
            Err(Error::NonFinite)
        );
    }
}
