//! Owned and borrowed one-step training labels.
use super::*;

impl<A, U: Utility> Scores<A, U> {
    /// Weight scores as one visit per action. [`Rule::Visits`] and the reference for a prior update are uniform.
    pub fn targets_with(
        &self,
        rule: impl Into<root::BranchRule>,
    ) -> Result<TrainingTargets<A, U>, root::Error>
    where
        A: Clone,
    {
        root::with_policy(self.values.len(), |p| {
            let (value, _) = rule
                .into()
                .write_sweep(self.player, &self.values, None, None, p)?;
            let policy = self
                .values
                .iter()
                .map(|(a, _)| a.clone())
                .zip(p.iter().copied())
                .collect();
            Ok(TrainingTargets {
                policy,
                value: Some(value),
            })
        })
    }

    /// Move action labels into the target without cloning them.
    pub fn into_targets(
        self,
        rule: impl Into<root::BranchRule>,
    ) -> Result<TrainingTargets<A, U>, root::Error> {
        self.into_targets_in(rule.into(), &mut Vec::new())
    }

    pub(super) fn into_targets_in(
        self,
        rule: root::BranchRule,
        overflow: &mut Vec<f64>,
    ) -> Result<TrainingTargets<A, U>, root::Error> {
        self.labels(overflow, |row, p| {
            rule.write_sweep(row.player, &row.values, None, None, p)
        })
        .map(|(targets, _)| targets)
    }

    // The sweep fills every slot before the action labels move. Wide rows share only the temporary probabilities across the batch.
    pub(super) fn labels(
        self,
        overflow: &mut Vec<f64>,
        sweep: impl FnOnce(&Self, &mut [f64]) -> Result<(U, root::PolicyCost), root::Error>,
    ) -> Result<(TrainingTargets<A, U>, root::PolicyCost), root::Error> {
        root::with_policy_in(self.values.len(), overflow, |p| {
            let (value, cost) = sweep(&self, p)?;
            let policy = self
                .values
                .into_iter()
                .map(|(a, _)| a)
                .zip(p.iter().copied())
                .collect();
            let targets = TrainingTargets {
                policy,
                value: Some(value),
            };
            Ok((targets, cost))
        })
    }
}

// Construction already checked the row's weighting rule. Only the uniform exploration component adds a requirement for sampled play.
fn preflight<A, U, E>(
    targets: &[TrainingTargets<A, U>],
    rule: root::BranchRule,
    selection: Selection,
) -> Result<(), ValueError<E>> {
    if selection == Selection::Sample
        && let root::BranchRule::Weighted(rule @ Rule::EpsilonGreedy(e)) = rule
        && e > 0.
        && let Some(widest) = targets.iter().map(|row| row.policy.len()).max()
    {
        rule.validate_sampling(widest).map_err(ValueError::Target)?;
    }
    Ok(())
}

pub(super) fn choose<A: Clone, U, E>(
    labels: PolicyBatch<TrainingTargets<A, U>>,
    rule: root::BranchRule,
    selection: Selection,
    rng: &mut Rng,
) -> Result<crate::rl::PricedDecision<A, TrainingTargets<A, U>>, ValueError<E>> {
    let (info, cost) = labels
        .into_rows()
        .next()
        .ok_or(ValueError::Target(root::Error::NoDecision))?;
    preflight(std::slice::from_ref(&info), rule, selection)?;
    draw(info, selection, rng).map(|decision| (decision, cost))
}

fn draw<A: Clone, U, E>(
    info: TrainingTargets<A, U>,
    selection: Selection,
    rng: &mut Rng,
) -> Result<Choice<A, U>, ValueError<E>> {
    let action = info
        .select(selection, rng)
        .ok_or(ValueError::Target(root::Error::NoDecision))?
        .clone();
    Ok(Decision { action, info })
}

pub(super) fn choose_batch<O, A: Clone, U, E>(
    targets: PolicyBatch<TrainingTargets<A, U>>,
    rule: root::BranchRule,
    selection: Selection,
    inputs: &mut [BatchInput<O>],
) -> Result<PolicyBatch<Choice<A, U>>, ValueError<E>> {
    preflight(targets.estimates(), rule, selection)?;
    targets.try_map(|i, info, _| {
        let input = inputs
            .get_mut(i)
            .ok_or(ValueError::Target(root::Error::Dimensions))?;
        draw(info, selection, input.parts().1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{BranchRule, PriorUpdate, PriorValue};

    #[test]
    fn owned_and_borrowed_rows_overwrite_only_their_temporary_probabilities() {
        let mut scratch = Vec::new();
        let mut high = 0;
        for width in [1, 64, 65, 129, 64, 65, 128, 1] {
            let row = Scores {
                player: 0,
                values: (0..width).map(|i| (i, (i % 7) as f64)).collect(),
            };
            for rule in [
                BranchRule::from(Rule::Argmax),
                Rule::Visits.into(),
                Rule::Boltzmann(0.5).into(),
                PriorUpdate::new(0.3).into(),
            ] {
                let expected = row.targets_with(rule).unwrap();
                assert_eq!(row.clone().into_targets(rule).unwrap(), expected);
                scratch.fill(f64::NAN);
                let capacity = scratch.capacity();
                let buffer = scratch.as_ptr();
                let labels = row.clone().into_targets_in(rule, &mut scratch).unwrap();
                assert_eq!(labels, expected);
                if width <= 64 || width <= high {
                    assert_eq!(scratch.capacity(), capacity);
                    assert_eq!(scratch.as_ptr(), buffer);
                } else {
                    assert!(scratch.capacity() >= width);
                }
                high = high.max(width);
            }
        }
    }

    #[test]
    fn mixed_widths_keep_borrowed_actions_zero_priors_and_selector_charges() {
        let names: Vec<_> = (0..129).map(|i| i.to_string()).collect();
        let mut selector = QTable::default();
        let mut critic = QTable::default();
        for (i, name) in names.iter().enumerate() {
            selector.set((), name.as_str(), (i % 7) as f64).unwrap();
            critic.set((), name.as_str(), -(i as f64)).unwrap();
        }
        let inputs = [1, 64, 129, 2, 65, 127, 64].map(|n| {
            let actions: Vec<_> = names[..n].iter().rev().map(String::as_str).collect();
            Discrete::new((), actions)
        });
        let obs = inputs.each_ref();
        let mut greedy = ValuePolicy::new(&selector, Rule::Argmax);
        let targets = greedy.targets(&obs).unwrap();
        for (row, input) in targets.iter().zip(&inputs) {
            assert_eq!(*row, selector.targets_with(input, Rule::Argmax).unwrap());
        }
        let update = PriorUpdate::new(0.5).with_value(PriorValue::Soft);
        let weight = |_: &Discrete<(), &str>, a: &&str| f64::from(*a != "2");
        let mut actor = ValuePolicy::new(&selector, ActionPrior::new(update, weight));
        let mut pair = actor.with_critic(&critic);
        let labels = actor.targets_with_costs(&obs).unwrap();
        let backed = pair.targets_with_costs(&obs).unwrap();
        assert_eq!(labels.len(), obs.len());
        assert_eq!(backed.len(), obs.len());
        for ((input, (row, cost)), (label, fee)) in obs
            .into_iter()
            .zip(labels.into_rows())
            .zip(backed.into_rows())
        {
            let priors: Vec<_> = input.actions.iter().map(|a| weight(input, a)).collect();
            let mut policy = vec![f64::NAN; priors.len()];
            let q = selector.values(input);
            let v = critic.values(input);
            let expected = update
                .write_priced_targets(&q, &v, &priors, &mut policy)
                .unwrap();
            assert_eq!((label.value.unwrap(), fee), expected);
            assert_eq!(cost, fee);
            assert_eq!(cost.is_zero(), q.len() == 1);
            assert_eq!(row.policy, label.policy);
            let expected: Vec<_> = input.actions.iter().copied().zip(policy).collect();
            assert_eq!(row.policy, expected);
            assert_eq!(row, selector.targets_with(input, actor.rule).unwrap());
        }
    }

    #[test]
    fn a_later_invalid_critic_precedes_a_selector_error_even_outside_prior_support() {
        let source = |bad| {
            move |observations: &[&bool]| {
                Ok::<_, ()>(
                    observations
                        .iter()
                        .map(|&&row| Scores {
                            player: 0,
                            values: vec![(0_u8, 1.), (1, if row == bad { f64::NAN } else { 2. })],
                        })
                        .collect::<Vec<_>>(),
                )
            }
        };
        let rule = ActionPrior::new(PriorUpdate::new(1.), |_: &bool, a: &u8| f64::from(*a == 0));
        let mut actor = ValuePolicy::new(source(false), rule);
        let error = ValueError::Target(root::Error::NonFinite);
        assert_eq!(actor.targets(&[&false, &true]), Err(error));
        let mut pair = actor.with_critic(source(true));
        assert_eq!(
            pair.targets(&[&false, &true]),
            Err(DoubleError::Critic(error))
        );
        assert_eq!(pair.targets(&[&false]), Err(DoubleError::Selector(error)));
    }

    #[test]
    fn validate_exploration_for_the_whole_batch_before_drawing() {
        let mut q = QTable::default();
        q.set(0, 'a', 1.).unwrap();
        q.set(0, 'b', 2.).unwrap();
        let one = Discrete::new(0, ['a']);
        let two = Discrete::new(0, ['a', 'b']);
        let mut inputs = BatchInput::for_reanalysis([(14, &one), (15, &two)]);
        let rule = Rule::EpsilonGreedy(f64::from_bits(1));
        let mut single = ValuePolicy::new(&q, rule);
        let mut double = single.with_critic(&q);
        let mut rng = Rng::new(19);
        let error = ValueError::Target(root::Error::InvalidRule);
        assert_eq!(single.act(&two, &mut rng), Err(error));
        assert_eq!(single.act_batch(&mut inputs), Err(error));
        assert_eq!(
            double.act(&two, &mut rng),
            Err(DoubleError::Selector(error))
        );
        assert_eq!(
            double.act_batch(&mut inputs),
            Err(DoubleError::Selector(error))
        );
        assert_eq!(rng, Rng::new(19));
        for (row, seed) in inputs.iter_mut().zip([14, 15]) {
            assert_eq!(*row.parts().1, Rng::new(seed));
        }
        assert_eq!(
            single.targets(&[&two]).unwrap(),
            double.targets(&[&two]).unwrap()
        );
        assert_eq!(single.act(&one, &mut rng).unwrap().action, 'a');
        assert_eq!(
            single
                .with_selection(Selection::Mode)
                .act(&two, &mut rng)
                .unwrap()
                .action,
            'b'
        );
        assert_eq!(
            double
                .with_selection(Selection::Mode)
                .act_batch(&mut inputs)
                .unwrap()[1]
                .action,
            'b'
        );
    }
}
