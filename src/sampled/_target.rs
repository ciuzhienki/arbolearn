//! Borrow candidate labels while reading the policy of a sampled tree.
use super::{Move, Outcome};
use crate::root::{self, Target};

impl<A> Outcome<A> {
    pub(super) fn price(
        &self,
        rule: root::BranchRule,
        policy: &mut [f64],
        priors: Option<&[f64]>,
    ) -> Result<(f64, root::PolicyCost), root::Error> {
        rule.price_slots(
            0,
            (&self.policy, None),
            policy,
            |m| m.mean,
            |m| u64::from(m.visits),
            priors,
        )
    }

    pub(super) fn with_price(
        &self,
        rule: root::BranchRule,
        scratch: &mut Vec<f64>,
        publish: impl FnOnce(&[f64]),
    ) -> Result<(f64, root::PolicyCost), root::Error> {
        rule.with_slot_policy(
            (0, &self.policy, None),
            scratch,
            |m| m.mean,
            |m| u64::from(m.visits),
            self.policy.iter().map(|m| m.probability),
            |policy, value, cost| {
                publish(policy);
                (value, cost)
            },
        )
    }

    pub(super) fn recommendation(&self) -> Result<(usize, f64), root::Error> {
        let scores = self.policy.iter().enumerate().map(|(i, m)| {
            if m.mean.is_finite() {
                Ok((i, (m.visits, m.mean)))
            } else {
                Err(root::Error::NonFinite)
            }
        });
        let (slot, (_, mean)) = root::try_first_max(scores)?.ok_or(root::Error::NoDecision)?;
        Ok((slot, mean))
    }

    pub(super) fn empirical(&self) -> Result<f64, root::Error> {
        root::evaluate_slots(
            self.policy.iter().map(|m| (m.probability, m.mean)),
            std::iter::repeat(Some(true)),
        )
    }

    pub(super) fn labels(&self, target: Target) -> Result<root::TrainingTargets<A>, root::Error>
    where
        A: Clone,
    {
        let mut policy = Vec::with_capacity(self.policy.len());
        let (value, _) = self.visit_target(target, &mut Vec::new(), |m, p| {
            policy.push((m.action.clone(), p));
        })?;
        Ok(root::TrainingTargets {
            policy,
            value: Some(value),
        })
    }

    /// Read a sampled tree using the same target and query methods as
    /// [`crate::search::Outcome::evaluate_tree`]. Borrow the proposals
    /// in place. Repeated proposals remain separate in the policy and
    /// combine when querying the return of a physical action.
    ///
    /// # Errors
    ///
    /// As for [`Self::visit_target`].
    pub fn evaluate_target(
        &self,
        target: impl Into<Target>,
    ) -> Result<root::TreeEvaluation<&A, f64>, root::Error> {
        let target = target.into();
        fn branch<A>(m: &Move<A>) -> root::Branch<&A> {
            root::Branch {
                action: &m.action,
                value: m.mean,
                visits: u64::from(m.visits),
            }
        }
        if let Some(rule) = target.branch_rule() {
            let branches = self.policy.iter().map(branch).collect();
            let priors = rule
                .uses_priors()
                .then(|| self.policy.iter().map(|m| m.probability).collect());
            return rule.evaluate_root(0, branches, priors);
        }
        let mut branches = Vec::with_capacity(self.policy.len());
        let mut policy = Vec::with_capacity(self.policy.len());
        let (value, cost) = self.visit_target(target, &mut Vec::new(), |m, p| {
            branches.push(branch(m));
            policy.push(p);
        })?;
        Ok(root::TreeEvaluation::new(branches, policy, value, cost))
    }

    /// Visit each slot and its teaching probability in proposal order.
    /// Keep repeated proposals distinct. Return the observer's baseline
    /// and any charge already included in it. Improved targets use the
    /// empirical policy. A recommendation puts mass on one slot.
    ///
    /// Reuse `scratch` across decisions. No action labels are copied.
    ///
    /// # Errors
    ///
    /// Requires a nonempty decision with enough support for the rule.
    /// Parameter and payoff errors precede the first call to `read`.
    /// [`Target::Improved`] additionally checks the empirical probability
    /// mass. A recommendation uses only visits and payoffs.
    pub fn visit_target<'a>(
        &'a self,
        mode: Target,
        scratch: &mut Vec<f64>,
        mut read: impl FnMut(&'a Move<A>, f64),
    ) -> Result<(f64, root::PolicyCost), root::Error> {
        self.visit_target_weights(mode, scratch, false, |m, p, _| read(m, p))
    }

    // Compute the peak while the priced policy is still borrowed. A physical
    // action query can then project it without copying or repricing the row.
    pub(crate) fn visit_target_weights<'a>(
        &'a self,
        mode: Target,
        scratch: &mut Vec<f64>,
        project: bool,
        mut read: impl FnMut(&'a Move<A>, f64, f64),
    ) -> Result<(f64, root::PolicyCost), root::Error> {
        fn peak(project: bool, weights: impl Iterator<Item = f64>) -> f64 {
            // At this point all weights have passed the target's checks.
            if project {
                weights.fold(0., f64::max)
            } else {
                1.
            }
        }
        let free = root::PolicyCost::default();
        let rule: root::BranchRule = match mode {
            Target::Improved => {
                let value = self.empirical()?;
                let peak = peak(project, self.policy.iter().map(|m| m.probability));
                for slot in &self.policy {
                    read(slot, slot.probability, peak);
                }
                return Ok((value, free));
            }
            Target::Recommended => {
                let (best, mean) = self.recommendation()?;
                for (i, slot) in self.policy.iter().enumerate() {
                    read(slot, f64::from(i == best), 1.);
                }
                return Ok((mean, free));
            }
            Target::Weighted(rule) => rule.into(),
            Target::Prior(update) => update.into(),
        };
        self.with_price(rule, scratch, |weights| {
            let peak = peak(project, weights.iter().copied());
            for (slot, &weight) in self.policy.iter().zip(weights) {
                read(slot, weight, peak);
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{BranchRule, Error, PriorUpdate, PriorValue, Rule};

    #[test]
    fn wide_roots_reuse_policy_and_prior_storage_in_proposal_order() {
        let mut scratch = Vec::with_capacity(2 * 131);
        let storage = scratch.as_ptr();
        for n in [64, 131, 65, 17, 129] {
            let out = Outcome {
                policy: (0..n)
                    .map(|i| Move {
                        action: i % 3,
                        visits: 1 + (i % 5) as u32,
                        mean: (i % 7) as f64 - 2.,
                        probability: (i % 11) as f64,
                    })
                    .collect(),
                information_sets: 1,
                edges: n,
            };
            for rule in [
                BranchRule::from(Rule::Visits),
                PriorUpdate::new(0.7).into(),
                PriorUpdate::reverse_kl(1.4)
                    .with_max_kl(0.03)
                    .with_value(PriorValue::Soft)
                    .into(),
            ] {
                scratch.fill(f64::NAN);
                let expected = out.evaluate_target(rule).unwrap();
                let mut read = Vec::new();
                let priced = out
                    .visit_target(rule.into(), &mut scratch, |slot, p| {
                        read.push((slot.action, p));
                    })
                    .unwrap();
                assert_eq!(priced, (expected.value(), expected.cost()));
                assert!(expected.slots().map(|(b, p)| (*b.action, p)).eq(read));
                let mut policy = vec![f64::NAN; n];
                assert_eq!(out.write_targets_with_cost(rule, &mut policy), Ok(priced));
                assert!(expected.slots().map(|(_, p)| p).eq(policy));
                assert_eq!(scratch.as_ptr(), storage);
                if n == 64 {
                    assert!(scratch.is_empty());
                } else if n > 64 {
                    let rows = if matches!(rule, BranchRule::Prior(_)) {
                        2
                    } else {
                        1
                    };
                    assert_eq!(scratch.len(), rows * n);
                }
            }
        }
    }

    #[test]
    fn weighted_reports_ignore_invalid_priors_and_keep_repeated_slots_in_order() {
        for n in [3, 65, 257] {
            let out = Outcome {
                policy: (0..n)
                    .map(|i| Move {
                        action: i % 3,
                        visits: 1 + (i % 5) as u32,
                        mean: match i % 4 {
                            0 => -0.,
                            1 => 0.,
                            _ => -1.,
                        },
                        probability: f64::NAN,
                    })
                    .collect(),
                information_sets: 1,
                edges: n,
            };
            for rule in [Rule::Argmax, Rule::GREEDY, Rule::Elite(2), Rule::Visits] {
                let row = out.evaluate_target(rule).unwrap();
                let mut policy = vec![0.; n];
                let value = out.write_targets(rule, &mut policy).unwrap();
                assert_eq!(row.value().to_bits(), value.to_bits());
                assert_eq!(row.slots().len(), n);
                for ((branch, p), (m, q)) in row.slots().zip(out.policy.iter().zip(policy)) {
                    assert!(std::ptr::eq(branch.action, &m.action));
                    assert_eq!(branch.visits, u64::from(m.visits));
                    assert_eq!(branch.value.to_bits(), m.mean.to_bits());
                    assert_eq!(p.to_bits(), q.to_bits());
                }
            }
            assert_eq!(
                out.evaluate_target(PriorUpdate::new(1.)),
                Err(Error::InvalidRule)
            );
        }
    }

    #[test]
    fn sampled_readers_match_root_error_order_before_publishing() {
        let mut out = Outcome {
            policy: vec![Move {
                action: (),
                visits: 1,
                mean: f64::NAN,
                probability: 1.,
            }],
            information_sets: 1,
            edges: 1,
        };
        let check = |out: &Outcome<()>, rule: BranchRule, error| {
            assert_eq!(out.evaluate_target(rule), Err(error));
            assert_eq!(out.targets_with(rule), Err(error));
            let mut calls = 0;
            assert_eq!(
                out.visit_target(rule.into(), &mut Vec::new(), |_, _| calls += 1),
                Err(error)
            );
            assert_eq!(calls, 0);
            let n = out.policy.len();
            let mut policy = vec![42.; n + 1];
            assert_eq!(
                out.write_targets_with_cost(rule, &mut policy),
                Err(Error::Dimensions)
            );
            assert_eq!(
                out.write_targets_with_cost(rule, &mut policy[..n]),
                Err(error)
            );
            assert_eq!(policy, vec![42.; n + 1]);
        };
        let update = PriorUpdate::new(1.);
        check(
            &out,
            update.with_value(PriorValue::Transfer).into(),
            Error::InvalidRule,
        );
        check(&out, Rule::Boltzmann(-1.).into(), Error::NonFinite);
        check(&out, update.into(), Error::NonFinite);
        out.policy[0].probability = -1.;
        check(&out, update.into(), Error::InvalidRule);
        out.policy[0].probability = 0.;
        out.policy[0].mean = 1.;
        check(&out, update.into(), Error::NoDecision);
        out.policy.clear();
        check(&out, PriorUpdate::new(-1.).into(), Error::NoDecision);
    }

    #[test]
    fn empirical_value_matches_the_same_recording_as_a_dense_or_sparse_policy() {
        // The counts sum to 22. The rounded fractions sum to just below one, so a raw dot product falls below every payoff.
        let counts = [6, 15, 1];
        let q = [1., 1., 1_f64.next_up()];
        for p in [
            counts.map(|n| f64::from(n) / 22.),
            [0.5 + 2_f64.powi(-35), 0., 0.5],
        ] {
            let out = Outcome {
                policy: counts
                    .into_iter()
                    .zip(q)
                    .zip(p)
                    .map(|((visits, mean), probability)| Move {
                        action: mean,
                        visits,
                        mean,
                        probability,
                    })
                    .collect(),
                information_sets: 1,
                edges: 3,
            };
            let expected = root::evaluate_masked_policy(&p, &q, None).unwrap();
            assert_eq!(expected, 1.);
            let labels = out.training_targets();
            assert_eq!(labels.value, Some(expected));
            assert_eq!(labels.evaluate(|&payoff| payoff).unwrap(), expected);
            assert_eq!(out.empirical_value(), Some(expected));
            let tree = out.evaluate_target(Target::Improved).unwrap();
            assert_eq!(tree.value(), expected);
            assert!(tree.slots().map(|(_, probability)| probability).eq(p));
        }
    }

    #[test]
    fn a_bad_recording_cannot_publish_part_of_a_teacher() {
        let mut out = Outcome {
            policy: [0.5, 0.5]
                .map(|probability| Move {
                    action: 1,
                    visits: 1,
                    mean: 3.,
                    probability,
                })
                .to_vec(),
            information_sets: 1,
            edges: 2,
        };
        let mut scratch = Vec::new();
        for (weights, q, why) in [
            ([0.5, 0.4], 1., root::Error::NoDecision),
            ([0.5, 0.4], f64::NAN, root::Error::NoDecision),
            ([0.5, f64::NAN], 1., root::Error::NoDecision),
            ([0.5, 0.5], f64::INFINITY, root::Error::NonFinite),
            ([1., 0.], f64::INFINITY, root::Error::NonFinite),
        ] {
            out.policy[1].mean = q;
            for (slot, p) in out.policy.iter_mut().zip(weights) {
                slot.probability = p;
            }
            let mut calls = 0;
            assert_eq!(
                out.visit_target(Target::Improved, &mut scratch, |_, _| calls += 1),
                Err(why)
            );
            assert_eq!(out.evaluate_target(Target::Improved), Err(why));
            assert!(out.training_targets().policy.is_empty());
            assert_eq!(out.empirical_value(), None);
            if q.is_finite() {
                assert!(out.recommended_targets().is_some());
                assert!(out.targets_with(root::Rule::Visits).is_ok());
            } else {
                for target in [
                    Target::Recommended,
                    root::Rule::Visits.into(),
                    root::PriorUpdate::new(1.).into(),
                ] {
                    assert_eq!(
                        out.visit_target(target, &mut scratch, |_, _| calls += 1),
                        Err(root::Error::NonFinite)
                    );
                }
                assert!(out.recommended_targets().is_none());
            }
            assert_eq!(calls, 0);
        }
    }

    #[test]
    fn visit_rule_uses_the_counts_even_when_the_empirical_policy_is_rounded() {
        let policy = [f64::MAX, -f64::MAX, 5.].map(|mean| Move {
            action: (),
            visits: 1,
            mean,
            probability: 1. / 3.,
        });
        let out = Outcome {
            policy: policy.to_vec(),
            information_sets: 1,
            edges: 3,
        };
        let rule = root::Rule::Visits;
        let row = out.evaluate_target(rule).unwrap();
        assert_eq!(row.value(), 5. / 3.);
        assert_eq!(row.targets().value, out.targets_with(rule).unwrap().value);
        assert_eq!(row.estimate(Some(&())).unwrap().q, 5. / 3.);
        assert_eq!(
            Some(out.evaluate_target(Target::Improved).unwrap().value()),
            out.empirical_value()
        );
    }
}
