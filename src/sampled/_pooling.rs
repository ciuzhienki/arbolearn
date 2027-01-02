//! Pool repeated candidate statistics only when the caller knows their action semantics.

use super::{Outcome, Pooling};
use crate::root::Error;
use std::hash::Hash;

impl<A: Copy> Outcome<A> {
    /// Combine samples of the same action, using a key supplied by the domain. See [`Pooling`] for how this affects the recommendation and teaching distribution. Empirical probabilities are rebuilt from counts. The tree size and work counters are unchanged.
    ///
    /// As in [`crate::root::Branch::pooled_by`], combine only samples of the same decision with comparable return estimates. Keep distinct slots for latent samples that happen to give similar physical controls.
    ///
    /// # Errors
    ///
    /// Rejects zero visits, non-finite means, and visit counts that cannot be represented by the search.
    ///
    /// ```
    /// use arbolearn::sampled::{Move, Outcome, Pooling};
    /// use arbolearn::root::Rule;
    /// let report = Outcome {
    ///     policy: [('A', 10.), ('A', 0.), ('B', 6.)].map(|(action,mean)| Move {
    ///         action, mean, visits:1, probability:1./3.
    ///     }).to_vec(),
    ///     information_sets: 1, edges: 3,
    /// };
    /// let combined = report.pooled_by(Pooling::Merge, |a| a)?;
    /// assert_eq!(combined.best(), Some('A'));
    /// assert_eq!(combined.targets_with(Rule::GREEDY)?.policy, [('A',0.),('B',1.)]);
    /// # Ok::<(),arbolearn::root::Error>(())
    /// ```
    pub fn pooled_by<K: Eq + Hash>(
        mut self,
        mode: Pooling,
        mut key: impl FnMut(A) -> K,
    ) -> Result<Self, Error> {
        mode.apply(
            &mut self.policy,
            u64::from(u32::MAX),
            |m| key(m.action),
            |m| (u64::from(m.visits), m.mean),
            |m, visits, mean, total| {
                // The total and every visit count fit in u32 after validation.
                m.visits = visits as u32;
                m.mean = mean;
                m.probability = visits as f64 / total as f64;
            },
        )?;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{Branch, BranchSamples, Rule};
    use crate::sampled::Move;

    fn report(data: &[(char, f64, u32)]) -> Outcome<(char, usize)> {
        Outcome {
            policy: data
                .iter()
                .enumerate()
                .map(|(i, &(a, mean, visits))| Move {
                    action: (a, i),
                    mean,
                    visits,
                    probability: f64::NAN,
                })
                .collect(),
            information_sets: 11,
            edges: 13,
        }
    }

    #[test]
    fn action_statistics_and_proposal_multiplicity_are_different_choices() {
        let raw = report(&[('B', 6., 5), ('A', 10., 4), ('A', 0., 4)]);
        let separate = raw.clone().pooled_by(Pooling::ShareMeans, |x| x.0).unwrap();
        let merged = raw.pooled_by(Pooling::Merge, |x| x.0).unwrap();
        assert_eq!(separate.best(), Some(('B', 0)));
        assert_eq!(merged.best(), Some(('A', 1)));
        assert_eq!((merged.information_sets, merged.edges), (11, 13));
        assert_eq!(
            merged.training_targets().policy,
            [(('B', 0), 5. / 13.), (('A', 1), 8. / 13.)]
        );
        assert_eq!(separate.targets_with(Rule::GREEDY).unwrap().value, Some(6.));
        assert_eq!(separate.policy[2].action, ('A', 2));
        assert_eq!(separate.policy[2].mean, 5.);
        assert_eq!(merged.policy[1].mean, 5.);
        assert_eq!(merged.targets_with(Rule::Elite(3)), Err(Error::InvalidRule));
        let soft = |out: &Outcome<_>| out.targets_with(Rule::Boltzmann(1.)).unwrap().policy[0].1;
        assert!(soft(&merged) > soft(&separate));
        let uneven = report(&[('A', 10., 2), ('A', 0., 3)]);
        assert_eq!(
            uneven.pooled_by(Pooling::Merge, |x| x.0).unwrap().policy[0].mean,
            4.
        );
    }

    #[test]
    fn pooling_matches_a_discrete_root_in_every_order_of_cancelling_proposals() {
        let large = 2_f64.powi(54);
        let mut values = [large, 1., -large];
        let a = Branch::from_returns(('A', 0), &values).unwrap();
        let b = Branch::from_returns(('B', 2), &[0.25; 3]).unwrap();
        assert_eq!(a.value, 1. / 3.);
        for _ in 0..2 {
            for _ in 0..3 {
                let [x, y, z] = values;
                let raw = report(&[('A', x, 1), ('A', y, 1), ('B', 0.25, 3), ('A', z, 1)]);
                let merged = raw.clone().pooled_by(Pooling::Merge, |x| x.0).unwrap();
                assert_eq!(merged.best(), Some(a.action));
                assert_eq!(merged.policy[0].mean, a.value);
                for rule in [
                    Rule::Visits,
                    Rule::Argmax,
                    Rule::GREEDY,
                    Rule::Boltzmann(1.),
                ] {
                    assert_eq!(merged.targets_with(rule), rule.targets(0, [a, b]));
                }
                let shared = raw.pooled_by(Pooling::ShareMeans, |x| x.0).unwrap();
                assert_eq!(shared.best_mean_slot(), Some(0));
                assert_eq!(
                    shared.targets_with(Rule::GREEDY).unwrap().value,
                    Some(a.value)
                );
                values.rotate_left(1);
            }
            values.reverse();
        }
    }

    #[test]
    fn interleaved_counts_match_streams_without_expanding_visits() {
        let tiny = f64::from_bits(1);
        let n = (u32::MAX - 9) / 2;
        let raw = report(&[
            ('A', f64::MAX, n),
            ('A', 1., 3),
            ('B', tiny, 1),
            ('C', 0.1, 3),
            ('A', -f64::MAX, n),
            ('B', 2. * tiny, 2),
        ]);
        let reference = [('A', 0), ('B', 2), ('C', 3)].map(|action| {
            let mut samples = BranchSamples::new();
            for m in raw.policy.iter().filter(|m| m.action.0 == action.0) {
                samples.observe_n(m.mean, u64::from(m.visits)).unwrap();
            }
            samples.branch(action).unwrap()
        });
        assert_eq!(reference[0].value, 3. / f64::from(u32::MAX - 6));
        assert_eq!(reference[1].value, 2. * tiny);
        for mode in [Pooling::Merge, Pooling::ShareMeans] {
            let mut keys = Vec::new();
            let pooled = raw
                .clone()
                .pooled_by(mode, |m| {
                    keys.push(m);
                    m.0
                })
                .unwrap();
            assert!(keys.into_iter().eq(raw.policy.iter().map(|m| m.action)));
            let expected = match mode {
                Pooling::Merge => reference.to_vec(),
                Pooling::ShareMeans => raw
                    .policy
                    .iter()
                    .map(|m| Branch {
                        action: m.action,
                        visits: u64::from(m.visits),
                        value: reference
                            .iter()
                            .find(|b| b.action.0 == m.action.0)
                            .unwrap()
                            .value,
                    })
                    .collect(),
            };
            let branches = raw
                .policy
                .iter()
                .map(|m| Branch {
                    action: m.action,
                    value: m.mean,
                    visits: u64::from(m.visits),
                })
                .collect();
            assert_eq!(
                Branch::pooled_by(branches, mode, |a| a.0).unwrap(),
                expected
            );
            assert_eq!(pooled.policy.len(), expected.len());
            for (m, b) in pooled.policy.iter().zip(expected) {
                assert_eq!((m.action, u64::from(m.visits)), (b.action, b.visits));
                assert_eq!(m.mean.to_bits(), b.value.to_bits());
                assert_eq!(m.probability, f64::from(m.visits) / f64::from(u32::MAX));
            }
        }
    }

    #[test]
    fn stable_extremes_and_malformed_statistics() {
        let pool = |data: &[_]| report(data).pooled_by(Pooling::Merge, |x| x.0);
        assert!(pool(&[]).unwrap().policy.is_empty());
        assert_eq!(
            pool(&[('A', f64::MAX, 2), ('A', -f64::MAX, 2)])
                .unwrap()
                .policy[0]
                .mean,
            0.
        );
        assert_eq!(
            pool(&[('A', f64::MAX, 2), ('A', f64::MAX, 2)])
                .unwrap()
                .policy[0]
                .mean,
            f64::MAX
        );
        assert_eq!(pool(&[('A', 0., 0)]), Err(Error::NoVisits));
        assert_eq!(pool(&[('A', f64::NAN, 1)]), Err(Error::NonFinite));
        assert_eq!(
            pool(&[('A', 0., u32::MAX), ('B', 0., 1)]),
            Err(Error::Dimensions)
        );
    }
}
