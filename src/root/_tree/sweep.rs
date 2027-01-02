//! A complete score row is one level of a tree with one visit per slot.
//! Keep selector weights, critic payoffs and the actor's cost together.

use crate::root::{self, BranchRule, Error, Player, PolicyCost, Utility};

impl BranchRule {
    /// Choose from `scores` and evaluate the same distribution using
    /// `critic`, or the original scores if no critic is supplied. Both
    /// arrays use legal action order and the same player coordinates.
    /// Each action has one visit. A prior update uses uniform weights
    /// when `priors` is absent. Other rules ignore the prior weights.
    ///
    /// Return the policy value for all players and the cost already
    /// included in that value. Only a regularized update charges a cost.
    ///
    /// ```
    /// use arbolearn::root::{BranchRule, Rule};
    /// use arbolearn::utility::GeneralSum;
    /// let q = [GeneralSum([2., 1.]), GeneralSum([0., 4.])];
    /// let critic = [GeneralSum([5., 0.]), GeneralSum([1., -2.])];
    /// let mut p = [0.; 2];
    /// let (v, cost) = BranchRule::from(Rule::Argmax)
    ///     .write_values(1, &q, Some(&critic), None, &mut p)?;
    /// assert_eq!((p, v), ([0., 1.], critic[1]));
    /// assert!(cost.is_zero());
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires matching lengths, a valid player and rule, and finite
    /// scores and payoffs on every action, even those assigned zero
    /// mass. A prior update needs finite nonnegative weights with
    /// positive total mass. Discard the policy on error.
    pub fn write_values<U: Utility>(
        self,
        player: Player,
        scores: &[U],
        critic: Option<&[U]>,
        priors: Option<&[f64]>,
        policy: &mut [f64],
    ) -> Result<(U, PolicyCost), Error> {
        self.price_slots(player, (scores, critic), policy, |v| *v, |_| 1, priors)
    }

    /// As [`Self::write_values`] for one visit per labeled action. Pair the selector and optional critic by slot. Callers must supply identical slot order. Labels stay borrowed and need no equality check. Repeated proposals keep separate probabilities.
    ///
    /// # Errors
    ///
    /// As [`Self::write_values`]. A weighted rule validates before writing. Discard the output on failure of a prior update.
    pub fn write_sweep<A, U: Utility>(
        self,
        player: Player,
        scores: &[(A, U)],
        critic: Option<&[(A, U)]>,
        priors: Option<&[f64]>,
        policy: &mut [f64],
    ) -> Result<(U, PolicyCost), Error> {
        self.price_slots(player, (scores, critic), policy, |(_, q)| *q, |_| 1, priors)
    }

    // Move the labels once. Owned one-step, counted and prior-based
    // targets all use the same selector, critic and charge as score rows.
    pub(in crate::root) fn branch_labels<A, U: Utility>(
        self,
        player: Player,
        branches: impl IntoIterator<Item = root::Branch<A, U>>,
        priors: Option<&[f64]>,
    ) -> Result<root::TrainingTargets<A, U>, Error> {
        if player >= U::PLAYERS {
            return Err(Error::NoDecision);
        }
        let slots: Vec<_> = branches.into_iter().collect();
        root::with_policy(slots.len(), |policy| {
            let (value, _) = self.price_slots(
                player,
                (&slots, None),
                policy,
                |b| b.value,
                |b| b.visits,
                priors,
            )?;
            Ok(root::TrainingTargets {
                policy: slots
                    .into_iter()
                    .zip(policy.iter().copied())
                    .map(|(b, p)| (b.action, p))
                    .collect(),
                value: Some(value),
            })
        })
    }

    // A retained tree, sampled proposals and a one-visit sweep can all
    // supply priors in slot order. A lazy iterator also accepts a
    // separate action column. Keep up to 64 slots on the stack. Wide
    // decisions reuse one allocation for the policy and optional prior.
    #[cfg(any(feature = "rl", feature = "search", test))]
    pub(crate) fn with_slot_policy<B, U: Utility, T>(
        self,
        (player, slots, critic): (Player, &[B], Option<&[B]>),
        scratch: &mut Vec<f64>,
        value: impl Fn(&B) -> U,
        visits: impl Fn(&B) -> u64,
        priors: impl ExactSizeIterator<Item = f64>,
        read: impl FnOnce(&[f64], U, PolicyCost) -> T,
    ) -> Result<T, Error> {
        let price = |policy: &mut [f64], priors: Option<&[f64]>| {
            let (estimate, cost) =
                self.price_slots(player, (slots, critic), policy, value, visits, priors)?;
            // A charge can fail after computing the policy. Never expose
            // a partial target or invoke the caller on such a failure.
            Ok(read(policy, estimate, cost))
        };
        let n = slots.len();
        if !self.uses_priors() {
            return root::_scores::with_policy_in(n, scratch, |policy| price(policy, None));
        }
        // Match evaluate_root's order for an empty decision, invalid
        // charges and malformed data. Weighted rules check payoffs first.
        self.validate_for::<U>(n)?;
        if priors.len() != n {
            return Err(Error::Dimensions);
        }
        let len = n.checked_mul(2).ok_or(Error::Dimensions)?;
        root::_scores::with_scratch::<128, _>(len, scratch, |rows| {
            let (policy, weights) = rows.split_at_mut(n);
            for (w, p) in weights.iter_mut().zip(priors) {
                *w = p;
            }
            price(policy, Some(weights))
        })
    }

    // All layouts use the same selector, optional critic and cost.
    pub(crate) fn price_slots<B, U: Utility>(
        self,
        player: Player,
        (slots, critic): (&[B], Option<&[B]>),
        policy: &mut [f64],
        value: impl Fn(&B) -> U,
        visits: impl Fn(&B) -> u64,
        priors: Option<&[f64]>,
    ) -> Result<(U, PolicyCost), Error> {
        let n = slots.len();
        if player >= U::PLAYERS {
            return Err(Error::NoDecision);
        }
        if policy.len() != n
            || priors.is_some_and(|p| p.len() != n)
            || critic.is_some_and(|q| q.len() != n)
        {
            return Err(Error::Dimensions);
        }
        if let Some(payoffs) = critic
            && !payoffs.iter().all(|b| root::finite(value(b)))
        {
            return Err(Error::NonFinite);
        }
        match self {
            Self::Weighted(rule) => rule
                .write_slots(player, slots, critic, policy, value, visits)
                .map(|v| (v, PolicyCost::default())),
            Self::Prior(update) => {
                let mut read = |weights: &[f64]| {
                    update.project(
                        player,
                        slots.iter().map(&value),
                        critic.unwrap_or(slots).iter().map(&value),
                        weights,
                        policy,
                    )
                };
                match priors {
                    Some(weights) => read(weights),
                    None => root::with_policy(n, |weights| {
                        weights.fill(1.);
                        read(weights)
                    }),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{Branch, PriorUpdate, PriorValue, Rule};
    use crate::utility::GeneralSum;

    #[test]
    fn selector_scores_and_priors_are_independent_inputs() {
        for (rule, scores, priors) in [
            (BranchRule::from(Rule::Visits), false, false),
            (Rule::EpsilonGreedy(1.).into(), false, false),
            (Rule::Argmax.into(), true, false),
            (PriorUpdate::new(0.).into(), false, true),
            (PriorUpdate::new(1.).with_max_kl(0.).into(), false, true),
            (PriorUpdate::new(1.).into(), true, true),
        ] {
            assert_eq!((rule.uses_scores(), rule.uses_priors()), (scores, priors));
        }
    }

    #[test]
    fn a_sweep_is_a_ranked_branch_for_each_legal_action() {
        let scores = [
            GeneralSum([4., 2.]),
            GeneralSum([6., 3.]),
            GeneralSum([-5., 3.]),
        ];
        let critic = [
            GeneralSum([7., 6.]),
            GeneralSum([-1., 1.]),
            GeneralSum([3., -4.]),
        ];
        let branches = critic.map(|x| Branch::new((), x));
        let priors = [3., 1., 2.];
        let updates = [
            PriorUpdate::new(1.5).with_value(PriorValue::Soft),
            PriorUpdate::reverse_kl(2.)
                .with_max_kl(0.04)
                .with_value(PriorValue::Transfer),
        ];
        for player in [0, 1] {
            let ranks = scores.map(|q| q.of(player));
            for prior in [Some(priors.as_slice()), None] {
                for rule in [
                    Rule::Visits.into(),
                    Rule::Argmax.into(),
                    Rule::GREEDY.into(),
                    Rule::EpsilonGreedy(0.25).into(),
                    Rule::Elite(2).into(),
                    Rule::Boltzmann(0.75).into(),
                    BranchRule::from(updates[0]),
                    updates[1].into(),
                ] {
                    let mut p = [0.; 3];
                    let (value, price) = rule
                        .write_values(player, &scores, Some(&critic), prior, &mut p)
                        .unwrap();
                    let mut control = [0.; 3];
                    let expected = rule
                        .write_ranked(player, &branches, &ranks, prior, &mut control)
                        .unwrap();
                    assert_eq!((p, value, price), (control, expected.0, expected.1));
                    let slots = [0, 1, 2].map(|i| (i, scores[i]));
                    let payoffs = [0, 1, 2].map(|i| (i, critic[i]));
                    let ranked = rule
                        .write_sweep(player, &slots, Some(&payoffs), prior, &mut control)
                        .unwrap();
                    assert_eq!((control, ranked), (p, (value, price)));
                    rule.with_slot_policy(
                        (player, &slots, Some(&payoffs)),
                        &mut Vec::new(),
                        |&(_, v)| v,
                        |_| 1,
                        slots.iter().map(|&(i, _)| {
                            assert!(matches!(rule, BranchRule::Prior(_)));
                            prior.map_or(1., |weights| weights[i])
                        }),
                        |policy, v, cost| {
                            assert_eq!(policy, p);
                            assert_eq!((v, cost), (value, price));
                        },
                    )
                    .unwrap();
                    let (_, cost) = rule
                        .write_values(player, &scores, None, prior, &mut control)
                        .unwrap();
                    assert_eq!((control, cost), (p, price));
                    assert_eq!(price.is_zero(), matches!(rule, BranchRule::Weighted(_)));
                }
            }
        }
    }

    #[test]
    fn one_visit_per_branch_divides_after_cancellation() {
        let mut p = [0.; 3];
        let row = [f64::MAX, -f64::MAX, 5.];
        let rule = BranchRule::from(Rule::Visits);
        for (scores, critic) in [(&row, None), (&[0.; 3], Some(row.as_slice()))] {
            let (v, cost) = rule.write_values(0, scores, critic, None, &mut p).unwrap();
            assert_eq!(p, [1. / 3.; 3]);
            assert_eq!(v, 5. / 3.);
            assert!(cost.is_zero());
        }
    }

    #[test]
    fn shapes_and_player_precede_a_nonfinite_critic_in_every_layout() {
        for rule in [BranchRule::from(Rule::Argmax), PriorUpdate::new(1.).into()] {
            for (player, width, error) in [(1, 1, Error::NoDecision), (0, 0, Error::Dimensions)] {
                let policy = &mut [1.][..width];
                let arms = [Branch::new(0, f64::NAN)];
                assert_eq!(
                    rule.write_ranked(player, &arms, &[0.], None, policy),
                    Err(error)
                );
                assert_eq!(
                    rule.write_values(player, &[0.], Some(&[f64::NAN]), None, policy),
                    Err(error)
                );
                assert_eq!(
                    rule.write_sweep(player, &[(0, 0.)], Some(&[(0, f64::NAN)]), None, policy),
                    Err(error)
                );
            }
        }
    }

    #[test]
    fn bad_shapes_players_rules_and_even_unselected_payoffs_are_errors() {
        let row = [0., 1.];
        let mut p = [0.; 2];
        for rule in [BranchRule::from(Rule::Argmax), PriorUpdate::new(2.).into()] {
            for (player, scores, critic, prior, err) in [
                (0, &row, Some(&row[..1]), None, Error::Dimensions),
                (0, &row, None, Some(&row[1..]), Error::Dimensions),
                (1, &row, None, None, Error::NoDecision),
                (
                    0,
                    &row,
                    Some([f64::NAN, 0.].as_slice()),
                    Some(row.as_slice()),
                    Error::NonFinite,
                ),
                (
                    0,
                    &[f64::NEG_INFINITY, 2.],
                    None,
                    Some(row.as_slice()),
                    Error::NonFinite,
                ),
            ] {
                assert_eq!(
                    rule.write_values(player, scores, critic, prior, &mut p),
                    Err(err)
                );
            }
            assert_eq!(
                rule.write_values(0, &row, None, None, &mut p[..1]),
                Err(Error::Dimensions)
            );
        }
        for rule in [
            BranchRule::from(Rule::Elite(3)),
            Rule::Boltzmann(0.).into(),
            PriorUpdate::new(-1.).into(),
            PriorUpdate::new(1.).with_value(PriorValue::Transfer).into(),
        ] {
            assert_eq!(
                rule.write_values(0, &row, None, None, &mut p),
                Err(Error::InvalidRule)
            );
        }
    }
}
