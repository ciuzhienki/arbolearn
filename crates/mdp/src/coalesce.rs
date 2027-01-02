//! Remove redundant chance outcomes from a risk-neutral search model.

use super::{Arc, Branch, Mdp, Row};
use arbolearn_numerics::binary::{
    average::conditional_mean as exact_conditional_mean, dot as exact_dot,
};

impl Mdp {
    /// Merge the outcomes of each action by successor. All terminal successors of an action are equivalent for expected returns and use the first terminal ID reached by that action.
    ///
    /// Each group receives its total probability and conditional mean reward and discount. Each mean uses the stored probabilities and rounds once after division. In exact arithmetic this preserves
    /// [`Self::action_value`] for every continuation. Rounding group probabilities, means, and later backups can still change close decisions. A single group needs no chance afterstate in a finite search.
    /// The shorter tree may change search trajectories and depth limits.
    ///
    /// Keep the original for simulation, payoff distributions, terminal identities and risk-sensitive objectives. Unchanged states share their action storage. Work is linear in the state and slot counts and the number of stored outcomes.
    ///
    /// ```
    /// use arbolearn_mdp::{Mdp,Branch};
    /// let toss=Mdp::new(0,vec![
    ///     vec![vec![Branch::new(0.75,1,0.),Branch::new(0.25,2,4.)]],
    ///     vec![vec![]],vec![vec![]],
    /// ])?;
    /// let reduced=toss.coalesced();
    /// assert_eq!(reduced.outcomes(0,0),Some([Branch::new(1.,1,1.)].as_slice()));
    /// # Ok::<(),arbolearn_mdp::Error>(())
    /// ```
    pub fn coalesced(&self) -> Self {
        let mut heads = Vec::new();
        let mut links = Vec::new();
        let mut rows = Vec::with_capacity(self.states());
        for source in self.rows.iter() {
            rows.push(Row {
                legal: source.legal.clone(),
                actions: coalesce_row(&self.rows, source, &mut heads, &mut links),
            });
        }
        Self {
            rows: rows.into(),
            width: self.width,
            start: self.start,
        }
    }
}

// Legal slots are validated and strictly increasing, even in a restricted model. Delay copying until a merge, then copy only unchanged slices.
#[allow(clippy::indexing_slicing)]
fn coalesce_row(
    states: &[Row],
    row: &Row,
    heads: &mut Vec<usize>,
    links: &mut Vec<usize>,
) -> Arc<[Vec<Branch>]> {
    let mut actions = Vec::new();
    for &a in &row.legal {
        let dist = &row.actions[a];
        if dist.len() < 2 {
            continue;
        }
        if let Some(reduced) = merge(states, dist, heads, links) {
            if actions.is_empty() {
                actions.reserve_exact(row.actions.len());
            }
            actions.extend_from_slice(&row.actions[actions.len()..a]);
            actions.push(reduced);
        }
    }
    if actions.is_empty() {
        return Arc::clone(&row.actions);
    }
    actions.extend_from_slice(&row.actions[actions.len()..]);
    actions.into()
}

// Each successor is a validated state. Link the positions backwards so that the first occurrence supplies the destination and output order.
#[allow(clippy::indexing_slicing)]
fn merge(
    states: &[Row],
    dist: &[Branch],
    heads: &mut Vec<usize>,
    links: &mut Vec<usize>,
) -> Option<Vec<Branch>> {
    let bucket = |b: &Branch| {
        if states[b.next].legal.is_empty() {
            states.len()
        } else {
            b.next
        }
    };
    let first = dist.first()?;
    let key = bucket(first);
    if dist.iter().skip(1).all(|b| bucket(b) == key) {
        return Some(vec![collapse(first, dist.iter(), 1.)]);
    }
    if dist.len() == 2 {
        return None;
    }
    // Only mixed distributions with at least three outcomes need an index. Terminals share the last bucket regardless of their state.
    if heads.is_empty() {
        heads.resize(states.len() + 1, usize::MAX);
    }
    links.clear();
    let mut groups = dist.len();
    for (i, b) in dist.iter().enumerate().rev() {
        let next = std::mem::replace(&mut heads[bucket(b)], i);
        if next != usize::MAX {
            if links.is_empty() {
                links.resize(dist.len(), usize::MAX);
            }
            links[i] = next;
            groups -= 1;
        }
    }
    let links = links.as_slice();
    let mut result = (groups < dist.len()).then(|| Vec::with_capacity(groups));
    for (i, b) in dist.iter().enumerate() {
        let head = &mut heads[bucket(b)];
        if *head != i {
            continue;
        }
        *head = usize::MAX;
        let Some(out) = &mut result else { continue };
        if links[i] == usize::MAX {
            out.push(*b);
        } else {
            let members =
                std::iter::successors(Some(i), |&j| (links[j] != usize::MAX).then_some(links[j]))
                    .map(|j| &dist[j]);
            let mass = exact_dot(members.clone().map(|x| (x.probability, 1.)));
            out.push(collapse(b, members, mass));
        }
    }
    let mut result = result?;
    let total = exact_dot(result.iter().map(|x| (x.probability, 1.)));
    for b in &mut result {
        b.probability /= total;
    }
    Some(result)
}

fn collapse<'a>(
    first: &Branch,
    members: impl Iterator<Item = &'a Branch> + Clone,
    probability: f64,
) -> Branch {
    // A constant field needs no reduction. For other fields keep the original weights through cancellation, including tiny groups.
    let mean = |field: fn(&Branch) -> f64| {
        let x = field(first);
        if members.clone().all(|b| field(b) == x) {
            x
        } else {
            exact_conditional_mean(members.clone().map(|b| (b.probability, field(b))))
        }
    };
    Branch {
        probability,
        next: first.next,
        reward: mean(|b| b.reward),
        discount: mean(|b| b.discount),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_preserves_the_greedy_action_in_every_outcome_order() {
        let high = 2_f64.powi(54);
        let a = Branch::new(0.25, 1, high);
        let b = Branch::new(0.25, 1, 1.);
        let c = Branch::new(0.5, 1, -high / 2.);
        // Folding a and b first rounds their mean to high / 2, losing the quarter that makes action zero better than the alternative.
        for mut law in [[a, b, c], [c, b, a]] {
            for _ in 0..law.len() {
                let task = Mdp::new(
                    0,
                    vec![
                        vec![law.to_vec(), vec![Branch::new(1., 1, 0.125)]],
                        vec![vec![], vec![]],
                    ],
                )
                .unwrap();
                let folded = task.coalesced();
                assert_eq!(folded.outcomes(0, 0).unwrap(), [Branch::new(1., 1, 0.25)]);
                for model in [&task, &folded] {
                    let solution = model.value_iteration(1., 0., 2).unwrap();
                    assert_eq!(solution.values, [0.25, 0.]);
                    assert_eq!(solution.actions, [Some(0), None]);
                }
                law.rotate_left(1);
            }
        }
    }

    #[test]
    fn interleaved_groups_divide_after_summing_the_original_weights() {
        let high = 2_f64.powi(54);
        let mut second = Branch::new(0.375, 0, -high);
        second.discount = 0.5;
        let mut third = Branch::new(0.25, 0, 1.);
        third.discount = 0.;
        let law = vec![
            Branch::new(0.125, 0, 3. * high),
            Branch::new(0.125, 2, 0.),
            second,
            Branch::new(0.125, 1, 2.),
            third,
        ];
        // Dividing 0.125 by 0.75 before multiplying by the large reward would make the first two contributions fail to cancel exactly.
        let task = Mdp::new(0, vec![vec![law], vec![vec![]], vec![vec![]]]).unwrap();
        let folded = task.coalesced();
        let live = Branch {
            discount: 5. / 12.,
            ..Branch::new(0.75, 0, 1. / 3.)
        };
        assert_eq!(
            folded.outcomes(0, 0).unwrap(),
            [live, Branch::new(0.25, 2, 1.)]
        );
    }

    #[test]
    fn subnormal_group_mass_preserves_the_conditional_moments() {
        let tiny = f64::from_bits(1);
        let mut a = Branch::new(tiny, 0, 0.25);
        a.discount = 0.5;
        let end = Branch::new(1., 1, 0.);
        let law = vec![a, end, Branch::new(tiny, 0, 0.5)];
        let task = Mdp::new(0, vec![vec![law], vec![vec![]]]).unwrap();
        let folded = task.coalesced();
        let live = Branch {
            discount: 0.75,
            ..Branch::new(2. * tiny, 0, 0.375)
        };
        assert_eq!(folded.outcomes(0, 0).unwrap(), [live, end]);
    }

    #[test]
    fn stochastic_rewards_and_discounts_merge_conditionally() {
        let mut via = Branch::new(0.125, 1, -3.);
        via.discount = 0.;
        let task = Mdp::new(
            0,
            vec![
                vec![
                    vec![
                        via,
                        Branch::new(0.25, 3, 7.),
                        Branch::new(0.375, 1, 5.),
                        Branch::new(0.25, 2, 1.),
                    ],
                    vec![Branch::new(0.5, 1, 1.), Branch::new(0.5, 0, 0.)],
                ],
                vec![vec![Branch::new(1., 0, 2.)], vec![]],
                vec![vec![], vec![]],
                vec![vec![], vec![]],
            ],
        )
        .unwrap();
        let folded = task.coalesced();
        let compact = folded.coalesced();
        let first = Branch {
            discount: 0.75,
            ..Branch::new(0.5, 1, 3.)
        };
        assert_eq!(
            folded.outcomes(0, 0).unwrap(),
            [first, Branch::new(0.5, 3, 4.)]
        );
        assert_eq!(task.outcomes(0, 0).unwrap().len(), 4);
        assert!(Arc::ptr_eq(&task.rows[1].actions, &folded.rows[1].actions));
        assert!(Arc::ptr_eq(
            &folded.rows[0].actions,
            &compact.rows[0].actions
        ));
        for gamma in [0., 0.8, 1.] {
            for v in [
                [0., 1., f64::NAN, 0.],
                [1., -10., 1., 2.],
                [0., 23., 3., 4.],
            ] {
                for a in [0, 1] {
                    let old = task.action_value(0, a, gamma, &v).unwrap();
                    let new = folded.action_value(0, a, gamma, &v).unwrap();
                    assert!((old - new).abs() < 1e-13);
                }
            }
        }
        let restricted = task
            .policy_union(&[[Some(0), Some(0), None, None]])
            .unwrap()
            .coalesced();
        assert!(restricted.outcomes(0, 1).is_none());
        assert_eq!(restricted.outcomes(0, 0), folded.outcomes(0, 0));
    }

    #[test]
    fn rare_high_payoffs_and_opposite_extrema_remain_representable() {
        let task = Mdp::new(
            0,
            vec![
                vec![
                    vec![Branch::new(1., 1, 0.), Branch::new(1e-200, 1, 1e200)],
                    vec![
                        Branch::new(0.5, 1, -f64::MAX),
                        Branch::new(0.5, 1, f64::MAX),
                    ],
                ],
                vec![vec![], vec![]],
            ],
        )
        .unwrap();
        let merged = task.coalesced();
        assert_eq!(merged.outcomes(0, 0).unwrap()[0].reward, 1.);
        assert_eq!(merged.outcomes(0, 1).unwrap()[0].reward, 0.);
    }
}
