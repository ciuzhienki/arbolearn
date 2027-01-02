//! Restore observable outcomes absent from the first sample. See docs/performance/budget/support.md.

use super::{Counts, Fit, Mdp, Result, Task, check_copy, panels, sample};

// The experimental rows have at most three slots. Match events within one row by their observed labels.
// A common denominator n * total makes both the old proportions and the new masses exact.
fn weights<K: PartialEq>(
    row: &[(K, u32, u32)],
    n: u32,
    total: u32,
    groups: &mut usize,
) -> impl Iterator<Item = u32> {
    let fresh = move |(key, a, b): &(K, u32, u32)| {
        *a == 0 && *b > 0 && !row.iter().any(|(k, x, _)| *x > 0 && k == key)
    };
    let mut mass = 0;
    for (i, slot) in row.iter().enumerate() {
        if fresh(slot) {
            mass += slot.2;
            if !row.iter().take(i).any(|(k, _, y)| *y > 0 && k == &slot.0) {
                *groups += 1;
            }
        }
    }
    row.iter().map(move |slot| {
        if fresh(slot) {
            slot.2 * n
        } else {
            slot.1 * (total - mass)
        }
    })
}

pub(super) fn restore(
    task: Task,
    pooled: &Mdp,
    a: &Counts,
    b: &Counts,
) -> Result<(Counts, usize, usize)> {
    assert_eq!(a.slots.len(), b.slots.len());
    let n = a.per_row;
    let total = n + b.per_row;
    let mut restored = Counts {
        slots: vec![0; a.slots.len()],
        per_row: n * total,
        draws: a.draws + b.draws,
    };
    let mut groups = 0;
    let mut added = 0;
    let counts = a.slots.iter().copied().zip(b.slots.iter().copied());
    if task == Task::Contracts {
        // The two payment types on each contract collapse back to one expected reward.
        for ((x, y), paid) in counts.zip(&mut restored.slots) {
            let row = [(true, x, y), (false, n - x, b.per_row - y)];
            *paid = weights(&row, n, total, &mut groups)
                .next()
                .ok_or("missing payment")?;
        }
    } else {
        // Read labels only from A+B, matching its positive slots in their original order.
        let mut positive = counts.enumerate().filter(|(_, (x, y))| *x > 0 || *y > 0);
        let mut indices = Vec::new();
        let mut row = Vec::new();
        for s in 0..pooled.states() {
            for &action in pooled.legal(s).ok_or("missing state")? {
                indices.clear();
                row.clear();
                for edge in pooled.outcomes(s, action).ok_or("missing action")? {
                    let (index, (x, y)) = positive.next().ok_or("missing counts")?;
                    indices.push(index);
                    row.push(((edge.next, edge.reward, edge.discount), x, y));
                }
                let mass = weights(&row, n, total, &mut groups);
                for ((&index, &(_, x, _)), weight) in indices.iter().zip(&row).zip(mass) {
                    *restored.slots.get_mut(index).ok_or("missing slot")? = weight;
                    added += usize::from(x == 0 && weight > 0);
                }
            }
        }
        if positive.next().is_some() {
            return Err("extra counts".into());
        }
    }
    Ok((restored, groups, added))
}

fn record(panel: u64, task: Task, seed: u64, trust: f64) -> Result<()> {
    let (scenario, a, b) = sample(task, seed)?;
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let (restored, groups, slots) = restore(task, &fit.pooled, &a, &b)?;
    let model = scenario.model(&restored)?;
    let [a8, a128, ab8, ab128] = fit.baselines()?;
    let [s8, s128] = fit.freeze(&model)?;
    let added = fit.added;
    assert!(slots <= added);
    if groups == 0 {
        assert_eq!(slots, 0);
        assert_eq!(check_copy(&fit.fitted, &model, &fit.pooled)?, added);
        assert_eq!(a8, s8);
        assert_eq!(a128, s128);
    }
    let roots = a8.work.initial_rows;
    for policy in [&a128, &s8, &s128, &ab8, &ab128] {
        assert_eq!(policy.work.initial_rows, roots);
    }

    // All six policies are fixed before scoring.
    let mut scores = super::PolicyScores::new(&scenario.task);
    println!(
        "support_fit,{panel},{task:?},{seed},{trust},{},{},{roots},{groups},{slots},{added},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        a.draws,
        b.draws,
        a8.work.recurrent_rows,
        a128.work.recurrent_rows,
        s8.work.recurrent_rows,
        s128.work.recurrent_rows,
        ab8.work.recurrent_rows,
        ab128.work.recurrent_rows,
        scores.get(&a8)?,
        scores.get(&a128)?,
        scores.get(&s8)?,
        scores.get(&s128)?,
        scores.get(&ab8)?,
        scores.get(&ab128)?,
        a8.changes(&a128),
        s8.changes(&s128),
        ab8.changes(&ab128),
        a8.changes(&s8),
        a128.changes(&s128),
        s8.changes(&ab8),
        s128.changes(&ab128),
        a8.changes(&ab8),
        a128.changes(&ab128),
    );
    Ok(())
}

pub(crate) fn experiment() -> Result<()> {
    println!(concat!(
        "support_fit,panel,task,seed,trust,draws_a,draws_b,roots,added_groups,s_added_outcomes,added_outcomes,",
        "a8_rows,a128_rows,s8_rows,s128_rows,ab8_rows,ab128_rows,",
        "a8_j,a128_j,s8_j,s128_j,ab8_j,ab128_j,",
        "a_changes,s_changes,ab_changes,as_changed8,as_changed128,sab_changed8,sab_changed128,changed8,changed128"
    ));
    panels(8980, record)
}

#[cfg(test)]
mod tests {
    use super::super::{FiniteModel, GAMMA, Measured, SMALL, STEPS, audit};
    use super::*;
    use arbolearn::rl::mdp::Branch;

    // Reuse the pilot scales archived in support-cases.csv, with no calibration on these fits.
    const CLIFF_TRUST: f64 = 1.423_262_749_100_071_8;
    const CONTRACTS_TRUST: f64 = 2.487_458_910_958_645_6;

    fn replay(task: Task, seed: u64, trust: f64) -> Result<(Mdp, Fit, Mdp, usize)> {
        let (scenario, a, b) = sample(task, seed)?;
        let fit = Fit::new(&scenario, &a, &b, trust)?;
        let (counts, groups, _) = restore(task, &fit.pooled, &a, &b)?;
        let model = scenario.model(&counts)?;
        Ok((scenario.task, fit, model, groups))
    }

    #[test]
    fn restoring_falls_can_remove_a_large_loss_or_create_a_new_budget_loss() -> Result<()> {
        for (seed, trapped) in [(8_981_043, true), (8_981_094, false)] {
            let (truth, fit, model, groups) = replay(Task::Cliff, seed, CLIFF_TRUST)?;
            assert!(groups > 0);
            let [a8, a128, _, ab128] = fit.baselines()?;
            let [s8, s128] = fit.freeze(&model)?;
            let (short, long) = (s8.score(&truth)?, s128.score(&truth)?);
            assert!(short > long && long > -10.);
            assert!(ab128.score(&truth)? > long);
            if trapped {
                // All outcomes of moving down return to the start. A missed the fall.
                let start = truth.start();
                assert_eq!(a128.policy[start], Some(2));
                let falls = |m: &Mdp| {
                    m.outcomes(start, 2)
                        .unwrap()
                        .iter()
                        .any(|e| e.reward == -100.)
                };
                assert!(!falls(&fit.fitted) && falls(&model) && falls(&fit.pooled));
                assert!(a8.score(&truth)? - a128.score(&truth)? > 300.);
            } else {
                // Only the short search benefits, overtaking the unchanged long policy.
                assert_eq!(a128.policy, s128.policy);
                assert!(a8.score(&truth)? < long);
            }
        }
        Ok(())
    }

    #[test]
    fn equal_gains_at_both_budgets_leave_the_shortfall_unchanged() -> Result<()> {
        let (truth, fit, model, groups) = replay(Task::Cliff, 8_980_060, CLIFF_TRUST)?;
        assert_eq!(groups, 1);
        let start = truth.start();
        let original = fit.freeze(&fit.fitted)?;
        for (a, s) in original.iter().zip(fit.freeze(&model)?) {
            assert_eq!(a.changes(&s), 1);
            assert_eq!((a.policy[start], s.policy[start]), (Some(1), Some(3)));
            // Right and left have the same successors. A one-third chance of losing 99 extra disappears.
            let report = truth.compare_policies(&a.policy, &s.policy, GAMMA, STEPS)?;
            let visits = report.states[start].discounted_visits;
            assert!((visits - 2.5).abs() < 1e-9);
            assert!((report.change() - 33. * visits).abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn restoring_one_payment_can_make_a_worse_contract_win_a_tie() -> Result<()> {
        let (truth, fit, model, groups) = replay(Task::Contracts, 8_980_079, CONTRACTS_TRUST)?;
        assert_eq!((groups, fit.added), (1, 0));
        let pay = |m: &Mdp, action: usize| m.outcomes(action + 1, 0).unwrap()[0].reward;
        assert_eq!(fit.critic[3], fit.critic[8]);
        assert!(pay(&fit.fitted, 2) < pay(&fit.fitted, 7));
        assert_eq!(pay(&model, 2), pay(&model, 7));
        assert!(pay(&fit.pooled, 2) < pay(&fit.pooled, 7));
        let [a8, a128, ab8, ab128] = fit.baselines()?;
        let [s8, s128] = fit.freeze(&model)?;
        for (a, s, ab) in [(a8, s8, ab8), (a128, s128, ab128)] {
            assert_eq!(a.policy, ab.policy);
            assert_eq!((a.policy[0], s.policy[0]), (Some(7), Some(2)));
            assert!(a.score(&truth)? - s.score(&truth)? > 0.5);
        }

        // Opening a contract pays zero. Even eight visits reach the later payments on both finalists.
        let mut measured = Measured::new(FiniteModel::with_policy(
            &model,
            GAMMA,
            &fit.critic,
            &fit.priors,
        )?);
        let mut tree = audit::begin(
            &mut measured,
            0,
            model.actions(),
            audit::schedule(SMALL),
            None,
        )?;
        audit::advance(&mut tree, &mut measured, SMALL)?;
        for action in [2, 7] {
            assert!(tree.outcome().root_node().edge(action).unwrap().visits > 1);
        }
        Ok(())
    }

    #[test]
    fn reweighting_known_payments_can_erase_a_long_search_gain() -> Result<()> {
        let (truth, fit, model, groups) = replay(Task::Contracts, 8_981_112, CONTRACTS_TRUST)?;
        assert_eq!(groups, 0);
        let [a8, a128, ab8, ab128] = fit.baselines()?;
        let [s8, s128] = fit.freeze(&model)?;
        assert_eq!(a8, s8);
        assert_eq!(a128, s128);
        assert_eq!(ab8.policy, s8.policy);
        assert_eq!(ab128.policy, s8.policy);
        assert!(s128.score(&truth)? - ab128.score(&truth)? > 2.);
        Ok(())
    }

    fn counts(slots: &[u32], rows: usize) -> Counts {
        Counts {
            slots: slots.to_vec(),
            per_row: 16,
            draws: 16 * rows,
        }
    }

    #[test]
    fn new_groups_keep_their_slot_order_and_only_use_observed_mass() -> Result<()> {
        let mut scenario = Task::Cliff.scenario(1)?;
        let safe = Branch::new(0.125, 0, -1.);
        let fall = Branch::new(0.125, 0, -100.);
        let early = Branch {
            discount: 0.5,
            ..safe
        };
        let unseen = Branch::new(0.125, 0, 9.);
        let row = vec![safe, fall, safe, early, fall, safe, unseen, unseen];
        scenario.task = Mdp::new(0, vec![vec![row]])?;
        let a = counts(&[12, 0, 0, 0, 0, 4, 0, 0], 1);
        let b = counts(&[0, 2, 4, 4, 2, 4, 0, 0], 1);
        let pooled = scenario.model(&a.pooled(&b))?;
        let (s, groups, added) = restore(Task::Cliff, &pooled, &a, &b)?;
        assert_eq!((groups, added), (2, 3));
        assert_eq!(s.per_row, 512);
        assert_eq!(s.slots, [288, 32, 0, 64, 32, 96, 0, 0]);
        let model = scenario.model(&s)?;
        assert_eq!(
            model.outcomes(0, 0).unwrap(),
            [
                Branch {
                    probability: 9. / 16.,
                    ..safe
                },
                Branch {
                    probability: 1. / 16.,
                    ..fall
                },
                early,
                Branch {
                    probability: 1. / 16.,
                    ..fall
                },
                Branch {
                    probability: 3. / 16.,
                    ..safe
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn a_new_slot_in_an_old_group_leaves_search_unchanged() -> Result<()> {
        let mut scenario = Task::Lake.scenario(1)?;
        let same = Branch::new(0.5, 0, -1.);
        scenario.task = Mdp::new(
            0,
            vec![vec![vec![same, same], vec![Branch::new(1., 0, -2.)]]],
        )?;
        let a = counts(&[16, 0, 16], 2);
        let b = counts(&[0, 16, 16], 2);
        let fit = Fit::new(&scenario, &a, &b, 1.)?;
        let (s, groups, added) = restore(Task::Lake, &fit.pooled, &a, &b)?;
        assert_eq!((groups, added, fit.added), (0, 0, 1));
        let model = scenario.model(&s)?;
        assert_eq!(check_copy(&fit.fitted, &model, &fit.pooled)?, 1);
        assert_eq!(fit.freeze(&model)?, fit.freeze(&fit.fitted)?);
        Ok(())
    }

    #[test]
    fn new_binary_payments_change_the_mean_without_adding_branches() -> Result<()> {
        let scenario = Task::Contracts.scenario(1)?;
        let a = counts(&[0, 16, 12, 16, 0, 7, 1, 15], 8);
        let b = counts(&[4, 8, 8, 16, 0, 7, 15, 1], 8);
        let pooled = scenario.model(&a.pooled(&b))?;
        let (s, groups, added) = restore(Task::Contracts, &pooled, &a, &b)?;
        assert_eq!((groups, added), (2, 0));
        let model = scenario.model(&s)?;
        for (i, hits) in [2., 12., 12., 16., 0., 7., 1., 15.].into_iter().enumerate() {
            let state = i + 1;
            assert_eq!(
                model.outcomes(state, 0).unwrap(),
                [Branch::new(1., state, hits / 16.)]
            );
        }
        Ok(())
    }
}
