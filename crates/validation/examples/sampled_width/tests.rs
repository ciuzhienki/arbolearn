use super::*;
use arbolearn::sampled::Pooling;

fn contract(seed: u64, budget: u32, mode: Mode) -> Result<Read<usize>> {
    Trial {
        seed,
        budget,
        mode,
        proposals: Proposals::Original,
    }
    .contracts(&rates(seed))
}

fn reopen_by_mean(read: &Read<usize>) -> Result<(usize, u32)> {
    let all = read
        .evidence
        .root()
        .clone()
        .pooled_by(Pooling::Merge, |a| a)?;
    let best = all.best_mean_slot().and_then(|i| all.policy.get(i));
    let winner = best.ok_or("missing pooled winner")?;
    Ok((winner.action, winner.visits))
}

// At the second cut of these 64-visit runs, the old incremental mean split a tie by one ULP. Replay seven draws per slot without eliminating any proposals.
fn cutoff_tie(trial: Trial, read: &Read<usize>, lost: usize, kept: usize) -> Result<u8> {
    let policy = &read.evidence.root().policy;
    assert_eq!((policy.len(), read.samples), (8, 64));
    let rates = rates(trial.seed);
    let mut config = TreeConfig {
        simulations: 8 * 7,
        max_depth: 1,
        actions: Widening::Fixed(NonZeroU32::try_from(8_u32)?),
        outcomes: Widening::Always,
        ..Default::default()
    };
    // BySlot makes each draw independent of how often the other slots were visited.
    config.schedule.scenarios = Scenarios::BySlot;
    let mut tree = Tree::new_halving((), config, trial.stream(), 8)?;
    let mut old = [0.; 8];
    let mut wins = [0_u8; 8];
    for n in 1..=7 {
        for (slot, m) in policy.iter().enumerate() {
            let req = tree
                .try_request(|_, i, _| Ok::<_, sampled::Error>(i))?
                .ok_or("incomplete slot replay")?;
            assert_eq!(req.action, slot);
            let success = Rng::new(req.seed).open01() < rates[m.action];
            wins[slot] += u8::from(success);
            let reward = LIFETIME * f64::from(success);
            old[slot] += (reward - old[slot]) / f64::from(n);
            tree.resolve(Step::terminal((), reward).backup(1.), 0., None)?;
        }
    }
    let exact = tree.outcome().ok_or("missing replay scores")?.policy;
    assert_eq!(wins[lost], wins[kept]);
    assert_eq!(old[lost], old[kept].next_up());
    assert_eq!(exact[lost].mean, exact[kept].mean);
    assert_eq!(policy[lost].mean, exact[lost].mean);
    assert_eq!((policy[lost].visits, policy[kept].visits), (7, 21));
    Ok(wins[lost])
}

#[test]
fn a_smaller_initial_menu_can_miss_the_best_contract() -> Result<()> {
    let seed = START + 117;
    let small = contract(seed, 16, Mode::Auto)?;
    let wide = contract(seed, 16, Mode::Fixed8)?;
    assert_eq!(small.evidence.root().policy.len(), 4);
    assert!(small.evidence.root().policy.iter().all(|m| m.action != 5));
    assert_eq!(wide.chosen, 5);
    assert_eq!(small.chosen, 3);
    Ok(())
}

#[test]
fn a_three_way_tie_can_remove_the_best_available_offer() -> Result<()> {
    let seed = START + 231;
    let short = contract(seed, 16, Mode::Auto)?;
    let long = contract(seed, 64, Mode::Auto)?;
    assert_eq!((short.chosen, long.chosen), (3, 5));
    let policy = &long.evidence.root().policy;
    let old = policy.get(2).ok_or("missing previous winner")?;
    assert_eq!((old.action, old.visits), (3, 7));
    assert!((old.mean / LIFETIME - 3. / 7.).abs() < 1e-12);
    assert_eq!(long.evidence.slots(), [3, 5]);
    Ok(())
}

#[test]
fn two_slots_of_one_action_can_eliminate_the_previous_winner() -> Result<()> {
    let seed = START + 9;
    let short = contract(seed, 64, Mode::Auto)?;
    assert_eq!(short.chosen, 3);
    assert_eq!(short.evidence, contract(seed, 64, Mode::Fixed8)?.evidence);
    let long = contract(seed, 256, Mode::Auto)?;
    assert_eq!(contract(seed, 256, Mode::Fixed8)?.chosen, 3);
    assert_eq!(long.evidence.slots(), [8, 10]);
    let root = long.evidence.root();
    let old = root.policy.get(3).ok_or("missing previous winner")?;
    assert_eq!((old.action, old.visits), (3, 28));
    assert!((old.mean / LIFETIME - 21. / 28.).abs() < 1e-12);

    // Pooling the finalists can no longer recover contract 3.
    let held = long.evidence.retained().pooled_by(Pooling::Merge, |a| a)?;
    assert_eq!(held.policy.len(), 1);
    assert_eq!(held.best(), Some(6));
    assert_eq!(reopen_by_mean(&long)?, (3, 28));
    Ok(())
}

#[test]
fn reopening_all_slots_can_promote_a_lucky_early_loser() -> Result<()> {
    let trial = Trial {
        seed: START + 94,
        budget: 64,
        mode: Mode::Auto,
        proposals: Proposals::Original,
    };
    let rates = rates(trial.seed);
    let read = trial.contracts(&rates)?;
    // Slot 7 (contract 0) used to advance instead of slot 1.
    assert_eq!(cutoff_tie(trial, &read, 7, 1)?, 3);
    assert_eq!(read.evidence.slots(), [1, 5]);
    let policy = &read.evidence.root().policy;
    let winner = &policy[1];
    assert_eq!((winner.action, winner.visits), (read.chosen, 21));
    assert_eq!(winner.mean, LIFETIME * 10. / 21.);
    // A single success in two visits beats ten successes in 21, despite a lower true rate.
    let reopened = reopen_by_mean(&read)?;
    assert_eq!(reopened, (6, 2));
    assert_eq!(
        (policy[0].action, policy[0].mean),
        (reopened.0, LIFETIME / 2.)
    );
    assert!(rates[reopened.0] < rates[read.chosen]);
    Ok(())
}

#[test]
fn the_best_contract_can_also_lose_in_the_last_round() -> Result<()> {
    let seed = START + 150;
    assert_eq!(contract(seed, 64, Mode::Auto)?.chosen, 2);
    let long = contract(seed, 256, Mode::Auto)?;
    let finalists = long.evidence.retained();
    assert!(finalists.policy.iter().any(|m| m.action == 2));
    assert_eq!(long.chosen, 7);
    Ok(())
}

#[test]
fn more_visits_can_reduce_the_pendulum_episode_return() -> Result<()> {
    let trial = Trial {
        seed: START + 24,
        budget: 64,
        mode: Mode::Auto,
        proposals: Proposals::Original,
    };
    let (early, _, _, _) = trial.pendulum()?;
    let (late, _, _, _) = Trial {
        budget: 256,
        ..trial
    }
    .pendulum()?;
    assert!(late < early, "{early} to {late}");
    Ok(())
}

// Eight rewards of −1, optionally with a small advantage for root slot zero.
// Each return is known exactly, even when expansion stops at a shallow leaf.
fn constant_tail(
    simulations: u32,
    seed: u64,
    bonus: f64,
    exact: bool,
) -> Result<(u32, Finalists<usize>)> {
    use arbolearn::utility::Backup;
    let config = TreeConfig {
        simulations,
        max_depth: 8,
        outcomes: Widening::ONE,
        ..Default::default()
    };
    let mut tree = Tree::new_halving((), config, seed, 2)?;
    let mut depth = 0;
    while let Some(req) = tree.try_request(|_, slot, _| Ok::<_, sampled::Error>(slot))? {
        depth = req.depth;
        let reward = if depth == 1 && req.action == 0 {
            -1. + bonus
        } else {
            -1.
        };
        let leaf = if exact {
            -f64::from(config.max_depth - depth)
        } else {
            0.
        };
        tree.resolve(
            Backup {
                reward,
                discount: 1.,
            },
            leaf,
            Some(()),
        )?;
    }
    assert_eq!(tree.samples(), simulations);
    Ok((depth, tree.finalists().ok_or("missing finalists")?))
}

#[test]
fn a_partial_final_round_can_reverse_the_depth_bias() -> Result<()> {
    for (budget, cost) in [(18, 19.), (20, 22.), (22, 25.), (24, 27.)] {
        for exact in [false, true] {
            let (depth, report) = constant_tail(budget, 0, 0., exact)?;
            assert_eq!(report.root().policy.len(), 5);
            let mut retained = report.retained().policy;
            retained.sort_by_key(|m| m.visits);
            let [short, long] = retained.as_slice() else {
                return Err("expected a pair".into());
            };
            assert_eq!(long.visits, short.visits + 1);
            if exact {
                assert!(report.root().policy.iter().all(|m| m.mean == -8.));
            } else {
                // The eleventh root visit opens a fourth action at its
                // successor, ending the extra evaluation at depth two.
                assert_eq!(depth, if budget == 24 { 2 } else { 3 });
                assert!((long.mean * f64::from(long.visits) + cost).abs() < 1e-12);
                assert!(
                    (short.mean * f64::from(short.visits) + cost - f64::from(depth)).abs() < 1e-12
                );
                assert_eq!(long.mean > short.mean, budget == 24);
                assert_ne!(long.mean, short.mean);
            }
        }
    }
    Ok(())
}

#[test]
fn exact_means_restore_a_tie_in_the_historical_stratified_menu() -> Result<()> {
    let base = Trial {
        seed: 99_600_089,
        budget: 64,
        mode: Mode::Auto,
        proposals: Proposals::Iid,
    };
    let rates = rates(base.seed);
    let iid = base.contracts(&rates)?;
    let stratified = Trial {
        proposals: Proposals::Stratified,
        ..base
    };
    let nested = stratified.contracts(&rates)?;
    // The previous cut kept slots 2 and 7, leaving contract 6 ahead in the final.
    assert_eq!(cutoff_tie(stratified, &nested, 2, 5)?, 6);
    assert_eq!(rates[iid.chosen], rates.into_iter().fold(0., f64::max));
    assert_eq!(nested.evidence.slots(), [5, 7]);
    let pair = nested.evidence.retained().policy;
    assert_eq!(pair[0].mean, pair[1].mean);
    assert!(rates[pair[1].action] < rates[iid.chosen]);
    assert_eq!(nested.chosen, iid.chosen);
    Ok(())
}

#[test]
fn complete_coverage_does_not_guarantee_the_best_contract() -> Result<()> {
    // Recheck the full frozen 64-visit panel. Individual counterexamples can change when equal scores stay tied.
    let (mut offered, mut missed) = (0, 0);
    for seed in 99_600_000..99_600_000 + 256 {
        let trial = Trial {
            seed,
            budget: 64,
            mode: Mode::Auto,
            proposals: Proposals::Iid,
        };
        let rates = rates(seed);
        let iid = trial.contracts(&rates)?;
        let nested = Trial {
            proposals: Proposals::Stratified,
            ..trial
        }
        .contracts(&rates)?;
        let mut slots: Vec<_> = nested
            .evidence
            .root()
            .policy
            .iter()
            .map(|m| m.action)
            .collect();
        let independent = &iid.evidence.root().policy;
        assert_eq!(slots[0], independent[0].action);
        slots.sort_unstable();
        assert!(slots.into_iter().eq(0..8));
        let best = rates.into_iter().fold(0., f64::max);
        offered += usize::from(independent.iter().any(|m| rates[m.action] == best));
        missed += usize::from(rates[iid.chosen] == best && rates[nested.chosen] < best);
    }
    assert_eq!((offered, missed), (169, 39));
    Ok(())
}

#[test]
fn stratified_torques_can_hurt_the_episode_return() -> Result<()> {
    let trial = Trial {
        seed: 100_600_024,
        budget: 25,
        mode: Mode::Auto,
        proposals: Proposals::Iid,
    };
    let (iid, _, _, _) = trial.pendulum()?;
    let (nested, _, _, _) = Trial {
        proposals: Proposals::Stratified,
        ..trial
    }
    .pendulum()?;
    assert!(nested < iid, "{iid} to {nested}");
    Ok(())
}

#[test]
fn the_extra_visit_can_hide_a_real_advantage_in_either_direction() -> Result<()> {
    const BONUS: f64 = 1. / 64.;
    for (budget, seed) in [(22, 0), (24, 1)] {
        for exact in [false, true] {
            let (_, report) = constant_tail(budget, seed, BONUS, exact)?;
            let pair = report.retained();
            let best = pair
                .best_mean_slot()
                .and_then(|i| pair.policy.get(i))
                .ok_or("no winner")?;
            let good = pair
                .policy
                .iter()
                .find(|m| m.action == 0)
                .ok_or("optimum cut")?;
            assert_eq!(good.visits, 10);
            assert_eq!(best.action == 0, exact);
            if exact {
                assert_eq!(good.mean, -8. + BONUS);
            }
        }
    }
    Ok(())
}
