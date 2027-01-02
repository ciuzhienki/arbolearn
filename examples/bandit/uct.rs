//! Test a depth-one UCT root for each context. Each visit buys one real step. Rewards in [0, 1] are gains over a zero baseline.

use super::{Bandit, DECISIONS, Discrete, QTable, Rng, Runner, Training, score, train};
use arbolearn::{rl::Decision, sampled::WorkRoot};
use std::{collections::HashMap, num::NonZeroU64};

fn uct(seed: u64, decisions: u64) -> Result<Training, Box<dyn std::error::Error>> {
    let mut runner = Runner::new(Bandit(false), seed);
    let mut roots = HashMap::new();
    let mut total = 0.;
    // The loop enforces the shared budget. A single context could receive all the visits.
    for _ in 0..decisions {
        // Lend the selected branch to this one decision until its reward comes back.
        let mut turn = Some(&mut roots);
        let row = runner.step(&mut |obs: &Discrete<bool, u8>, _: &mut Rng| {
            let root = turn
                .take()
                .ok_or("one action per step")?
                .entry(obs.state)
                .or_insert_with(|| WorkRoot::new(obs.actions.iter().copied(), decisions));
            let visit = root
                .allocate(|_| Some(NonZeroU64::MIN))
                .ok_or("missing unit visit")?;
            Ok::<_, &'static str>(Decision {
                action: *visit.action(),
                info: visit,
            })
        })?;
        row.info.observe(row.next.reward)?;
        total += row.next.reward;
    }
    let mut table = QTable::default();
    let mut spent = 0;
    for (state, root) in roots {
        for (branch, cost) in root.branches() {
            assert_eq!(branch.visits, cost);
            spent += cost;
            if branch.visits > 0 {
                table.set(state, *branch.action, branch.value)?;
            }
        }
    }
    assert_eq!(spent, decisions);
    Ok((table, total))
}

#[test]
fn each_context_covers_its_own_arms() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(uct(37, 0)?.0.entries().count(), 0);
    // The first four starts contain two of each context. Each root visits its first two arms.
    let (table, _) = uct(37, 4)?;
    assert_eq!(table.entries().count(), 4);
    assert!(table.entries().all(|(_, &action, _)| action < 2));
    Ok(())
}

#[test]
fn compare_online_reward_and_the_frozen_policy() -> Result<(), Box<dyn std::error::Error>> {
    let mut gain = 0.;
    for seed in [3, 18, 37, 711] {
        let (learned, baseline) = train(seed)?;
        let (searched, online) = uct(seed, DECISIONS)?;
        assert_eq!(score(&searched)?, score(&learned)?);
        gain += online - baseline;
        println!("Seed {seed}, Q-learning {baseline}, UCT {online} during collection.");
    }
    assert!(gain > 0.);
    Ok(())
}
