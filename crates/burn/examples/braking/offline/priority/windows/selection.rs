//! Treat the checkpoint as a root move. Each evaluation run from a
//! fresh start is one terminal transition. No learner updates or new
//! transitions enter the replay during validation.

use super::super::super::{Cart, EpsilonGreedy, LIMIT};
use super::{Result, Source, collect, train};
use arbolearn::rl::{HalvingBudget, Report, evaluate_batch, select_by_halving, select_by_return};

const STEPS: [usize; 8] = [32, 64, 128, 192, 256, 384, 512, 1024];

pub(crate) fn select(seeds: &[u64], evaluation: u64) -> Result<()> {
    let validation = evaluation.wrapping_add(1009);
    for &seed in seeds {
        let rows = collect(seed.wrapping_add(1))?;
        for source in [Source::Double, Source::Root] {
            let mut policies = Vec::with_capacity(STEPS.len());
            train(&rows, seed, source, &STEPS, |agent, _, _| {
                policies.push(agent.policy(EpsilonGreedy::GREEDY));
                Ok(())
            })?;
            let mut run = |&i: &usize, start, n| -> Result<Report> {
                let actor = policies.get_mut(i).ok_or("missing checkpoint")?;
                Ok(evaluate_batch(Cart::default, actor, start, n, LIMIT, 32)?)
            };
            // Give both methods exactly the same total number of episodes.
            let mut choices = Vec::new();
            for rounds in [2, 8, 32] {
                let episodes = rounds * STEPS.len();
                let equal = select_by_return(0..STEPS.len(), |i| run(i, validation, rounds))?;
                let budget = HalvingBudget {
                    episodes: episodes as u32,
                    initial_rounds: 2,
                    finalists: 2,
                };
                let race = select_by_halving(0..STEPS.len(), validation, budget, &mut run)?;
                let count: u32 = race.evidence.root().policy.iter().map(|m| m.visits).sum();
                if count != budget.episodes {
                    return Err("invalid checkpoint allocation".into());
                }
                // The smallest budget is a consistency check. Both
                // methods spend it entirely on the same coverage pass.
                if rounds == 2 && equal.choice != race.choice {
                    return Err("coverage changed the winning checkpoint".into());
                }
                choices.push((episodes, equal.choice, race.choice));
            }
            // Cross all frozen policies with the test starts only after
            // selecting the checkpoints, and evaluate each policy once.
            for (index, updates) in STEPS.into_iter().enumerate() {
                let report = run(&index, evaluation, 128)?;
                println!(
                    "test seed {seed} source {source:?} updates {updates} reward {:.8} timeouts {} steps {:.6}",
                    report.mean_reward(),
                    report.truncated(),
                    report.mean_length()
                );
            }
            for (episodes, equal, race) in choices {
                let updates = |i| STEPS.get(i).ok_or("unknown candidate");
                println!(
                    "choice seed {seed} source {source:?} episodes {episodes} equal {} halving {}",
                    updates(equal)?,
                    updates(race)?
                );
            }
        }
    }
    Ok(())
}
