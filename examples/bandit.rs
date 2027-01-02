//! Start with one decision per episode. The agent sees two contexts, each with a different best arm.
//! The unknown reward is a Bernoulli draw. Evaluate on fresh draws with exploration off.

use arbolearn::rl::control::{EpsilonGreedy, QTable};
use arbolearn::rl::{Discrete, Env, Report, Runner, Step, evaluate};
use arbolearn::rng::Rng;

#[cfg(all(test, feature = "search"))]
#[path = "bandit/uct.rs"]
mod uct;

const DECISIONS: u64 = 2_000;
type Training = (QTable<bool, u8>, f64);

struct Bandit(bool);

impl Env for Bandit {
    type Observation = Discrete<bool, u8>;
    type Action = u8;
    type Reward = f64;
    type Error = ();

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, ()> {
        self.0 = rng.open01() < 0.5;
        Ok(Discrete::new(self.0, [0, 1, 2]))
    }

    fn step(&mut self, arm: &u8, rng: &mut Rng) -> Result<Step<Self::Observation>, ()> {
        let probability = match (self.0, arm) {
            (false, 0) | (true, 2) => 0.90,
            (_, 1) => 0.50,
            (true, 0) | (false, 2) => 0.10,
            _ => return Err(()),
        };
        let reward = f64::from(rng.open01() < probability);
        Ok(Step::terminal(Discrete::new(self.0, []), reward))
    }
}

fn train(seed: u64) -> Result<Training, Box<dyn std::error::Error>> {
    let mut runner = Runner::new(Bandit(false), seed);
    let mut table = QTable::default();
    let explore = EpsilonGreedy::new(0.2)?;
    let mut total = 0.;
    for _ in 0..DECISIONS {
        let row = runner.step(&mut table.policy(explore))?;
        total += row.next.reward;
        table.q_learning(&row, 0.04, 1.0)?;
    }
    Ok((table, total))
}

fn score(table: &QTable<bool, u8>) -> Result<Report, Box<dyn std::error::Error>> {
    let mut greedy = table.policy(EpsilonGreedy::GREEDY);
    Ok(evaluate(Bandit(false), &mut greedy, 103, 4_000, 1)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let before = score(&QTable::default())?;
    let (table, _) = train(37)?;
    let after = score(&table)?;
    let change = after.paired_rewards(&before)?;
    println!(
        "Mean reward over 4000 fresh draws, {:.3} before training and {:.3} after training.",
        before.mean_reward(),
        after.mean_reward()
    );
    if let Some(error) = change.standard_error {
        println!(
            "Paired change {:+.4}, standard error {error:.4}",
            change.mean_delta
        );
    }
    Ok(())
}

#[test]
fn learns_the_two_best_arms_from_rewards_alone() -> Result<(), Box<dyn std::error::Error>> {
    let before = score(&QTable::default())?;
    assert!((0.46..0.54).contains(&before.mean_reward()));
    for seed in [3, 18, 37, 711] {
        let (table, _) = train(seed)?;
        let after = score(&table)?;
        assert!(after.mean_reward() > 0.86);
        let change = after.paired_rewards(&before)?;
        // Under the common draw the best arm can never turn a success into a failure.
        assert_eq!(change.lower, 0);
        assert!(change.standard_error.is_some_and(|e| e > 0.0 && e < 0.01));
        for state in [false, true] {
            let best = if state { 2 } else { 0 };
            for arm in [0, 1, 2] {
                if arm != best {
                    assert!(table.value(&state, &best) > table.value(&state, &arm));
                }
            }
        }
    }
    Ok(())
}
