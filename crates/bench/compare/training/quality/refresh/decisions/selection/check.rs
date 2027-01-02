//! Recompute decisions from legal scores using the public Rust models.

#[path = "../../../../../../../validation/examples/common/inventory.rs"]
mod inventory;

use arbolearn::rl::mdp::Mdp;
use arbolearn_envs::{CliffWalking, FrozenLake};
use std::{
    error::Error,
    io::{self, BufRead, BufWriter, Write},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const GAMMA: f64 = 0.95;

#[derive(Default)]
struct Metrics {
    actions: String,
    regret: f64,
    correct: usize,
    gap_error: f64,
    gaps: usize,
    agreement: f64,
    pairs: usize,
}

impl Metrics {
    fn add(&mut self, actions: &[usize], predicted: &mut [f64], truth: &mut [f64]) -> usize {
        // The first maximum wins in the recorded order, even if another action has a smaller physical index.
        let mut best = 0;
        for i in 0..actions.len() {
            if predicted[i] > predicted[best] {
                best = i;
            }
            for j in 0..i {
                let difference = truth[i] - truth[j];
                if difference.abs() > 1e-10 {
                    self.pairs += 1;
                    let delta = predicted[i] - predicted[j];
                    if delta == 0.0 {
                        self.agreement += 0.5;
                    } else if delta * difference > 0.0 {
                        self.agreement += 1.0;
                    }
                }
            }
        }
        let action = actions[best];
        self.actions
            .push(char::from_digit(action as u32, 10).expect("single digit"));
        let chosen = truth[best];
        predicted.sort_by(|a, b| b.total_cmp(a));
        truth.sort_by(|a, b| b.total_cmp(a));
        let loss = truth[0] - chosen;
        self.regret += loss;
        self.correct += usize::from(loss <= 1e-10);
        if actions.len() > 1 {
            self.gap_error += ((truth[0] - truth[1]) - (predicted[0] - predicted[1])).abs();
            self.gaps += 1;
        }
        action
    }
}

fn main() -> Result<()> {
    let models = [
        CliffWalking::default().model()?,
        FrozenLake::default().model()?,
        inventory::model()?,
    ];
    let mut optimal = Vec::new();
    for model in &models {
        optimal.push(model.value_iteration(GAMMA, 1e-13, 10_000)?.values);
    }
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut tokens = line.split_ascii_whitespace();
        let i = match tokens.next() {
            Some("cliff") => 0,
            Some("lake") => 1,
            Some("inventory") => 2,
            _ => return Err("unknown task".into()),
        };
        let model: &Mdp = &models[i];
        let mut choices = vec![None; model.states()];
        let mut metrics = Metrics::default();
        for (state, choice) in choices.iter_mut().enumerate() {
            let legal = model.legal(state).ok_or("unknown state")?;
            if legal.is_empty() {
                continue;
            }
            let mut actions = Vec::new();
            let mut prediction = Vec::new();
            let mut truth = Vec::new();
            for _ in legal {
                let action = tokens.next().ok_or("missing action")?.parse::<usize>()?;
                let value = tokens.next().ok_or("missing value")?.parse::<f64>()?;
                if !legal.contains(&action) || actions.contains(&action) || !value.is_finite() {
                    return Err("invalid menu or prediction".into());
                }
                actions.push(action);
                prediction.push(value);
                truth.push(model.action_value(state, action, GAMMA, &optimal[i])?);
            }
            *choice = Some(metrics.add(&actions, &mut prediction, &mut truth));
        }
        if tokens.next().is_some() {
            return Err("unexpected scores".into());
        }
        let n = metrics.actions.len() as f64;
        let values = model.evaluate_policy(&choices, GAMMA, 256)?;
        writeln!(
            out,
            "{} {} {} {} {} {} {}",
            metrics.actions,
            values.iter().sum::<f64>() / n,
            values[model.start()],
            metrics.correct as f64 / n,
            metrics.regret / n,
            metrics.agreement / metrics.pairs as f64,
            metrics.gap_error / metrics.gaps as f64
        )?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_maximum_pair_ties_and_singletons() {
        let mut m = Metrics::default();
        assert_eq!(m.add(&[2, 0, 1], &mut [7., 7., 4.], &mut [2., 3., 2.]), 2);
        assert_eq!(m.add(&[0], &mut [8.], &mut [3.]), 0);
        assert_eq!(m.actions, "20");
        assert_eq!((m.correct, m.gaps, m.pairs), (1, 1, 2));
        assert_eq!((m.regret, m.gap_error, m.agreement), (1., 1., 1.5));
    }
}
