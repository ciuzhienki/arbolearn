//! Matched inputs for the replay experiment and exact evaluation of frozen policies.

#[path = "../common/inventory.rs"]
mod inventory;

use super::{Actions, Collection, HORIZON, Obs, Result, Row, Table};
use arbolearn::{
    rl::{
        Policy, Runner, Transition,
        control::{self, EpsilonGreedy},
        mdp::Mdp,
    },
    rng::Rng,
    root::Rule,
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use std::num::NonZeroUsize;

pub(super) fn models() -> Result<[(&'static str, Mdp); 4]> {
    Ok([
        ("dry", FrozenLake::dry().model()?),
        ("ice", FrozenLake::default().model()?),
        ("slippery", CliffWalking::slippery().model()?),
        ("inventory", inventory::model()?),
    ])
}

pub(super) enum Source {
    Online(Runner<Mdp>, EpsilonGreedy),
    Coverage {
        task: Mdp,
        pairs: Vec<(usize, usize)>,
        rng: Rng,
    },
}

pub(super) fn source(model: &Mdp, mode: Collection, seed: u64) -> Result<(Source, u64)> {
    let mut rng = Rng::new(seed);
    Ok((Source::new(model, mode, rng.next_u64())?, rng.next_u64()))
}

impl Source {
    pub(super) fn new(model: &Mdp, mode: Collection, seed: u64) -> Result<Self> {
        if mode == Collection::Online {
            let runner =
                Runner::new(model.clone(), seed).with_time_limit(NonZeroUsize::try_from(HORIZON)?);
            return Ok(Self::Online(runner, EpsilonGreedy::new(0.15)?));
        }
        let mut pairs = Vec::new();
        for state in 0..model.states() {
            for &a in model.legal(state).ok_or("unknown state")? {
                pairs.push((state, a));
            }
        }
        if pairs.is_empty() {
            return Err("empty coverage stream".into());
        }
        Ok(Self::Coverage {
            task: model.clone(),
            pairs,
            rng: Rng::new(seed),
        })
    }

    pub(super) fn next(&mut self, table: &Table, index: usize) -> Result<Row> {
        self.next_with(table, index, |_, rule| Ok(rule))
            .map(|(row, _)| row)
    }

    // A reset may produce the observation inside Runner::step. Choose the behavior there and keep the sampled action's marginal probability.
    pub(super) fn next_with(
        &mut self,
        table: &Table,
        index: usize,
        mut choose: impl FnMut(
            &Obs,
            EpsilonGreedy,
        ) -> std::result::Result<EpsilonGreedy, control::Error>,
    ) -> Result<(Row, Option<f64>)> {
        let (observation, action, next, probability) = match self {
            Self::Online(runner, behavior) => {
                let row = runner.step(&mut |obs: &Obs, rng: &mut Rng| {
                    table.policy(choose(obs, *behavior)?).act(obs, rng)
                })?;
                (
                    row.observation,
                    row.action,
                    row.next,
                    Some(row.info.probability),
                )
            }
            Self::Coverage { task, pairs, rng } => {
                let slot = index % pairs.len();
                if slot == 0 {
                    rng.shuffle(pairs);
                }
                let &(state, action) = pairs.get(slot).ok_or("invalid coverage slot")?;
                let obs = Obs::new(state, task.legal(state).ok_or("missing legal actions")?);
                (obs, action, task.sample(state, action, rng)?, None)
            }
        };
        let row = Transition {
            observation,
            action,
            info: index,
            next,
        };
        Ok((row, probability))
    }
}

// Evaluate after training. Preserve every action so the exact return can be checked independently.
pub(super) fn score(task: &Mdp, table: &Table) -> Result<(f64, Actions)> {
    let mut policy = table.policy(Rule::Argmax);
    let mut rng = Rng::new(0);
    let mut actions = Vec::with_capacity(task.states());
    for state in 0..task.states() {
        let legal = task.legal(state).ok_or("missing state")?;
        actions.push(if legal.is_empty() {
            None
        } else {
            let action = policy.act(&Obs::new(state, legal), &mut rng)?.action;
            Some(action)
        });
    }
    let returns = task.evaluate_policy(&actions, 1., HORIZON)?;
    Ok((*returns.get(task.start()).ok_or("missing return")?, actions))
}

pub(super) fn encode(actions: &[Option<usize>]) -> Result<String> {
    actions
        .iter()
        .map(|&a| match a {
            Some(a) => {
                char::from_digit(a.try_into()?, 10).ok_or_else(|| "action exceeds one digit".into())
            }
            None => Ok('x'),
        })
        .collect()
}
