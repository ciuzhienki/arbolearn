//! Fit the same empirical models for all controllers. Only the writer receives exact action values.

use super::{POOL, Result};
use arbolearn::{
    rl::{
        mdp::{Branch, Mdp},
        planning::FiniteModel,
    },
    rng::Rng,
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use std::{rc::Rc, time::Instant};

const DISCOUNT: f64 = 0.9;
const DRAWS: usize = 16;
const OFFERS: usize = 32;
const STOCK: usize = 24;

pub struct Input {
    pub state: usize,
    pub seed: u64,
    pub q: Vec<f64>,
    pub r: Vec<f64>,
    pub model: Rc<FiniteModel>,
    pub blended: Rc<FiniteModel>,
}

pub struct Pool {
    pub inputs: Vec<Input>,
    pub labels: Vec<Vec<f64>>,
    pub observations: usize,
    pub fit_ns: u128,
}

fn contracts(rates: &[f64]) -> Result<Mdp> {
    let mut states = vec![
        (1..=rates.len())
            .map(|s| vec![Branch::new(1., s, 0.)])
            .collect(),
    ];
    for (i, &rate) in rates.iter().enumerate() {
        let mut state = vec![vec![Branch::new(1., i + 1, rate)]];
        state.resize_with(rates.len(), Vec::new);
        states.push(state);
    }
    Ok(Mdp::new(0, states)?)
}

fn inventory(rng: &mut Rng) -> Result<Mdp> {
    let weights = [(); 3].map(|()| 0.1 + rng.open01());
    let total = weights.iter().sum::<f64>();
    let mut states = Vec::new();
    for stock in 0..STOCK {
        let mut actions = Vec::new();
        for order in 0..STOCK {
            let available = (stock + order).min(STOCK - 1);
            let outcomes = [4, 11, 20]
                .into_iter()
                .zip(weights)
                .map(|(demand, weight)| {
                    let sold = available.min(demand);
                    let left = available - sold;
                    let reward = (sold as f64 - 0.45 * order as f64 - 0.12 * left as f64) / 23.;
                    Branch::new(weight / total, left, reward)
                });
            actions.push(outcomes.collect());
        }
        states.push(actions);
    }
    Ok(Mdp::new(0, states)?)
}

struct World {
    mdp: Mdp,
    rates: Vec<f64>,
}

impl World {
    fn new(task: &str, rng: &mut Rng) -> Result<Self> {
        let mut rates = Vec::new();
        let mdp = match task {
            "lake" => FrozenLake::default().model()?,
            "lake8" => FrozenLake::large().model()?,
            "cliff" => CliffWalking::slippery().model()?,
            "stock" => inventory(rng)?,
            "contracts" => {
                rates.extend((0..OFFERS).map(|_| rng.open01()));
                contracts(&rates)?
            }
            _ => return Err("unknown task".into()),
        };
        Ok(Self { mdp, rates })
    }

    fn sample(&self, rng: &mut Rng, observations: &mut usize) -> Result<Mdp> {
        if !self.rates.is_empty() {
            let fitted = self
                .rates
                .iter()
                .map(|&p| {
                    let hits = (0..DRAWS).filter(|_| rng.open01() < p).count();
                    hits as f64 / DRAWS as f64
                })
                .collect::<Vec<_>>();
            *observations += fitted.len() * DRAWS;
            return contracts(&fitted);
        }
        let mut states = Vec::new();
        for s in 0..self.mdp.states() {
            let mut actions = Vec::new();
            for a in 0..self.mdp.actions() {
                let mut row = Vec::new();
                if let Some(edges) = self.mdp.outcomes(s, a) {
                    let mut counts = vec![0; edges.len()];
                    for _ in 0..DRAWS {
                        let i = rng
                            .weighted_index(edges.iter().map(|e| e.probability))
                            .ok_or("invalid row")?;
                        *counts.get_mut(i).ok_or("invalid sample")? += 1;
                    }
                    *observations += DRAWS;
                    row.extend(edges.iter().zip(counts).map(|(&edge, hits)| Branch {
                        probability: f64::from(hits) / DRAWS as f64,
                        ..edge
                    }));
                }
                actions.push(row);
            }
            states.push(actions);
        }
        Ok(Mdp::new(self.mdp.start(), states)?)
    }
}

fn solve(mdp: &Mdp) -> Result<Vec<f64>> {
    let solution = mdp.value_iteration(DISCOUNT, 1e-12, 1024)?;
    if solution.residual > 1e-12 {
        return Err("value iteration did not converge".into());
    }
    Ok(solution.values)
}

fn row(mdp: &Mdp, state: usize, values: &[f64]) -> Result<Vec<f64>> {
    mdp.legal(state)
        .ok_or("invalid state")?
        .iter()
        .map(|&a| Ok(mdp.action_value(state, a, DISCOUNT, values)?))
        .collect()
}

pub fn standardize(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let deviation = (values.iter().map(|q| (q - mean).powi(2)).sum::<f64>() / n).sqrt();
    values
        .iter()
        .map(|q| {
            if deviation > 0. {
                (q - mean) / deviation
            } else {
                0.
            }
        })
        .collect()
}

fn priors(mdp: &Mdp, values: &[f64], other: Option<(&Mdp, &[f64])>) -> Result<Vec<Vec<f64>>> {
    (0..mdp.states())
        .map(|s| {
            let mut scores = row(mdp, s, values)?;
            if let Some((dynamics, estimates)) = other {
                for (q, r) in scores.iter_mut().zip(row(dynamics, s, estimates)?) {
                    *q = 0.5 * (*q + r);
                }
            }
            let mut weights = standardize(&scores);
            weights.iter_mut().for_each(|q| *q = q.exp());
            weights.resize(mdp.actions(), 0.);
            Ok(weights)
        })
        .collect()
}

impl Pool {
    pub fn draw(task: &str, seed: u64) -> Result<Self> {
        let mut pool = Self {
            inputs: Vec::new(),
            labels: Vec::new(),
            observations: 0,
            fit_ns: 0,
        };
        let mut rng = Rng::new(seed);
        let worlds = if task == "contracts" { POOL } else { 1 };
        for _ in 0..worlds {
            let world = World::new(task, &mut rng)?;
            let mut states = (0..world.mdp.states())
                .filter(|&s| world.mdp.legal(s).is_some_and(|a| a.len() > 1))
                .collect::<Vec<_>>();
            rng.shuffle(&mut states);
            states.truncate(POOL);
            let mut fits = Rng::new(rng.next_u64());
            let start = Instant::now();
            let transitions = world.sample(&mut fits, &mut pool.observations)?;
            let critic = solve(&world.sample(&mut fits, &mut pool.observations)?)?;
            let second = world.sample(&mut fits, &mut pool.observations)?;
            let estimates = solve(&second)?;
            let model = Rc::new(FiniteModel::with_policy(
                &transitions,
                DISCOUNT,
                &critic,
                &priors(&transitions, &critic, None)?,
            )?);
            let blended = Rc::new(FiniteModel::with_policy(
                &transitions,
                DISCOUNT,
                &critic,
                &priors(&transitions, &critic, Some((&second, &estimates)))?,
            )?);
            for &state in &states {
                pool.inputs.push(Input {
                    state,
                    seed: rng.next_u64(),
                    q: row(&transitions, state, &critic)?,
                    r: row(&second, state, &estimates)?,
                    model: Rc::clone(&model),
                    blended: Rc::clone(&blended),
                });
            }
            pool.fit_ns += start.elapsed().as_nanos();
            let optimal = solve(&world.mdp)?;
            for &state in &states {
                pool.labels.push(row(&world.mdp, state, &optimal)?);
            }
        }
        if pool.inputs.len() != POOL {
            return Err("incomplete pool".into());
        }
        Ok(pool)
    }
}
