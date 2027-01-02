//! Recorded transitions, exact action labels and policy evaluation.
//! The optional comparison reads the data without generating a second MDP.

use super::{Method, Result, Spec};
use arbolearn::{
    rl::{
        Discrete, End, Step,
        mdp::{Branch, Mdp},
    },
    rng::Rng,
    root::Rule,
};
use arbolearn_burn::{DqnConfig, dqn::Row};
use arbolearn_envs::{CliffWalking, FrozenLake};
use serde::{Deserialize, Serialize};

#[cfg(feature = "cpu")]
#[path = "study.rs"]
pub(super) mod study;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    #[default]
    Lake,
    Cliff,
    Inventory,
}

impl Task {
    fn model(self) -> Result<Mdp> {
        Ok(match self {
            Self::Lake => FrozenLake::default().model()?,
            Self::Cliff => CliffWalking::default().model()?,
            Self::Inventory => inventory()?,
        })
    }
}

// Capacity limits the order quantity. Unsatisfied demand leaves the
// system. Demand is independent of the stock carried into each day.
fn inventory() -> Result<Mdp> {
    const CAPACITY: usize = 12;
    let states = (0..=CAPACITY)
        .map(|stock| {
            (0..=4)
                .map(|order| {
                    let ready = stock + order;
                    if ready > CAPACITY {
                        return Vec::new();
                    }
                    [0.1, 0.25, 0.35, 0.2, 0.1]
                        .into_iter()
                        .enumerate()
                        .map(|(demand, probability)| {
                            let sold = ready.min(demand);
                            let left = ready - sold;
                            let cost = 0.55 * order as f64
                                + 0.15 * left as f64
                                + 0.3 * (demand - sold) as f64
                                + if order > 0 { 0.2 } else { 0. };
                            Branch::new(probability, left, sold as f64 - cost)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    Ok(Mdp::new(CAPACITY / 2, states)?)
}

#[derive(Clone, Copy, Serialize)]
#[cfg_attr(test, derive(Debug, PartialEq))]
struct Sample {
    state: usize,
    action: usize,
    next: usize,
    reward: f32,
    discount: f32,
    target: f32,
}

#[derive(Serialize)]
pub struct Problem {
    pub spec: Spec,
    pub features: Vec<Vec<f32>>,
    pub legal: Vec<Vec<usize>>,
    pub live: Vec<usize>,
    samples: Vec<Sample>,
    #[serde(skip)]
    model: Mdp,
    #[serde(skip)]
    optimal: Vec<f64>,
}

type View<'a> = Discrete<&'a [f32], usize>;

impl Problem {
    pub fn new(spec: Spec) -> Result<Self> {
        let model = spec.task.model()?;
        let mut rng = Rng::new(spec.seed);
        let mut legal = Vec::new();
        let mut live = Vec::new();
        let mut pairs = Vec::new();
        let mut features = Vec::new();
        for s in 0..model.states() {
            let mut slots = model.legal(s).ok_or("missing legal row")?.to_vec();
            rng.shuffle(&mut slots);
            if !slots.is_empty() {
                live.push(s);
            }
            pairs.extend(slots.iter().map(|&a| (s, a)));
            legal.push(slots);
            // A dense, reproducible feature map with one coordinate per
            // state. Every framework receives the exact same f32 bits.
            features.push(
                (0..model.states())
                    .map(|i| {
                        if i == s {
                            1.
                        } else {
                            (0.25 * (rng.open01() - 0.5)) as f32
                        }
                    })
                    .collect(),
            );
        }
        let gamma = spec.gamma;
        let optimal = model.value_iteration(gamma, 1e-10, 10_000)?.values;
        let count = spec.batch.checked_mul(spec.steps).ok_or("too many rows")?;
        let mut samples = Vec::with_capacity(count);
        while samples.len() < count {
            rng.shuffle(&mut pairs);
            for &(state, action) in pairs.iter().take(count - samples.len()) {
                let outcomes = model.outcomes(state, action).ok_or("missing outcomes")?;
                let index = rng
                    .weighted_index(outcomes.iter().map(|o| o.probability))
                    .ok_or("invalid probability")?;
                let edge = outcomes.get(index).ok_or("outcome index")?;
                let terminal = model.legal(edge.next).ok_or("missing next row")?.is_empty();
                let target = model.action_value(state, action, gamma, &optimal)?;
                samples.push(Sample {
                    state,
                    action,
                    next: edge.next,
                    reward: edge.reward as f32,
                    discount: if terminal {
                        0.
                    } else {
                        (gamma * edge.discount) as f32
                    },
                    target: target as f32,
                });
            }
        }
        Ok(Self {
            spec,
            features,
            legal,
            live,
            samples,
            model,
            optimal,
        })
    }

    pub fn input_width(&self) -> usize {
        self.model.states()
    }
    pub fn output_width(&self) -> usize {
        self.model.actions()
    }

    pub fn config(&self) -> DqnConfig {
        use arbolearn_burn::dqn::Rule as Selector;
        DqnConfig {
            rule: if self.spec.method == Method::Dqn {
                Selector::Dqn
            } else {
                Selector::Double
            },
            // The records already include gamma, rounded once to f32.
            gamma: 1.,
            learning_rate: self.spec.rate,
            sync_every: self.spec.sync,
        }
    }

    pub fn observations(&self) -> Result<Vec<View<'_>>> {
        self.live.iter().map(|&s| self.view(s)).collect()
    }

    fn view(&self, s: usize) -> Result<View<'_>> {
        Ok(Discrete::new(
            self.features.get(s).ok_or("feature index")?.as_slice(),
            self.legal.get(s).ok_or("mask index")?.clone(),
        ))
    }

    pub fn rows(&self) -> Result<Vec<Row<&[f32], ()>>> {
        self.samples
            .iter()
            .map(|t| {
                let successor = self.view(t.next)?;
                let end = if successor.actions.is_empty() {
                    End::Terminated
                } else {
                    End::Continuing
                };
                Ok(Row {
                    observation: self.view(t.state)?,
                    action: t.action,
                    next: Step {
                        observation: successor,
                        end,
                        reward: f64::from(t.reward),
                        discount: f64::from(t.discount),
                    },
                    info: (),
                })
            })
            .collect()
    }

    pub fn targets(&self) -> Vec<f64> {
        self.samples.iter().map(|t| f64::from(t.target)).collect()
    }

    fn policy(&self, predictions: &[Vec<f64>]) -> Result<Vec<Option<usize>>> {
        if predictions.len() != self.live.len() {
            return Err("wrong observation count".into());
        }
        let mut policy = vec![None; self.model.states()];
        let mut rng = Rng::new(0);
        for (&s, values) in self.live.iter().zip(predictions) {
            let obs = self.view(s)?;
            let selected = obs.choose_with(values, Rule::Argmax, &mut rng)?.action;
            *policy.get_mut(s).ok_or("missing policy row")? = Some(selected);
        }
        Ok(policy)
    }

    pub fn changes(&self, before: &[Vec<f64>], after: &[Vec<f64>]) -> Result<serde_json::Value> {
        let old = self.policy(before)?;
        let new = self.policy(after)?;
        let initial = old
            .iter()
            .map(|a| {
                if a.is_some() {
                    1. / self.live.len() as f64
                } else {
                    0.
                }
            })
            .collect::<Vec<_>>();
        let difference =
            self.model
                .compare_policies_from(&initial, &old, &new, self.spec.gamma, 256)?;
        let mut states = Vec::new();
        for (s, ((from, to), effect)) in old.iter().zip(&new).zip(&difference.states).enumerate() {
            if from != to {
                states.push(serde_json::json!({
                    "state":s,"old":from,"new":to,
                    "visits":effect.discounted_visits,"contribution":effect.contribution
                }));
            }
        }
        Ok(serde_json::json!({
            "mean_delta":difference.change(),"residual":difference.residual(),"states":states
        }))
    }

    pub fn score(&self, predictions: &[Vec<f64>]) -> Result<Quality> {
        let policy = self.policy(predictions)?;
        let gamma = self.spec.gamma;
        let mut squared = 0.;
        let mut slots = 0;
        for (&s, values) in self.live.iter().zip(predictions) {
            let obs = self.view(s)?;
            for (&a, &q) in obs.actions.iter().zip(values) {
                let exact = self.model.action_value(s, a, gamma, &self.optimal)?;
                squared += (q - exact).powi(2);
                slots += 1;
            }
        }
        let returns = self.model.evaluate_policy(&policy, gamma, 256)?;
        let start = *returns.get(self.model.start()).ok_or("missing start")?;
        let mut sum = 0.;
        for &s in &self.live {
            sum += *returns.get(s).ok_or("missing state")?;
        }
        Ok(Quality {
            start,
            mean: sum / self.live.len() as f64,
            q_rmse: (squared / f64::from(slots)).sqrt(),
        })
    }
}

#[derive(Debug, Serialize)]
pub struct Quality {
    pub start: f64,
    pub mean: f64,
    pub q_rmse: f64,
}
