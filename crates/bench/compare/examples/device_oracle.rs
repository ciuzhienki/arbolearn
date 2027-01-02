//! Export one transition table and Rust ModelSearch results for python/device_oracle.py.

use arbolearn::game::GeneralSum;
use arbolearn::model::{self, Evaluator, Input, ModelSearch, Prediction, Transition};
use arbolearn::search::{Config, Error, Interior, Noise, RootPolicy, Spec, Transform};
use serde::Serialize;
use serde_json::json;

const POSITIONS: usize = 48;
const ACTIONS: usize = 4;
const BUDGET: u32 = 37;
type Value = GeneralSum<3>;

#[derive(Serialize)]
struct State {
    player: u8,
    chance: bool,
    value: [f64; 3],
    legal: [bool; ACTIONS],
    priors: [u8; ACTIONS],
    child: [usize; ACTIONS],
    reward: [[f64; 3]; ACTIONS],
    discount: [f64; ACTIONS],
}

fn state(i: usize) -> State {
    // Include cycles, consecutive chance nodes, terminal roots, and forced roots.
    State {
        player: (i % 3) as u8,
        chance: i % 5 < 2,
        value: std::array::from_fn(|p| ((i * 11 + p * 5) % 19) as f64 / 8.0 - 1.0),
        legal: match i % 11 {
            0 => [false; ACTIONS],
            1 => [false, true, false, false],
            2..=5 => [true, false, true, true],
            _ => [true; ACTIONS],
        },
        priors: if i % 11 <= 5 {
            [2, 4, 1, 1]
        } else {
            [1, 2, 4, 1]
        },
        child: std::array::from_fn(|a| (5 * i + 7 * a + 1) % POSITIONS),
        reward: std::array::from_fn(|a| {
            std::array::from_fn(|p| ((i + a * 3 + p * 5) % 13) as f64 / 8.0 - 0.75)
        }),
        discount: std::array::from_fn(|a| ((i + a) % 5) as f64 / 4.0),
    }
}

struct Model<'a> {
    states: &'a [State],
    stochastic: bool,
}

impl Model<'_> {
    fn prediction(&self, handle: usize) -> Prediction<usize, usize, Value> {
        let s = &self.states[handle];
        let value = GeneralSum(s.value);
        let actions: Vec<_> = (0..ACTIONS).filter(|&a| s.legal[a]).collect();
        if actions.is_empty() {
            Prediction::Terminal(value)
        } else if self.stochastic && s.chance {
            Prediction::Chance {
                handle,
                value,
                outcomes: actions
                    .into_iter()
                    .map(|a| (a, f64::from(s.priors[a])))
                    .collect(),
            }
        } else {
            Prediction::Decision {
                handle,
                player: s.player,
                value,
                priors: actions.iter().map(|&a| f32::from(s.priors[a])).collect(),
                actions,
            }
        }
    }

    fn run(
        &mut self,
        i: usize,
        config: Config,
        candidates: Option<u32>,
        budget: u32,
        excluded: [bool; ACTIONS],
    ) -> Result<serde_json::Value, Error> {
        let mut search = ModelSearch::new(&self.prediction(i), config)?;
        search.begin(Spec {
            noise: Noise::Zero,
            exclude: (0..ACTIONS).filter(|&a| excluded[a]).collect(),
            root: candidates
                .map_or_else(|| RootPolicy::adaptive(budget), RootPolicy::from_candidates),
            ..Spec::halving(budget)
        })?;
        model::single(&mut search, self, 1, || false)?;
        let out = search.outcome();
        let mut visits = [0; ACTIONS];
        let mut improved = [0.0; ACTIONS];
        let mut qvalues = [[0.0; 3]; ACTIONS];
        for stats in out.actions() {
            visits[stats.action] = stats.visits;
            improved[stats.action] = stats.improved;
            if let Some(q) = stats.value {
                qvalues[stats.action] = q.0;
            }
        }
        Ok(json!({
            "action": out.played_action().map_or(-1, |a| a as i32),
            "visits": visits,
            "improved": improved,
            "value": out.value().0,
            "policy_value": out.policy_value().map(|v| v.0),
            "qvalues": qvalues,
        }))
    }
}

impl Evaluator<usize, usize, Value> for Model<'_> {
    fn evaluate(
        &mut self,
        batch: &[&Input<usize, usize>],
        out: &mut Vec<Transition<usize, usize, Value>>,
    ) {
        for input in batch {
            let state = &self.states[input.parent];
            let a = input.action;
            out.push(Transition {
                reward: GeneralSum(state.reward[a]),
                discount: state.discount[a],
                child: self.prediction(state.child[a]),
            });
        }
    }
}

fn main() -> Result<(), Error> {
    let states: Vec<_> = (0..POSITIONS).map(state).collect();
    // A stride of 17 covers every count through the ceiling and mixes long and short rows.
    let budgets: Vec<_> = (0..POSITIONS as u32)
        .map(|i| (i * 17 + 5) % (BUDGET + 1))
        .collect();
    // Exercise all 16 masks three times with different legal sets, players, and budgets.
    let exclusions: Vec<[bool; ACTIONS]> = (0..POSITIONS)
        .map(|i| std::array::from_fn(|a| i & (1 << a) != 0))
        .collect();
    println!(
        "{}",
        json!({"version": 3, "states": states, "row_budgets": budgets, "exclude": exclusions})
    );
    for stochastic in [false, true] {
        let mut model = Model {
            states: &states,
            stochastic,
        };
        for (rule, interior) in [
            ("tracking", Interior::Tracking),
            (
                "puct",
                Interior::Puct {
                    c: 1.25,
                    fpu: 0.2,
                    loss: None,
                },
            ),
            ("uct", Interior::Uct { c: 2.0 }),
        ] {
            for (scale, transform) in [
                ("standardized", Transform::Standardized),
                ("gumbel", Transform::Gumbel),
            ] {
                let config = Config {
                    interior,
                    transform,
                    ..Config::default()
                };
                for (variable, candidates) in [
                    (false, Some(0)),
                    (false, Some(3)),
                    (true, Some(0)),
                    (true, Some(3)),
                    (true, None),
                ] {
                    for masked in [false, true] {
                        let results = budgets
                            .iter()
                            .enumerate()
                            .map(|(i, &n)| {
                                let budget = if variable { n } else { BUDGET };
                                let excluded = if masked {
                                    exclusions[i]
                                } else {
                                    [false; ACTIONS]
                                };
                                model.run(i, config, candidates, budget, excluded)
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        println!(
                            "{}",
                            json!({
                                "stochastic": stochastic,
                                "variable": variable,
                                "masked": masked,
                                "options": {"budget": BUDGET, "candidates": candidates, "rule": rule, "transform": scale},
                                "results": results
                            })
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
