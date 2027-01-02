//! The same rules, masks, and optional trained evaluator at the root and every expansion.
use super::{Dynamics, Edge, Prediction, Request, Result, State, Table};
use arbolearn_device::nn;
#[cfg(feature = "cuda")]
use cubecl::prelude::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct Weights {
    inputs: usize,
    hidden: usize,
    outputs: usize,
    data: Vec<f64>,
}

pub(super) fn weights() -> Result<Vec<f64>> {
    let Some(path) = super::device_setting("WEIGHTS") else {
        return Ok(Vec::new());
    };
    let w: Weights = if path == "-" {
        serde_json::from_reader(std::io::stdin().lock())?
    } else {
        serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(path)?))?
    };
    if w.inputs != 2
        || w.outputs != 4
        || w.hidden == 0
        || w.hidden.checked_mul(7).and_then(|n| n.checked_add(4)) != Some(w.data.len())
        || !w.data.iter().all(|x| x.is_finite())
    {
        return Err("expected a two-input, four-output ReLU network".into());
    }
    eprintln!("Learned evaluator, {} hidden units", w.hidden);
    Ok(w.data)
}

// Features are [stones / 16, player]. Scores use the fixed player order.
// Negative priors mask slots. Terminal nodes bypass the network.
#[cfg_attr(feature = "cuda", cube)]
#[allow(clippy::indexing_slicing, clippy::len_zero)]
fn evaluate(weights: &[f64], features: &[f64], value: &mut [f64], prior: &mut [f64]) -> bool {
    let stones = features[0] * 16.0;
    let mut ok = true;
    if stones == 0.0 {
        value[0] = 2.0 * features[1] - 1.0;
        value[1] = 1.0 - 2.0 * features[1];
    } else {
        if weights.len() > 0 {
            ok = nn::mlp(weights, features, prior, value);
            let peak = prior[0].max(prior[1]);
            prior[0] = (prior[0] - peak).exp();
            prior[1] = (prior[1] - peak).exp();
        } else {
            prior[0] = 1.0;
            prior[1] = 1.0;
        }
        if stones == 1.0 {
            prior[0] = 1.0;
            prior[1] = -1.0;
        }
    }
    ok
}

pub(super) fn models(weights: &[f64]) -> Result<(Table, Vec<Prediction>)> {
    let mut states = Vec::new();
    let mut initial = Vec::new();
    for stones in 0..16 {
        for player in 0..2 {
            let state = vec![stones as f64 / 16.0, player as f64];
            let mut value = vec![0.0; 2];
            let mut prior = [-1.0; 2];
            if !evaluate(weights, &state, &mut value, &mut prior) {
                return Err("invalid learned prediction".into());
            }
            let priors = prior.map(|w| (w >= 0.0).then_some(w));
            states.push(State {
                player,
                chance: false,
                value: value.clone(),
                actions: priors
                    .iter()
                    .enumerate()
                    .map(|(a, p)| {
                        p.map(|prior| Edge {
                            child: 2 * (stones - a - 1) + 1 - player,
                            prior,
                            reward: vec![0.0; 2],
                            discount: 1.0,
                        })
                    })
                    .collect(),
            });
            initial.push(Prediction {
                player,
                chance: false,
                state,
                value,
                priors: priors.to_vec(),
            });
        }
    }
    Ok((Table::new(&states)?, initial))
}

pub(super) struct TakeAway;

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for TakeAway {
    #[allow(clippy::indexing_slicing)]
    fn step(
        request: Request,
        parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        _reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
    ) -> (usize, f64) {
        child[0] = parent[0] - (request.action as f64 + 1.0) / 16.0;
        child[1] = 1.0 - parent[1];
        let ok = evaluate(parameters, &*child, value, prior);
        (child[1] as usize, if ok { 1.0 } else { -1.0 })
    }
}
