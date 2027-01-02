//! Multiplayer head of the packed latent model. A real observation
//! supplies its own actor and mask. Only imagined states use these heads.

use super::{Parameters, Request};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// Imagined turns read all hidden features but only a subset of the
// outputs. Pack one neuron at a time, with its bias first. This layout
// also keeps the snapshot's accumulation order on both backends.
#[allow(clippy::indexing_slicing)]
pub(super) fn parameters(
    data: &[f32],
    h: usize,
    a: usize,
    width: usize,
    gamma: f64,
    sum: Option<f64>,
) -> Parameters {
    let mut storage = Vec::with_capacity(data.len() + 3);
    storage.push(gamma);
    let (dynamics, head) = data.split_at((h + a + 1) * h);
    for (layer, n) in [(dynamics, h), (head, width)] {
        let (matrix, bias) = layer.split_at(layer.len() - n);
        for (slot, &b) in bias.iter().enumerate() {
            storage.push(f64::from(b));
            storage.extend(matrix.chunks_exact(n).map(|row| f64::from(row[slot])));
        }
    }
    storage.extend([f64::from(sum.is_some()), sum.unwrap_or(0.)]);
    Parameters { storage, start: 0 }
}

// Products of widened f32 coordinates are exact. Round once before
// adding in f32 so a fused multiply-add cannot change an actor tie
// or remove an action whose legality logit cancels to exactly zero.
#[cfg_attr(feature = "cuda", cube)]
fn dot(weights: &[f64], state: &[f64], base: usize) -> f32 {
    let mut x = weights[base] as f32;
    for j in 0..state.len() {
        x += (state[j] * weights[base + 1 + j]) as f32;
    }
    x
}

#[cfg_attr(feature = "cuda", cube)]
fn score(weights: &[f64], state: &[f64], head: usize, slot: usize) -> f64 {
    dot(weights, state, head + (state.len() + 1) * slot) as f64
}

#[cfg_attr(feature = "cuda", cube)]
fn imagine(weights: &[f64], parent: &[f64], child: &mut [f64], a: usize, k: usize) -> bool {
    let h = parent.len();
    let mut valid = true;
    for j in 0..h {
        let base = 1 + j * (1 + h + a);
        let z = dot(weights, parent, base) + weights[base + 1 + h + k] as f32;
        valid = valid && z.abs() <= f32::MAX;
        // Round the activation once to the snapshot precision. Calling
        // the native f32 tanh on each backend can change the next mask.
        let activated = (z as f64).tanh() as f32;
        child[j] = activated as f64;
    }
    valid
}

// Project value and reward into the same fixed player coordinates as
// Utility::from_estimates. Independent utilities retain every estimate.
#[cfg_attr(feature = "cuda", cube)]
fn coordinates(weights: &[f64], state: &[f64], head: usize, start: usize, out: &mut [f64]) {
    let n = out.len();
    let end = weights.len();
    let fixed = weights[end - 2] == 1.0;
    let sum = weights[end - 1];
    let mut mean = 0.0_f64;
    for i in 0..n {
        let x = score(weights, state, head, start + i);
        out[i] = x;
        if fixed {
            mean += x / n as f64;
        }
    }
    if fixed {
        let shift = sum / n as f64 - mean;
        for i in 0..n {
            out[i] += shift;
        }
        if n == 2 && sum == 0.0 {
            out[1] = -out[0];
        }
    }
}

// Use the same slot-order tie breaking and fallback as
// State::predicted_actions. Illegal slots keep the kernel's -1 mask
// and never contribute to the softmax peak.
#[cfg_attr(feature = "cuda", cube)]
fn support(weights: &[f64], state: &[f64], head: usize, width: usize, priors: &mut [f64]) -> bool {
    let a = priors.len();
    let mut best = 0usize;
    let mut largest = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut live = false;
    let mut valid = true;
    for k in 0..a {
        let legal = score(weights, state, head, width - a + k);
        valid = valid && legal.abs() <= f64::MAX;
        if k == 0 || legal > largest {
            best = k;
            largest = legal;
        }
        if legal >= 0.0 {
            let x = score(weights, state, head, k);
            valid = valid && x.abs() <= f64::MAX;
            if !live || x > peak {
                peak = x;
            }
            live = true;
            priors[k] = x;
        } else {
            // A finite f32 logit can never collide with this sentinel.
            priors[k] = -f64::MAX;
        }
    }
    if largest < 0.0 {
        priors[best] = 0.0;
        peak = 0.0;
    }
    for k in 0..a {
        let x = priors[k];
        if x <= -f64::MAX {
            priors[k] = -1.0;
        } else {
            priors[k] = (x - peak).exp();
        }
    }
    valid
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn predict(
    request: Request,
    weights: &[f64],
    parent: &[f64],
    child: &mut [f64],
    reward: &mut [f64],
    value: &mut [f64],
    priors: &mut [f64],
) -> (usize, f64) {
    let h = parent.len();
    let p = reward.len();
    let a = priors.len();
    let k = request.action;
    // Shape::heads in the core snapshot stores rewards action-major,
    // followed by continuations, actor logits and legality logits.
    let rewards = a + p;
    let continuation = rewards + p * a;
    let actors = continuation + a;
    let width = actors + p + a;
    let head = 1 + (h + a + 1) * h;
    let mut actor = 0usize;
    let mut discount = 0.0_f64;
    if k < a && child.len() == h && value.len() == p && weights.len() == head + (h + 1) * width + 2
    {
        coordinates(weights, parent, head, rewards + p * k, reward);
        let logit = score(weights, parent, head, continuation + k);
        discount += weights[0] / (1.0 + (-logit).exp());
        if logit.abs() > f64::MAX {
            discount = -1.0;
        }
        if discount > 0.0 {
            let evolved = imagine(weights, parent, child, a, k);
            coordinates(weights, &*child, head, a, value);
            let mut best = 0.0_f64;
            let mut valid = true;
            for i in 0..p {
                let x = score(weights, &*child, head, actors + i);
                valid = valid && x.abs() <= f64::MAX;
                if i == 0 || x > best {
                    actor = i;
                    best = x;
                }
            }
            let legal = support(weights, &*child, head, width, priors);
            if !evolved || !valid || !legal {
                discount = -1.0;
            }
        }
    } else {
        discount = -1.0;
    }
    (actor, discount)
}
