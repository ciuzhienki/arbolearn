//! Cooperative expansion. The traversal uses one shared implementation
//! for the validated latent network and user-supplied warp predictions.
use super::Dims;
use crate::cuda::WarpDynamics;
use crate::nn::{column, stride};
use crate::{Request, StateScalar};
use cubecl::prelude::*;

#[cube]
pub(crate) trait Step<S: StateScalar>: Send + Sync + 'static {
    fn expand(
        d: Dims,
        request: Request,
        row: usize,
        parent: usize,
        leaf: usize,
        weights: &[S],
        latent: &mut [S],
        scratch: &mut [S],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
        cache: bool,
        reuse: bool,
    ) -> (usize, f64, bool, bool);
}

pub(crate) struct User<M>(std::marker::PhantomData<M>);

#[cube]
impl<S: StateScalar, M: WarpDynamics<S>> Step<S> for User<M> {
    fn expand(
        d: Dims,
        request: Request,
        row: usize,
        parent: usize,
        leaf: usize,
        weights: &[S],
        latent: &mut [S],
        scratch: &mut [S],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
        _cache: bool,
        _reuse: bool,
    ) -> (usize, f64, bool, bool) {
        let h = latent.len() / d.edges;
        let at = row * h;
        let p = row * d.p;
        let a = row * d.a;
        let lane = UNIT_POS_PLANE as usize;
        let mut j = lane;
        while j < h {
            scratch[at + j] = S::from_int(0);
            j += 32;
        }
        let mut k = lane;
        while k < d.p {
            reward[p + k] = 0.;
            value[p + k] = 0.;
            k += 32;
        }
        let mut i = lane;
        while i < d.a {
            prior[a + i] = -1.;
            i += 32;
        }
        sync_plane();
        let (actor, discount) = M::predict_warp(
            request,
            weights,
            &latent[parent * h..parent * h + h],
            &mut scratch[at..at + h],
            &mut reward[p..p + d.p],
            &mut value[p..p + d.p],
            &mut prior[a..a + d.a],
        );
        sync_plane();
        // Validate even a horizon leaf. User predictions have no range
        // proof, and a single bad lane invalidates the whole expansion.
        let mut valid = true;
        let mut index = lane;
        while index < h {
            let x = scratch[at + index];
            valid = valid && x >= S::min_value() && x <= S::max_value();
            if leaf < d.edges {
                latent[leaf * h + index] = x;
            }
            index += 32;
        }
        let failures = plane_ballot(!valid);
        sync_plane();
        (actor, discount, failures.extract(0usize) == 0, false)
    }
}

pub(crate) struct Projected;

#[cube]
impl Step<f64> for Projected {
    fn expand(
        d: Dims,
        request: Request,
        row: usize,
        parent: usize,
        leaf: usize,
        weights: &[f64],
        latent: &mut [f64],
        scratch: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
        cache: bool,
        reuse: bool,
    ) -> (usize, f64, bool, bool) {
        let disc = transition(
            d,
            row,
            parent,
            if leaf < d.edges { leaf } else { d.edges + row },
            request.action,
            weights,
            latent,
            reward,
            value,
            prior,
            scratch,
            cache,
            reuse,
        );
        let pruned = leaf >= d.edges && !d.single;
        if UNIT_POS_PLANE == 0 {
            if !pruned {
                let mut peak = prior[row * d.a];
                for i in 1..d.a {
                    peak = peak.max(prior[row * d.a + i]);
                }
                for i in 0..d.a {
                    let at = row * d.a + i;
                    prior[at] = if disc > 0.0 {
                        (prior[at] - peak).exp()
                    } else {
                        -1.0
                    };
                }
            }
            if disc == 0.0 {
                value[row] = 0.0;
            }
        }
        (0usize, disc, true, pruned)
    }
}

// Only Recurrent::from_latent enables the projected transition, with
// one player, bounded hidden coordinates and f32 weights widened to f64.
#[cube]
fn transition(
    d: Dims,
    row: usize,
    parent: usize,
    leaf: usize,
    action: usize,
    weights: &[f64],
    latent: &mut [f64],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
    projections: &mut [f64],
    cache: bool,
    reuse: bool,
) -> f64 {
    let h = latent.len() / (d.edges + if d.edges < d.n { d.b } else { 0usize });
    let a = d.a;
    let width = 3 * a + 1;
    let head = 1 + (h + a + 1) * h;
    let bias = head + h * width;
    if reuse {
        let mut i = UNIT_POS_PLANE as usize;
        while i < h {
            let product = projections[parent * h + i];
            latent[leaf * h + i] = (product + weights[1 + (h + action) * h + i]).tanh();
            i += 32;
        }
    } else {
        // Use independent accumulators within each lane on wide layers. Each half warp reads contiguous weights for every input coordinate.
        // Each complete group spans eight full tiles. Only the last
        // partial group can have a short tile.
        let step = crate::nn::_latent::TILE;
        let spacing = 32 * h;
        let groups = h / 128;
        for group in 0..groups {
            let base = group * 128 + UNIT_POS_PLANE as usize;
            let mut sums = Array::<f64>::new(4usize);
            #[unroll]
            for q in 0..4usize {
                sums[q] = weights[1 + (h + a) * h + base + 32 * q];
            }
            let offset = column(h, base);
            for j in 0..h {
                let x = latent[parent * h + j];
                let first = offset + j * step;
                #[unroll]
                for q in 0..4usize {
                    sums[q] += x * weights[first + spacing * q];
                }
            }
            #[unroll]
            for q in 0..4usize {
                let i = base + 32 * q;
                if cache {
                    projections[parent * h + i] = sums[q];
                }
                latent[leaf * h + i] = (sums[q] + weights[1 + (h + action) * h + i]).tanh();
            }
        }
        let mut i = groups * 128 + UNIT_POS_PLANE as usize;
        while i < h {
            let mut x = weights[1 + (h + a) * h + i];
            let step = stride(h, i);
            let start = column(h, i);
            for j in 0..h {
                x += latent[parent * h + j] * weights[start + j * step];
            }
            if cache {
                projections[parent * h + i] = x;
            }
            latent[leaf * h + i] = (x + weights[1 + (h + action) * h + i]).tanh();
            i += 32;
        }
    }
    sync_plane();
    // The temporary horizon slot has no outgoing edges. Keep the
    // value, reward and discount dot products in their original order.
    let start = if leaf >= d.edges && !d.single {
        a
    } else {
        0usize
    };
    let mut col = start + UNIT_POS_PLANE as usize;
    let mut discount = 0.0_f64;
    while col < a + 3 {
        let mut input = leaf;
        let mut k = col;
        if col > a {
            input = parent;
            k = a + 1 + action + (col - a - 1) * a;
        }
        let mut output = weights[bias + k];
        for j in 0..h {
            output += latent[input * h + j] * weights[head + j * width + k];
        }
        if col < a {
            prior[row * a + col] = output;
        } else if col == a {
            value[row] = output;
        } else if col == a + 1 {
            reward[row] = output;
        } else {
            discount = weights[0] / (1.0 + (-output).exp());
        }
        col += 32;
    }
    sync_plane();
    // The predictor uses the unrounded discount to detect termination.
    // Round it only when the other transition planes enter the tree.
    // Exactly one lane produced this scalar. All other lanes hold zero.
    plane_sum(discount)
}
