//! Run the dynamics and prediction layers of a frozen model inside the search kernel.

use crate::recurrent::{Parameters, Projections};
use crate::{Dynamics, Error, Recurrent, Request};
use arbolearn::rl::{
    Discrete,
    latent::{State, Weights},
};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// Only the hidden-to-hidden matrix uses tiles. Pack once when loading the network, preserving the order of every dot product. Store a final partial tile at its exact width. The action rows and heads never move.
pub(crate) const TILE: usize = 16;
// On Arm and x86, reusing each tile across pairs pays for interleaving independent trees even when an entire matrix still fits in L2.
pub(crate) const GROUP_AT: usize = if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
    96
} else {
    192
};
mod encode;
mod network;
pub use encode::History;
pub use network::LatentNetwork;
#[cfg(feature = "cuda")]
pub(crate) use network::inputs;
#[cfg(all(
    feature = "vector-tanh",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod activation;
#[cfg(all(
    feature = "vector-tanh",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use activation::apply as activate;
#[cfg(not(all(
    feature = "vector-tanh",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
use apply_action as activate;
#[cfg(all(
    all(
        feature = "vector-tanh",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ),
    feature = "cuda"
))]
mod activate {
    pub(super) use super::apply_action::expand;
}
mod heads;
mod turns;
use heads::compute as heads;
mod rows;
pub(crate) use rows::project_rows;

#[cfg(feature = "cuda")]
#[cube]
pub(crate) fn stride(h: usize, i: usize) -> usize {
    usize::min(TILE, h - (i / TILE) * TILE)
}

#[cfg(feature = "cuda")]
#[cube]
pub(crate) fn column(h: usize, i: usize) -> usize {
    1 + (i / TILE) * h * TILE + i % TILE
}

fn parameters(p: &[f32], h: usize, gamma: f64) -> Parameters {
    let alignment = if cfg!(target_arch = "x86_64") { 64 } else { 16 };
    let lanes = alignment / size_of::<f64>();
    let mut params = Vec::<f64>::with_capacity(p.len() + lanes);
    // The matrix follows the scalar discount. Align its first coordinate to a SIMD vector, preserving the order and stride of every tile.
    let next = params.as_ptr().align_offset(alignment);
    let start = if h >= TILE && next < lanes {
        (next + lanes - 1) % lanes
    } else {
        0
    };
    params.resize(start, 0.);
    params.push(gamma);
    let (matrix, tail) = p.split_at(h * h);
    for col in (0..h).step_by(TILE) {
        let end = (col + TILE).min(h);
        for row in matrix.chunks_exact(h) {
            params.extend(row[col..end].iter().copied().map(f64::from));
        }
    }
    params.extend(tail.iter().copied().map(f64::from));
    Parameters {
        storage: params,
        start,
    }
}

/// Recurrent dynamics for a pure Rust [`Weights`] snapshot. Use [`Recurrent::from_latent`] to prepare its parameters and masked inputs.
pub struct Latent;

impl Recurrent<Latent> {
    /// Encode real history on the host with [`Weights::encode`] or [`Weights::environment`]. Supply those states and their observed actions. Imagined decisions use the predicted actor and legal actions in multiplayer models. The parameters and states widen to double precision for search. For changing batches use [`LatentNetwork`] to pack the frozen parameters once.
    ///
    /// # Errors
    ///
    /// Rejects empty batches, invalid discounts, illegal or repeated slots, and observations from different snapshots. An empty action list represents a terminal with no further payoff.
    pub fn from_latent<U: arbolearn::utility::Utility>(
        weights: &Weights<U>,
        observations: &[Discrete<State<U>, usize>],
        gamma: f64,
    ) -> Result<Self, Error> {
        LatentNetwork::new(weights, gamma)?.prepare(observations)
    }
}

impl<F> Recurrent<Latent, F> {
    /// On CPU, group simultaneous projections across independent trees (`true`) or finish one tree at a time (`false`). Automatic grouping starts at width 96 on AArch64 and x86-64. Other CPUs start at width 192. Both schedules keep the order of each dot product.
    ///
    /// Grouping needs at least 16 coordinates, projection storage, and multiple trees on the same worker. Otherwise search uses the ordinary tree loop. A final tile can have fewer than 16 coordinates. This setting leaves CUDA execution unchanged.
    #[must_use]
    pub fn with_grouped_projections(mut self, enabled: bool) -> Self {
        self.grouped = Some(enabled);
        self
    }

    /// Reuse the matrix product shared by sibling actions for up to the first `limit` nodes of each tree. Zero disables reuse. Each entry costs eight bytes per hidden coordinate. A one-step horizon needs at most one entry per tree. By default the CPU uses up to 128 entries and 256 KiB per tree, skipping short vectors at deeper horizons. Set the limit before uploading to CUDA.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] unless a single-player [`Recurrent::from_latent`] layout was used.
    pub fn with_projection_limit(mut self, limit: usize) -> Result<Self, Error> {
        *self.projection_limit.as_mut().ok_or(Error::Config)? = Projections::Limit(limit);
        Ok(self)
    }
}

// The optional CPU mode rounds each multiply-add once. All grouping schedules, including incomplete tiles, must use the same operation.
#[inline(always)]
fn product(x: f64, weight: f64, sum: f64) -> f64 {
    if cfg!(feature = "fused-projections") {
        x.mul_add(weight, sum)
    } else {
        sum + x * weight
    }
}

// A tile keeps sixteen output coordinates in registers while streaming contiguous weights. The same order also works on CUDA (two 8-wide blocks).
#[inline(always)]
fn tiled(matrix: &[f64], parent: &[f64], child: &mut [f64]) {
    let tiles = matrix.chunks_exact(TILE * parent.len());
    let (full, tail) = child.as_chunks_mut::<TILE>();
    if !tail.is_empty() {
        rows::short(tiles.remainder(), parent, tail);
    }
    for (dst, tile) in full.iter_mut().zip(tiles) {
        let mut sums = *dst;
        for (&x, row) in parent.iter().zip(tile.as_chunks::<TILE>().0) {
            for i in 0..TILE {
                sums[i] = product(x, row[i], sums[i]);
            }
        }
        *dst = sums;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn tiled_avx(matrix: &[f64], parent: &[f64], child: &mut [f64]) {
    tiled(matrix, parent, child);
}

#[cfg(all(target_arch = "x86_64", feature = "fused-projections"))]
#[target_feature(enable = "avx,fma")]
fn tiled_fma(matrix: &[f64], parent: &[f64], child: &mut [f64]) {
    tiled(matrix, parent, child);
}

fn accumulate(matrix: &[f64], parent: &[f64], child: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", feature = "fused-projections"))]
    if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma") {
        // SAFETY: The runtime checks cover the features of the specialized loop.
        return unsafe { tiled_fma(matrix, parent, child) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") {
        // SAFETY: The runtime check verifies AVX support before entering the specialized function. All memory access uses the same safe slices.
        return unsafe { tiled_avx(matrix, parent, child) };
    }
    tiled(matrix, parent, child);
}

// Every action from a given state shares the bias and hidden-to-hidden product.
pub(crate) fn project(weights: &[f64], parent: &[f64], child: &mut [f64], a: usize) {
    let h = parent.len();
    let bias = 1 + (h + a) * h;
    child.copy_from_slice(&weights[bias..bias + h]);
    accumulate(&weights[1..1 + h * h], parent, child);
}

#[cfg_attr(feature = "cuda", cube)]
#[cfg_attr(
    all(feature = "vector-tanh", target_arch = "aarch64"),
    allow(dead_code)
)]
fn apply_action(weights: &[f64], child: &mut [f64], k: usize) {
    let h = child.len();
    let action = 1 + (h + k) * h;
    for i in 0..h {
        child[i] = (child[i] + weights[action + i]).tanh();
    }
}

// In device code one thread owns a tree. Accumulate several outputs at once to reuse each read of the parent. A scalar tail handles arbitrary widths.
#[cfg(feature = "cuda")]
pub(crate) mod project {
    use super::*;
    // CubeCL resolves project::expand for the device and project() on the host. The compiler can still vectorize the host path with CUDA enabled.
    const LANES: usize = 8;
    pub(crate) use compute::expand;
    #[cube]
    pub(crate) fn compute(weights: &[f64], parent: &[f64], child: &mut [f64], a: usize) {
        let h = parent.len();
        let blocks = h / LANES;
        for block in 0..blocks {
            let i = block * LANES;
            let bias = 1 + (h + a) * h + i;
            let mut x = Array::<f64>::new(LANES);
            #[unroll]
            for q in 0..LANES {
                x[q] = weights[bias + q];
            }
            let step = stride(h, i);
            let start = column(h, i);
            for j in 0..h {
                let w = start + j * step;
                let u = parent[j];
                #[unroll]
                for q in 0..LANES {
                    x[q] += u * weights[w + q];
                }
            }
            #[unroll]
            for q in 0..LANES {
                child[i + q] = x[q];
            }
        }
        for i in blocks * LANES..h {
            let mut x = weights[1 + (h + a) * h + i];
            let step = stride(h, i);
            let start = column(h, i);
            for j in 0..h {
                x += parent[j] * weights[start + j * step];
            }
            child[i] = x;
        }
    }
}

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for Latent {
    fn step(
        request: Request,
        weights: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        if reward.len() > 1 {
            turns::predict(request, weights, parent, child, reward, value, priors)
        } else {
            predict(
                request, weights, parent, child, reward, value, priors, false, false,
            )
        }
    }
}

#[cfg_attr(feature = "cuda", cube)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict(
    request: Request,
    weights: &[f64],
    parent: &[f64],
    child: &mut [f64],
    reward: &mut [f64],
    value: &mut [f64],
    priors: &mut [f64],
    projected: bool,
    pruned: bool,
) -> (usize, f64) {
    let h = parent.len();
    let a = priors.len();
    let k = request.action;
    let width = 3 * a + 1;
    let head = 1 + (h + a + 1) * h;
    let bias = head + h * width;
    let mut discount = 0.0_f64;
    if k < a
        && weights.len() == bias + width
        && child.len() == h
        && reward.len() == 1
        && value.len() == 1
    {
        let mut r = weights[bias + a + 1 + k];
        let mut logit = weights[bias + 2 * a + 1 + k];
        for j in 0..h {
            let start = head + j * width;
            r += parent[j] * weights[start + a + 1 + k];
            logit += parent[j] * weights[start + 2 * a + 1 + k];
        }
        reward[0] = r;
        discount += weights[0] / (1.0 + (-logit).exp());
        if discount > 0.0 {
            // The action is one-hot, so only its row of the dynamics matrix contributes.
            if !projected {
                project(weights, parent, child, a);
            }
            activate(weights, child, k);
            if pruned {
                let mut v = weights[bias + a];
                for j in 0..h {
                    v += child[j] * weights[head + j * width + a];
                }
                value[0] = v;
            } else {
                value[0] = heads(weights, head, &*child, priors);
                if !crate::nn::exponentiate(priors, false) {
                    discount = -1.0;
                }
            }
        }
    } else {
        discount = -1.0;
    }
    (0usize, discount)
}

#[test]
fn packed_dynamics_preserve_every_coordinate_and_bias() {
    for h in (1..=33).chain([63, 64, 121, 127, 128, 129, 160, 163, 255, 256]) {
        let a = 3;
        let p = (0..(h + a + 1) * h)
            .map(|j| ((j * 19 % 71) as f32 - 37.) * 0.003)
            .collect::<Vec<_>>();
        let params = parameters(&p, h, 0.9);
        assert_eq!(params.len(), p.len() + 1);
        assert_eq!(params[0], 0.9);
        if h >= TILE {
            let alignment = if cfg!(target_arch = "x86_64") { 64 } else { 16 };
            assert_eq!(params[1..].as_ptr().align_offset(alignment), 0);
        }
        let parent = (0..h).map(|i| (i as f64 * 1.7).sin()).collect::<Vec<_>>();
        let mut expected = p[(h + a) * h..]
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        let mut portable = expected.clone();
        let mut actual = vec![f64::NAN; h];
        for (row, x) in p.chunks_exact(h).zip(&parent) {
            for (s, &w) in expected.iter_mut().zip(row) {
                if cfg!(feature = "fused-projections") {
                    *s = x.mul_add(f64::from(w), *s);
                } else {
                    *s += x * f64::from(w);
                }
            }
        }
        {
            tiled(&params[1..1 + h * h], &parent, &mut portable);
            assert_eq!(portable, expected);
            let mut timed = p[(h + a) * h..]
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<_>>();
            accumulate(&params[1..1 + h * h], &parent, &mut timed);
            assert_eq!(timed, expected);
        }
        for k in 0..a {
            project(&params, &parent, &mut actual, a);
            apply_action(&params, &mut actual, k);
            for (i, (&s, &x)) in expected.iter().zip(&actual).enumerate() {
                assert_eq!(x, (s + f64::from(p[(h + k) * h + i])).tanh());
            }
        }
    }
}

#[test]
fn sharing_the_projection_cannot_change_the_search() {
    use crate::{Config, Root, RootPolicy};
    for width in [16, 21, 95, 96, 97, 191, 192, 257] {
        let shape = arbolearn::rl::latent::Shape::gated(3, width, 4).unwrap();
        let data = (0..shape.parameters())
            .map(|i| (i as f32 * 0.17).cos() * 0.141)
            .collect();
        let weights = Weights::new(shape, data).unwrap();
        let states = (0..6)
            .map(|i| {
                let x = weights.encode(&[i as f32, 1., -0.25], None).unwrap();
                Discrete::new(x, (0..i.min(4)).collect::<Vec<_>>())
            })
            .collect::<Vec<_>>();
        let roots = (0..23)
            .map(|i| {
                let mut root = Root::new(i % states.len());
                root.budget = Some((i * 29 % 71) as u32);
                root
            })
            .collect::<Vec<_>>();
        let mut model = Recurrent::from_latent(&weights, &states, 0.96).unwrap();
        for max_depth in [Some(1), Some(3), None] {
            for root in [None, Some(RootPolicy::Interior)] {
                let cfg = Config {
                    root,
                    max_depth,
                    budget: 65,
                    trace_decay: 0.625,
                    search_single_action: true,
                    ..Config::default()
                };
                model = model.with_projection_limit(0).unwrap();
                let expected = model.search(&roots, cfg).unwrap();
                for limit in [1, 8, usize::MAX] {
                    model = model
                        .with_projection_limit(limit)
                        .unwrap()
                        .with_grouped_projections(true);
                    let cached = model.search_parallel(&roots, cfg, 2).unwrap();
                    assert_eq!(cached, expected);
                    if limit == 8 {
                        model = model.with_grouped_projections(false);
                        assert_eq!(model.search(&roots, cfg).unwrap(), expected);
                    }
                }
            }
        }
    }
}
