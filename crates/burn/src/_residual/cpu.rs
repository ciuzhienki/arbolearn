//! Winograd F(2, 3) for small grids. The 16 transformed coordinates are separate matrix products. Each output tile contains two rows of two pixels.
//!
//! See Lavin and Gray, <https://arxiv.org/abs/1509.09308>, equations 5 to 8.
#![allow(clippy::indexing_slicing)]

use super::{Error, RESIDUAL_SCALE, ResidualConfig, ResidualNet, buffer};
use crate::_network::all_finite;
use rayon::prelude::*;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod narrow;
mod training;
pub(crate) use training::fit_cpu;

#[derive(Debug)]
struct Kernel {
    input: usize,
    weights: Vec<f32>,
}

// G times a three-element column.
fn filter([a, b, c]: [f32; 3]) -> [f32; 4] {
    [a, 0.5 * (a + b + c), 0.5 * (a - b + c), c]
}

impl Kernel {
    fn pack(input: usize, output: usize, source: &[f32]) -> Result<Self, Error> {
        let plane = input * output;
        let mut weights = buffer(plane, 16)?;
        for (index, k) in source.as_chunks::<9>().0.iter().enumerate() {
            let first: [[f32; 4]; 3] =
                std::array::from_fn(|i| filter([k[3 * i], k[3 * i + 1], k[3 * i + 2]]));
            for x in 0..4 {
                let col = filter([first[0][x], first[1][x], first[2][x]]);
                for (y, weight) in col.into_iter().enumerate() {
                    weights[(4 * y + x) * plane + (index % input) * output + index / input] =
                        weight;
                }
            }
        }
        if !all_finite(&weights) {
            return Err(Error::Output);
        }
        Ok(Self { input, weights })
    }
}

fn multiply(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    product::<false, false, false>(a, b, c, m, k, n);
}

// The two gradient operations use the same checked matrices, with one transposed operand.
fn product<const LEFT: bool, const RIGHT: bool, const ADD: bool>(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    assert_eq!(m.checked_mul(k), Some(a.len()));
    assert_eq!(k.checked_mul(n), Some(b.len()));
    assert_eq!(m.checked_mul(n), Some(c.len()));
    #[cfg(target_arch = "aarch64")]
    if !LEFT && !RIGHT && !ADD && k == 2 && m >= 16 {
        match n {
            4 => return narrow::stem::<4>(a, b, c),
            8 => return narrow::stem::<8>(a, b, c),
            16 => return narrow::stem::<16>(a, b, c),
            _ => {}
        }
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if !LEFT && !ADD && k == 16 && n == 16 && m >= 16 && narrow::square::<RIGHT>(a, b, c) {
        return;
    }
    crate::_matrix::product::<LEFT, RIGHT, ADD>(a, b, c, m, k, n);
}

/// Frozen spatial network for host inference. The precomputed filters can be shared by threads. Use [`ResidualNet::prepare_cpu`] to create a snapshot after fitting the model.
#[derive(Debug)]
pub struct CpuResidual {
    trunk: Trunk,
    head: Vec<f32>,
}

#[derive(Debug)]
struct Trunk {
    config: ResidualConfig,
    stem: Kernel,
    blocks: Vec<(Kernel, Kernel)>,
}

impl ResidualNet {
    /// Pack the filters for CPU inference. The snapshot owns a copy and will not see future updates.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coefficients and unavailable storage.
    pub fn prepare_cpu(&self) -> Result<CpuResidual, Error> {
        CpuResidual::from_weights(self.config, &self.export()?)
    }
}

impl Trunk {
    fn pack(config: ResidualConfig, weights: &[f32]) -> Result<(Self, &[f32]), Error> {
        config.check(weights)?;
        let [_, _, input] = config.image;
        let h = config.width;
        let mut tail = weights;
        let mut take = |channels| {
            let (layer, rest) = tail.split_at(9 * channels * h);
            tail = rest;
            Kernel::pack(channels, h, layer)
        };
        let stem = take(input)?;
        let mut blocks = Vec::new();
        for _ in 0..config.blocks {
            blocks.push((take(h)?, take(h)?));
        }
        Ok((
            Self {
                config,
                stem,
                blocks,
            },
            tail,
        ))
    }
}

impl CpuResidual {
    /// Prepare a snapshot from weights in [`ResidualNet::from_weights`] order.
    ///
    /// # Errors
    ///
    /// Rejects inconsistent dimensions, unavailable storage, and non-finite coefficients.
    pub fn from_weights(config: ResidualConfig, weights: &[f32]) -> Result<Self, Error> {
        let (trunk, tail) = Trunk::pack(config, weights)?;
        Ok(Self {
            trunk,
            head: super::head::pack(config, tail, false)?,
        })
    }

    /// Compute all logits and bounded values in observation order. Input features follow [`ResidualConfig::image`].
    ///
    /// # Errors
    ///
    /// Rejects incomplete grids, invalid features, work buffers too large to allocate, and non-finite scores.
    pub fn predict(&self, observations: &[f32]) -> Result<Vec<f32>, Error> {
        let c = self.trunk.config;
        let inputs = c.image.iter().product::<usize>();
        let outputs = c.actions + c.values;
        if !observations.len().is_multiple_of(inputs) || !all_finite(observations) {
            return Err(Error::Observation);
        }
        let rows = observations.len() / inputs;
        let mut result = buffer(rows, outputs)?;
        if rows > 0 {
            // For small grids, amortize the head product and give adjacent
            // transform planes different cache sets. Eleven grids with 512
            // tile channels use at most 352 KiB per transform buffer.
            let [r, w, input] = c.image;
            let tile_channels = r.div_ceil(2) * w.div_ceil(2) * input.max(c.width);
            let limit = if tile_channels <= 512 { 11 } else { 8 };
            let batch = rows.div_ceil(rayon::current_num_threads()).min(limit);
            observations
                .par_chunks(batch * inputs)
                .zip(result.par_chunks_mut(batch * outputs))
                .try_for_each(|(x, y)| self.run(x, y))?;
        }
        if !all_finite(&result) {
            return Err(Error::Output);
        }
        Ok(result)
    }

    fn run(&self, x: &[f32], y: &mut [f32]) -> Result<(), Error> {
        let c = self.trunk.config;
        let [r, w, input] = c.image;
        let h = c.width;
        let n = x.len() / (r * w * input);
        let tiles = n * r.div_ceil(2) * w.div_ceil(2);
        let mut scratch = Scratch {
            config: c,
            tiles,
            transformed: buffer(tiles, 16 * input.max(h))?,
            products: buffer(tiles, 16 * h)?,
        };
        let mut current = buffer(n, r * w * h)?;
        scratch.conv(&self.trunk.stem, x, &mut current, false);
        if !self.trunk.blocks.is_empty() {
            let mut hidden = buffer(n, r * w * h)?;
            for (first, second) in &self.trunk.blocks {
                scratch.conv(first, &current, &mut hidden, false);
                scratch.conv(second, &hidden, &mut current, true);
            }
        }
        let out = c.actions + c.values;
        multiply(&current, &self.head, y, n, r * w * h, out);
        for row in y.chunks_exact_mut(out) {
            for v in &mut row[c.actions..] {
                *v = v.tanh();
            }
        }
        Ok(())
    }
}

struct Scratch {
    config: ResidualConfig,
    tiles: usize,
    transformed: Vec<f32>,
    products: Vec<f32>,
}

impl Scratch {
    fn conv(&mut self, filter: &Kernel, x: &[f32], y: &mut [f32], skip: bool) {
        let input = filter.input;
        let features = &mut self.transformed[..16 * self.tiles * input];
        convolve::<true>(
            filter,
            x,
            features,
            &mut self.products,
            y,
            self.config,
            skip,
        );
    }
}

fn convolve<const FROZEN: bool>(
    filter: &Kernel,
    x: &[f32],
    features: &mut [f32],
    products: &mut [f32],
    y: &mut [f32],
    config: ResidualConfig,
    skip: bool,
) {
    let h = config.width;
    let shape = config.image;
    let tiles = products.len() / (16 * h);
    let input = filter.input;
    // Keep the tile loops for a single channel group constant on 8×8
    // boards. Only the geometry changes. Padding and summation order
    // stay in the same transforms as for other image sizes.
    let board = matches!(shape, [8, 8, _]);
    if board && input == 16 {
        transform::<16>(x, features, [8, 8, 16], tiles, 1);
    } else if board && input == 2 {
        transform::<2>(x, features, [8, 8, 2], tiles, 1);
    } else if input.is_multiple_of(16) {
        transform::<16>(x, features, shape, tiles, input / 16);
    } else if input.is_multiple_of(8) {
        transform::<8>(x, features, shape, tiles, input / 8);
    } else if input.is_multiple_of(4) {
        transform::<4>(x, features, shape, tiles, input / 4);
    } else if input.is_multiple_of(2) {
        transform::<2>(x, features, shape, tiles, input / 2);
    } else {
        transform::<1>(x, features, shape, tiles, input);
    }
    for ((a, b), out) in features
        .chunks_exact(tiles * input)
        .zip(filter.weights.chunks_exact(input * h))
        .zip(products.chunks_exact_mut(tiles * h))
    {
        // The extra small shapes are for frozen inference. The checked
        // product below also specializes 16 by 16 hidden layers.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if FROZEN && narrow::multiply(a, b, out, input, h) {
            continue;
        }
        multiply(a, b, out, tiles, input, h);
    }
    if board && h == 16 {
        inverse::<16>(products, y, [8, 8, 16], tiles, 1, skip);
    } else if h.is_multiple_of(16) {
        inverse::<16>(products, y, shape, tiles, h / 16, skip);
    } else if h.is_multiple_of(8) {
        inverse::<8>(products, y, shape, tiles, h / 8, skip);
    } else if h.is_multiple_of(4) {
        inverse::<4>(products, y, shape, tiles, h / 4, skip);
    } else {
        inverse::<1>(products, y, shape, tiles, h, skip);
    }
}

type Lane<const C: usize> = [f32; C];

// Apply B transposed down columns and across rows. Zero padding also deals with a final partial output tile.
#[inline(always)]
fn patch<const C: usize>([a, b, c, d]: [Lane<C>; 4]) -> [Lane<C>; 4] {
    let mut out = [[0.; C]; 4];
    for i in 0..C {
        out[0][i] = a[i] - c[i];
        out[1][i] = b[i] + c[i];
        out[2][i] = c[i] - b[i];
        out[3][i] = b[i] - d[i];
    }
    out
}

#[inline(always)]
fn transform<const C: usize>(
    x: &[f32],
    target: &mut [f32],
    [rows, cols, _]: [usize; 3],
    tiles: usize,
    groups: usize,
) {
    let source = x.as_chunks::<C>().0;
    let out = target.as_chunks_mut::<C>().0;
    let stride = tiles * groups;
    let mut tile = 0;
    for grid in source.chunks_exact(rows * cols * groups) {
        for top in (0..rows).step_by(2) {
            for left in (0..cols).step_by(2) {
                for g in 0..groups {
                    let mut block = [[[0.; C]; 4]; 4];
                    for (j, row) in block.iter_mut().enumerate() {
                        let r = (top + j).wrapping_sub(1);
                        if r < rows {
                            let mut line = [[0.; C]; 4];
                            for (k, v) in line.iter_mut().enumerate() {
                                let c = (left + k).wrapping_sub(1);
                                if c < cols {
                                    *v = grid[(r * cols + c) * groups + g];
                                }
                            }
                            *row = patch(line);
                        }
                    }
                    for j in 0..4 {
                        let col = patch([block[0][j], block[1][j], block[2][j], block[3][j]]);
                        for i in 0..4 {
                            out[(i * 4 + j) * stride + tile * groups + g] = col[i];
                        }
                    }
                }
                tile += 1;
            }
        }
    }
}

#[inline(always)]
fn recover<const C: usize>([a, b, c, d]: [Lane<C>; 4]) -> [Lane<C>; 2] {
    let mut out = [[0.; C]; 2];
    for i in 0..C {
        out[0][i] = (a[i] + b[i]) + c[i];
        out[1][i] = (b[i] - c[i]) - d[i];
    }
    out
}

#[inline(always)]
fn inverse<const C: usize>(
    x: &[f32],
    target: &mut [f32],
    [rows, cols, _]: [usize; 3],
    tiles: usize,
    groups: usize,
    skip: bool,
) {
    let source = x.as_chunks::<C>().0;
    let out = target.as_chunks_mut::<C>().0;
    let stride = tiles * groups;
    let mut tile = 0;
    for grid in out.chunks_exact_mut(rows * cols * groups) {
        for top in (0..rows).step_by(2) {
            for left in (0..cols).step_by(2) {
                for g in 0..groups {
                    let get = |k: usize| source[k * stride + tile * groups + g];
                    let columns: [[Lane<C>; 2]; 4] = std::array::from_fn(|j| {
                        recover([get(j), get(4 + j), get(8 + j), get(12 + j)])
                    });
                    for i in 0..(rows - top).min(2) {
                        let pair =
                            recover([columns[0][i], columns[1][i], columns[2][i], columns[3][i]]);
                        for (j, v) in pair.into_iter().take(cols - left).enumerate() {
                            let pixel = &mut grid[((top + i) * cols + left + j) * groups + g];
                            for c in 0..C {
                                let z = if skip {
                                    pixel[c] + RESIDUAL_SCALE * v[c]
                                } else {
                                    v[c]
                                };
                                pixel[c] = crate::_network::activation::relu(z);
                            }
                        }
                    }
                }
                tile += 1;
            }
        }
    }
}
