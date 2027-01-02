//! Immutable training rows and the small buffers reset before each replay.

use super::*;
use crate::_adam::correction;
use std::sync::Arc;

pub(super) struct Inputs {
    pub data: Data,
    pub losses: Data,
    pub step: CudaSlice<u32>,
    pub n: u32,
    pub paired: u32,
    pub inputs: u32,
    pub actions: u32,
    pub values: u32,
    pub stride: u32,
    pub steps: u32,
}

#[derive(Clone, Copy)]
pub(super) struct Shape {
    n: usize,
    width: usize,
    paired: bool,
}

impl Shape {
    pub fn new(c: ResidualConfig, batches: &[Encoded]) -> Result<Self, Error> {
        let first = batches.first().ok_or(Error::EmptyBatch)?;
        let width = c
            .image
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or(Error::Dimensions)?;
        let n = first.n;
        let size = n.checked_mul(width).ok_or(Error::Dimensions)?;
        let len = first.features.len();
        let paired = len != size;
        if size == 0 || (paired && size.checked_mul(2) != Some(len)) {
            return Err(Error::Dimensions);
        }
        Ok(Self { n, width, paired })
    }

    pub fn rows(self) -> usize {
        // The corresponding feature count fit, with at least one feature per row.
        self.n * (1 + usize::from(self.paired))
    }
}

impl Inputs {
    pub fn new(
        model: &CudaResidual,
        batches: &[Encoded],
        rates: &[f32],
        shape: Shape,
    ) -> Result<Self, Error> {
        let c = model.config;
        let Shape { n, width, paired } = shape;
        let len = shape.rows() * width;
        let size = |count: usize| n.checked_mul(count).ok_or(Error::Dimensions);
        let policies = size(c.actions)?;
        let values = size(c.values)?;
        // A fixed stride lets graph replays use a different mixture at
        // each update. An ordinary schedule keeps the old payload size.
        let mixed = batches.iter().any(|b| b.root_values.is_some());
        if mixed && !paired {
            return Err(Error::Dimensions);
        }
        let extra = if mixed {
            values.checked_add(1).ok_or(Error::Dimensions)?
        } else {
            0
        };
        let stride = len
            .checked_add(size(c.actions + c.values)?)
            .and_then(|x| x.checked_add(extra))
            .and_then(|x| x.checked_add(3))
            .ok_or(Error::Dimensions)?;
        // All kernel indices, including the offset after the last row, must fit in 32 bits.
        let total = batches
            .len()
            .checked_mul(stride)
            .filter(|&v| v <= u32::MAX as usize)
            .ok_or(Error::Dimensions)?;
        let mut data = Vec::new();
        data.try_reserve_exact(total)
            .map_err(|_| Error::Dimensions)?;
        for (index, (b, &rate)) in batches.iter().zip(rates).enumerate() {
            if b.n != n
                || b.inputs != width
                || b.features.len() != len
                || b.illegal.len() != policies
                || b.probabilities.len() != policies
                || b.values.len() != values
            {
                return Err(Error::Dimensions);
            }
            model.mode.append_inputs(c, &b.features, &mut data);
            for ((legal, policy), target) in b
                .illegal
                .chunks_exact(c.actions)
                .zip(b.probabilities.chunks_exact(c.actions))
                .zip(b.values.chunks_exact(c.values))
            {
                data.extend(
                    legal
                        .iter()
                        .zip(policy)
                        .map(|(&blocked, &p)| if blocked { -1. } else { p }),
                );
                data.extend_from_slice(target);
            }
            if let Some(root) = &b.root_values {
                if root.labels.len() != values {
                    return Err(Error::Dimensions);
                }
                data.extend_from_slice(&root.labels);
                data.push(root.weight);
            } else if mixed {
                data.extend(std::iter::repeat_n(0., extra));
            }
            let (scale, eps) = correction(index + 1)?;
            // Graph replays share the kernel arguments. Keep the learning
            // rate beside the bias corrections indexed by the device step.
            data.extend([scale, eps, rate]);
        }
        if data.len() != total {
            return Err(Error::Dimensions);
        }
        let stream = &model.stream;
        Ok(Self {
            data: stream
                .clone_htod(&data)
                .map_err(|_| Error::Cuda("training data upload"))?,
            losses: allocate(stream, n * batches.len())?,
            step: stream
                .alloc_zeros(1)
                .map_err(|_| Error::Cuda("batch index allocation"))?,
            n: n as u32,
            paired: u32::from(paired),
            inputs: len as u32,
            actions: c.actions as u32,
            values: c.values as u32,
            stride: stride as u32,
            steps: batches.len() as u32,
        })
    }

    pub fn read(&self, stream: &Arc<CudaStream>) -> Result<Vec<f32>, Error> {
        let step = stream
            .clone_dtoh(&self.step)
            .map_err(|_| Error::Cuda("reading the update count"))?;
        if step != [self.steps] {
            return Err(Error::Cuda("checking the update count"));
        }
        let data = stream
            .clone_dtoh(&self.losses)
            .map_err(|_| Error::Cuda("reading losses"))?;
        let losses = data
            .chunks_exact(self.n as usize)
            .map(|row| row.iter().sum::<f32>())
            .collect::<Vec<_>>();
        if losses.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteLoss);
        }
        Ok(losses)
    }
}

pub(super) fn allocate(stream: &Arc<CudaStream>, n: usize) -> Result<Data, Error> {
    stream
        .alloc_zeros(n)
        .map_err(|_| Error::Cuda("training buffer allocation"))
}

pub(super) struct Moments {
    pub first: Data,
    pub second: Data,
    pub grad: Data,
}

impl Moments {
    pub fn new(stream: &Arc<CudaStream>, n: usize, tied: bool) -> Result<Self, Error> {
        let independent = if tied {
            n / crate::_residual::square::VIEWS
        } else {
            n
        };
        Ok(Self {
            first: allocate(stream, independent)?,
            second: allocate(stream, independent)?,
            grad: allocate(stream, n)?,
        })
    }

    pub fn clear(&mut self, stream: &Arc<CudaStream>) -> Result<(), Error> {
        stream
            .memset_zeros(&mut self.first)
            .and_then(|()| stream.memset_zeros(&mut self.second))
            .map_err(|_| Error::Cuda("resetting Adam moments"))
    }
}

pub(super) fn upload(model: &mut CudaResidual, weights: &[f32]) -> Result<(), Error> {
    let c = model.config;
    c.check(weights)?;
    let mut tail = weights;
    let stream = &model.stream;
    let mut layer = |k: &mut Layer, input: usize| -> Result<(), Error> {
        let (source, rest) = tail.split_at(k.data.len());
        tail = rest;
        let packed = model.mode.kernel(source, input)?;
        stream
            .memcpy_htod(packed.as_ref(), &mut k.data)
            .map_err(|_| Error::Cuda("resetting filter weights"))
    };
    let parameters = Weights::edit(&mut model.weights)?;
    layer(&mut parameters.stem, c.image[2])?;
    for (a, b) in &mut parameters.blocks {
        layer(a, c.width)?;
        layer(b, c.width)?;
    }
    stream
        .memcpy_htod(&model.mode.head(c, tail)?, &mut parameters.head)
        .map_err(|_| Error::Cuda("resetting output weights"))
}

pub(super) fn export(model: &CudaResidual) -> Result<Vec<f32>, Error> {
    let c = model.config;
    let mut result = Vec::with_capacity(c.parameters()?);
    let mut layer = |k: &Layer, input: usize| -> Result<(), Error> {
        let data = model
            .stream
            .clone_dtoh(&k.data)
            .map_err(|_| Error::Cuda("reading fitted filters"))?;
        if model.mode == Mode::Winograd {
            result.extend_from_slice(&data);
            return Ok(());
        }
        for row in data.chunks_exact(input * 9) {
            for i in 0..input {
                result.extend(row.iter().skip(i).step_by(input).copied());
            }
        }
        Ok(())
    };
    layer(&model.weights.stem, c.image[2])?;
    for (a, b) in &model.weights.blocks {
        layer(a, c.width)?;
        layer(b, c.width)?;
    }
    let heads = model
        .stream
        .clone_dtoh(&model.weights.head)
        .map_err(|_| Error::Cuda("reading fitted heads"))?;
    crate::_residual::head::append(c, &heads, model.mode == Mode::Winograd, &mut result)?;
    c.check(&result)?;
    Ok(result)
}
