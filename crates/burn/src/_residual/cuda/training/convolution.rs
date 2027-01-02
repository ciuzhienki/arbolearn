//! Forward and reverse convolutions for a fixed batch. The whole step runs on one stream, so every operation can reuse the same temporary workspace.

use super::super::cache::{Bias, Forward};
use super::*;
use cudarc::cudnn::{ConvBackwardData, ConvBackwardFilter};

#[cfg(test)]
mod profile;

type Filter = cudnnConvolutionBwdFilterAlgo_t;
type Delta = cudnnConvolutionBwdDataAlgo_t;

enum InputGradient {
    Library(Delta),
    Board(board::Hidden),
    Tiles(tiles::Hidden),
}

enum Stem {
    Library(Filter),
    Rows(rows::Gradient),
}

enum Gradients {
    Tiled(filter::Fixed),
    Library { stem: Stem, hidden: Option<Filter> },
}

pub(super) struct Convolutions {
    pub plan: Plan,
    filters: Gradients,
    bias: Option<Bias>,
    block: Option<InputGradient>,
    scratch: CudaSlice<u8>,
}

impl Convolutions {
    pub fn new(
        model: &CudaResidual,
        n: usize,
        options: CudaFitOptions,
        custom: Compiled,
    ) -> Result<Self, Error> {
        let (rows, board) = match custom {
            Compiled::None => (None, None),
            Compiled::Rows(rows) => (Some(rows), None),
            Compiled::Board(board) => (None, Some(InputGradient::Board(board))),
            Compiled::Tiles(rows, tile) => (Some(rows), Some(InputGradient::Tiles(tile))),
        };
        let deterministic = options.deterministic;
        let plan = Plan::new(model, n)?;
        let winograd = model.mode == Mode::Winograd;
        let choose = |x, k: &Layer, hidden: bool| -> Result<_, Error> {
            let op = ConvBackwardFilter {
                conv: &model.conv,
                x,
                dw: &k.desc,
                dy: &plan.hidden,
            };
            let algorithm = if winograd && hidden {
                Filter::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED
            } else if deterministic {
                Filter::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1
            } else {
                op.pick_algorithm()
                    .map_err(|_| Error::Cuda("filter gradient selection"))?
            };
            let bytes = op
                .get_workspace_size(algorithm)
                .map_err(|_| Error::Cuda("filter gradient storage"))?;
            Ok((algorithm, bytes))
        };
        let mut required = plan.bytes;
        let filters = if let Some(fixed) = filter::Fixed::new(model, n, options)? {
            Gradients::Tiled(fixed)
        } else {
            let stem = if let Some(rows) = rows {
                Stem::Rows(rows)
            } else {
                let (op, bytes) = choose(&plan.input, &model.weights.stem, false)?;
                required = required.max(bytes);
                Stem::Library(op)
            };
            let hidden = if let Some((first, _)) = model.weights.blocks.first() {
                let (dw, size) = choose(&plan.hidden, first, true)?;
                required = required.max(size);
                Some(dw)
            } else {
                None
            };
            Gradients::Library { stem, hidden }
        };
        let block = if let Some(board) = board {
            Some(board)
        } else if let Some((first, _)) = model.weights.blocks.first() {
            let op = ConvBackwardData {
                conv: &model.conv,
                dx: &plan.hidden,
                w: &first.desc,
                dy: &plan.hidden,
            };
            let dx = if winograd {
                Delta::CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED
            } else if deterministic {
                Delta::CUDNN_CONVOLUTION_BWD_DATA_ALGO_1
            } else {
                op.pick_algorithm()
                    .map_err(|_| Error::Cuda("input gradient selection"))?
            };
            let work = op
                .get_workspace_size(dx)
                .map_err(|_| Error::Cuda("input gradient storage"))?;
            required = required.max(work);
            Some(InputGradient::Library(dx))
        } else {
            None
        };
        let scratch = model
            .stream
            .alloc_zeros(required)
            .map_err(|_| Error::Cuda("convolution gradient workspace"))?;
        Ok(Self {
            bias: plan.bias(model)?,
            plan,
            filters,
            block,
            scratch,
        })
    }

    pub fn uses_tiles(&self) -> bool {
        matches!(self.filters, Gradients::Tiled(_))
    }

    pub fn forward(
        &mut self,
        model: &CudaResidual,
        kernels: &Kernels,
        filter: &Layer,
        x: &Data,
        y: &mut Data,
        source: Source<'_>,
    ) -> Result<(), Error> {
        if !matches!(source, Source::Stem) {
            match &mut self.block {
                Some(InputGradient::Board(board)) => {
                    return board.forward(x, &filter.data, y, source);
                }
                Some(InputGradient::Tiles(tiles)) => {
                    return tiles.forward(x, &filter.data, y, source);
                }
                _ => {}
            }
        }
        Forward {
            model,
            plan: &self.plan,
            workspace: &mut self.scratch,
            bias: self.bias.as_ref(),
        }
        .run(filter, x, y, source, |grid, skip| {
            kernels.activate(&model.stream, grid, skip, x)
        })
    }

    pub fn backward(
        &mut self,
        conv: &ConvDescriptor<f32>,
        k: &Layer,
        state: &mut State,
        previous: Previous<'_>,
        scale: f32,
    ) -> Result<(), Error> {
        let p = &self.plan;
        let dy = &state.output;
        let (x, stem) = match previous {
            Previous::Features(x) => (x, true),
            Previous::Layer { x, dx } => {
                match self.block.as_mut().ok_or(Error::Dimensions)? {
                    InputGradient::Board(board) => board.reverse(dy, &k.data, dx, scale)?,
                    InputGradient::Tiles(tiles) => tiles.reverse(dy, &k.data, dx, scale)?,
                    InputGradient::Library(algo) => {
                        let op = ConvBackwardData {
                            conv,
                            dx: &p.hidden,
                            w: &k.desc,
                            dy: &p.hidden,
                        };
                        // SAFETY: Both gradients are disjoint full hidden grids and the current filter has matching channel counts. Update the weights only after this call. The scratch allocation covers the selected backward algorithm.
                        unsafe {
                            op.launch(*algo, Some(&mut self.scratch), (scale, 0.), dx, &k.data, dy)
                        }
                        .map_err(|_| Error::Cuda("input gradient"))?;
                    }
                }
                (x, false)
            }
        };
        debug_assert_eq!(state.moments.grad.len(), k.data.len());
        let (desc, algorithm) = match &mut self.filters {
            Gradients::Tiled(fixed) => {
                return fixed.run(x, dy, &mut state.moments.grad, scale);
            }
            Gradients::Library { stem: first, .. } if stem => match first {
                Stem::Library(op) => (&p.input, *op),
                Stem::Rows(rows) => {
                    debug_assert_eq!(scale, 1.);
                    return rows.run(x, dy, &mut state.moments.grad);
                }
            },
            Gradients::Library { hidden, .. } => (&p.hidden, hidden.ok_or(Error::Dimensions)?),
        };
        let op = ConvBackwardFilter {
            conv,
            x: desc,
            dw: &k.desc,
            dy: &p.hidden,
        };
        // SAFETY: The input is either the uploaded stem batch or a hidden grid paired with its descriptor. The derivative has the full hidden shape. A separate gradient buffer holds exactly one filter.
        unsafe {
            op.launch(
                algorithm,
                Some(&mut self.scratch),
                (scale, 0.),
                x,
                &mut state.moments.grad,
                dy,
            )
        }
        .map_err(|_| Error::Cuda("filter gradient"))
    }
}

pub(super) enum Previous<'a> {
    Features(&'a Data),
    Layer { x: &'a Data, dx: &'a mut Data },
}
