//! Launch the scalar operations on the same stream as the convolutions. Every argument is a device buffer owned by the fit, a scalar width or offset, or a float.

use super::{
    Compiled, CudaResidual, CudaSlice, Custom, Data, Error, Inputs, Moments, board, rows, tiles,
};
use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};

pub(super) struct Kernels {
    load: CudaFunction,
    residual: CudaFunction,
    gate: CudaFunction,
    objective: CudaFunction,
    update: CudaFunction,
    update_square: CudaFunction,
    replicate: CudaFunction,
    advance: CudaFunction,
    sample: CudaFunction,
    validate: CudaFunction,
}

fn launch(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Kernels {
    #[cfg(test)]
    pub(super) fn new(stream: &super::Arc<CudaStream>) -> Result<Self, Error> {
        Ok(Self::compile(stream, Custom::None)?.0)
    }

    pub(super) fn compile(
        stream: &super::Arc<CudaStream>,
        grid: Custom,
    ) -> Result<(Self, Compiled), Error> {
        let mut source = crate::_residual::cuda_training_source();
        match grid {
            Custom::None => {}
            Custom::Rows(grid) => source.push_str(&grid.source()),
            Custom::Board(grid) => source.push_str(&grid.source()),
            Custom::Tiles(grid, _) => {
                source.push_str(&grid.source());
                source.push_str(include_str!("tiles.cu"));
            }
        }
        use crate::_cuda_module::Source;
        static SOURCE: Source = Source::new("residual training");
        let get = SOURCE.kernels(stream, &source)?;
        let custom = match grid {
            Custom::None => Compiled::None,
            Custom::Rows(grid) => {
                Compiled::Rows(rows::Gradient::new(grid, get("row_grad")?, stream))
            }
            Custom::Tiles(grid, n) => Compiled::Tiles(
                rows::Gradient::new(grid, get("row_grad")?, stream),
                tiles::Hidden::new(
                    n,
                    get("tile_filters")?,
                    get("tile_hidden")?,
                    get("tile_reverse")?,
                    stream,
                )?,
            ),
            Custom::Board(grid) => Compiled::Board(board::Hidden::new(
                grid,
                get("board_hidden")?,
                get("board_reverse")?,
                stream,
            )),
        };
        Ok((
            Self {
                load: get("load_batch")?,
                validate: get("validate_fit")?,
                residual: get("residual")?,
                gate: get("gate")?,
                objective: get("objective")?,
                update: get("update")?,
                update_square: get("update_square")?,
                replicate: get("replicate")?,
                advance: get("advance")?,
                sample: get("sample_weights")?,
            },
            custom,
        ))
    }

    pub(super) fn load(&self, s: &CudaStream, d: &Inputs, x: &mut Data) -> Result<(), Error> {
        let len = d.inputs;
        debug_assert_eq!(len as usize, x.len());
        // SAFETY: The validated schedule stores steps contiguous rows of stride floats, each starting with `len` inputs. The kernel checks the current step and element.
        unsafe {
            s.launch_builder(&self.load)
                .arg(&d.data)
                .arg(&d.step)
                .arg(x)
                .arg(&len)
                .arg(&d.stride)
                .arg(&d.steps)
                .launch(launch(len))
        }
        .map_err(|_| Error::Cuda("gathering a training batch"))?;
        Ok(())
    }

    pub(super) fn validate(
        &self,
        model: &CudaResidual,
        invalid: &mut CudaSlice<u32>,
    ) -> Result<(), Error> {
        let stream = &model.stream;
        stream
            .memset_zeros(invalid)
            .map_err(|_| Error::Cuda("resetting validation flag"))?;
        let filters = std::iter::once(&model.weights.stem)
            .chain(model.weights.blocks.iter().flat_map(|(a, b)| [a, b]));
        for weights in filters
            .map(|w| &w.data)
            .chain(std::iter::once(&model.weights.head))
        {
            let n = u32::try_from(weights.len()).map_err(|_| Error::Dimensions)?;
            // SAFETY: Each grid reads exactly one weight buffer and
            // atomically marks the same dedicated word on the fit stream.
            unsafe {
                stream
                    .launch_builder(&self.validate)
                    .arg(weights)
                    .arg(&mut *invalid)
                    .arg(&n)
                    .launch(launch(n))
            }
            .map_err(|_| Error::Cuda("validating fitted weights"))?;
        }
        let flag = stream
            .clone_dtoh(invalid)
            .map_err(|_| Error::Cuda("reading validation flag"))?;
        if flag != [0] {
            return Err(Error::Output);
        }
        Ok(())
    }

    pub(super) fn activate(
        &self,
        s: &CudaStream,
        y: &mut Data,
        skip: Option<&Data>,
        fallback: &Data,
    ) -> Result<(), Error> {
        let len = y.len() as u32;
        let apply = u32::from(skip.is_some());
        debug_assert!(skip.is_none_or(|v| v.len() == y.len()));
        // SAFETY: The active grids are separate, aligned device allocations
        // with `len` floats. The kernel skips the unused fallback operand
        // and accesses a partial group only through scalar indices.
        unsafe {
            s.launch_builder(&self.residual)
                .arg(y)
                .arg(skip.unwrap_or(fallback))
                .arg(&len)
                .arg(&apply)
                .launch(launch(len.div_ceil(4)))
        }
        .map_err(|_| Error::Cuda("activating a residual block"))?;
        Ok(())
    }

    pub(super) fn gate(
        &self,
        s: &CudaStream,
        y: &mut Data,
        dy: &Data,
        skip: Option<&Data>,
    ) -> Result<(), Error> {
        let len = y.len() as u32;
        let apply = u32::from(skip.is_some());
        debug_assert_eq!(y.len(), dy.len());
        debug_assert!(skip.is_none_or(|v| v.len() == y.len()));
        // SAFETY: Each grid is a full, aligned device allocation. Only
        // the activation is writable. The kernel reads and overwrites
        // each group once and checks the tail one scalar at a time.
        unsafe {
            s.launch_builder(&self.gate)
                .arg(y)
                .arg(dy)
                .arg(skip.unwrap_or(dy))
                .arg(&len)
                .arg(&apply)
                .launch(launch(len.div_ceil(4)))
        }
        .map_err(|_| Error::Cuda("backpropagating through ReLU"))?;
        Ok(())
    }

    pub(super) fn objective(
        &self,
        s: &CudaStream,
        d: &mut Inputs,
        y: &mut Data,
    ) -> Result<(), Error> {
        let config = LaunchConfig {
            grid_dim: (d.n, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        debug_assert_eq!(
            y.len(),
            (d.n * (1 + d.paired) * (d.actions + d.values)) as usize
        );
        // SAFETY: Each warp owns one policy row, the corresponding value columns, and one loss. Inputs::new checked the lengths of both output layouts and all 32-bit offsets.
        unsafe {
            s.launch_builder(&self.objective)
                .arg(&d.data)
                .arg(&d.step)
                .arg(y)
                .arg(&mut d.losses)
                .arg(&d.stride)
                .arg(&d.inputs)
                .arg(&d.steps)
                .arg(&d.n)
                .arg(&d.actions)
                .arg(&d.values)
                .arg(&d.paired)
                .launch(config)
        }
        .map_err(|_| Error::Cuda("policy and value objective"))?;
        Ok(())
    }

    fn count(weights: &Data, offsets: Option<&CudaSlice<u32>>) -> Result<u32, Error> {
        const { assert!(crate::_residual::square::VIEWS == 8) };
        let len = weights.len();
        if len == 0 || len > i32::MAX as usize {
            return Err(Error::Dimensions);
        }
        match offsets {
            Some(t) if t.len() == len && len.is_multiple_of(8) => Ok((len / 8) as u32),
            Some(_) => Err(Error::Dimensions),
            None => Ok(len as u32),
        }
    }

    pub(super) fn replicate(
        &self,
        s: &CudaStream,
        weights: &mut Data,
        offsets: &CudaSlice<u32>,
    ) -> Result<(), Error> {
        let n = Self::count(weights, Some(offsets))?;
        // SAFETY: Offsets were validated as a permutation by Orbits::new
        // before upload. Its eight columns span the checked weight buffer.
        // Each thread owns a disjoint set of eight indices.
        unsafe {
            s.launch_builder(&self.replicate)
                .arg(weights)
                .arg(offsets)
                .arg(&n)
                .launch(launch(n))
        }
        .map_err(|_| Error::Cuda("initializing tied weights"))?;
        Ok(())
    }

    pub(super) fn update(
        &self,
        s: &CudaStream,
        d: &Inputs,
        weights: &mut Data,
        m: &mut Moments,
        offsets: Option<&CudaSlice<u32>>,
        policy_decay: f32,
    ) -> Result<(), Error> {
        let n = Self::count(weights, offsets)?;
        if weights.len() != m.grad.len()
            || n as usize != m.first.len()
            || m.first.len() != m.second.len()
        {
            return Err(Error::Dimensions);
        }
        let function = if offsets.is_some() {
            &self.update_square
        } else {
            &self.update
        };
        let outputs = d.actions + d.values;
        // SAFETY: Both kernels have one writer per moment pair. Each
        // thread owns either one index or a disjoint orbit validated at
        // upload (as for replicate). Gradients have the same length as
        // weights. The three scalars end the checked current batch.
        unsafe {
            let mut args = s.launch_builder(function);
            args.arg(&d.data)
                .arg(&d.step)
                .arg(weights)
                .arg(&m.grad)
                .arg(&mut m.first)
                .arg(&mut m.second)
                .arg(&n)
                .arg(&d.stride)
                .arg(&d.steps)
                .arg(&d.actions)
                .arg(&outputs)
                .arg(&policy_decay);
            if let Some(t) = offsets {
                args.arg(t);
            }
            args.launch(launch(n))
        }
        .map_err(|_| Error::Cuda("Adam update"))?;
        Ok(())
    }

    // A single buffer covers the stem, both filters of each block,
    // and both heads. Each contribution follows the complete Adam
    // update on the same stream, even when replaying a captured graph.
    pub(super) fn sample(
        &self,
        model: &mut CudaResidual,
        sum: &mut CudaSlice<f64>,
        first: bool,
        divisor: u32,
    ) -> Result<(), Error> {
        let mut offset = 0_u64;
        let first = u32::from(first);
        let parameters = super::Weights::edit(&mut model.weights)?;
        let filters = std::iter::once(&mut parameters.stem)
            .chain(parameters.blocks.iter_mut().flat_map(|(a, b)| [a, b]))
            .map(|k| &mut k.data);
        for weights in filters.chain(std::iter::once(&mut parameters.head)) {
            let n = u32::try_from(weights.len()).map_err(|_| Error::Dimensions)?;
            let end = offset.checked_add(u64::from(n)).ok_or(Error::Dimensions)?;
            if end > sum.len() as u64 || n == 0 {
                return Err(Error::Dimensions);
            }
            // SAFETY: The kernel checks i < n. The disjoint destination
            // range [offset, end) is inside sum. Both arrays are unique
            // and successive samples are ordered on the model stream.
            unsafe {
                model
                    .stream
                    .launch_builder(&self.sample)
                    .arg(weights)
                    .arg(&mut *sum)
                    .arg(&offset)
                    .arg(&n)
                    .arg(&first)
                    .arg(&divisor)
                    .launch(launch(n))
            }
            .map_err(|_| Error::Cuda("averaging model weights"))?;
            offset = end;
        }
        if offset != sum.len() as u64 {
            return Err(Error::Dimensions);
        }
        Ok(())
    }

    pub(super) fn advance(&self, s: &CudaStream, d: &mut Inputs) -> Result<(), Error> {
        // SAFETY: One thread increments a dedicated device scalar once after all the parameter updates on this stream.
        unsafe {
            s.launch_builder(&self.advance)
                .arg(&mut d.step)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
        }
        .map_err(|_| Error::Cuda("advancing the batch index"))?;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;

    #[test]
    fn vector_groups_and_tails_preserve_the_scalar_relu_and_gate() -> Result<(), Error> {
        let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
        let kernels = Kernels::new(&stream)?;
        for n in [1, 2, 3, 4, 5, 7, 255, 1023, 1024, 1025, 1026, 1027] {
            let xs = [-0., 0., 1., -1., f32::MAX, -2., 0.5, f32::NAN, 2.]
                .into_iter()
                .cycle()
                .take(n)
                .collect::<Vec<_>>();
            let dx = [0., -1., -0., 1., 4., -3., f32::NAN]
                .into_iter()
                .cycle()
                .take(n)
                .collect::<Vec<_>>();
            let ds = [-0.5, 2., 0., -0.]
                .into_iter()
                .cycle()
                .take(n)
                .collect::<Vec<_>>();
            let gradient = stream.clone_htod(&dx).unwrap();
            let extra = stream.clone_htod(&ds).unwrap();
            let check = |out: &Data, expected: &mut dyn Iterator<Item = f32>| {
                let result = stream.clone_dtoh(out).unwrap();
                assert_eq!(result.len(), n);
                for (i, (x, y)) in result.into_iter().zip(expected).enumerate() {
                    assert!(
                        x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan(),
                        "n={n} index={i} actual={x} expected={y}"
                    );
                }
            };
            for skip in [None, Some(&extra)] {
                let mut activation = stream.clone_htod(&xs).unwrap();
                kernels.activate(&stream, &mut activation, skip, &gradient)?;
                let forward = xs.iter().zip(&ds).map(|(&x, &s)| {
                    let z = if skip.is_some() { s + 0.5 * x } else { x };
                    crate::_network::activation::relu(z)
                });
                check(&activation, &mut forward.clone());
                kernels.gate(&stream, &mut activation, &gradient, skip)?;
                check(
                    &activation,
                    &mut forward.zip(&dx).zip(&ds).map(|((y, &d), &s)| {
                        crate::_network::activation::gate(y, if skip.is_some() { d + s } else { d })
                    }),
                );
            }
        }
        Ok(())
    }
}
