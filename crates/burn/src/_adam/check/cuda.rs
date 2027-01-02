//! A single overflow flag for a group of reduced gradients. Keep it in
//! the detached loss so graph replay needs no separate synchronization.
use crate::_cube::{Import, raw};
use burn::{
    backend::{Cuda, DType, TensorMetadata},
    tensor::Tensor as BurnTensor,
};
use burn_cubecl::{ops::numeric::zeros_client, tensor::CubeTensor};
use cubecl::{calculate_cube_count_elemwise, prelude::*, std::tensor::layout::linear::LinearView};

// Unsigned magnitudes order finite values through infinity and every
// NaN payload. Both launch paths classify the same reduced f32 gradient.
#[cube]
pub(in crate::_adam) fn invalid_square(gradient: f32) -> bool {
    let limit = comptime!(crate::_adam::check::LIMIT.to_bits());
    let magnitude = u32::reinterpret(gradient) & 0x7fff_ffffu32;
    magnitude >= limit
}

#[cube(launch)]
#[allow(clippy::indexing_slicing)]
fn guard(
    gradients: Sequence<LinearView<'_, f32>>,
    source: Sequence<LinearView<'_, f32>>,
    loss: &mut [Atomic<u32>],
    slot: u32,
) {
    let i = ABSOLUTE_POS;
    let index = slot as usize;
    if comptime!(source.len() == 1) {
        // Select the view when compiling. The scalar path has no source.
        let input = source.index(0usize);
        if i == 0 {
            // The destination starts at +0. OR preserves every bit, even -0.
            // A failure from any cube or earlier group always leaves a NaN.
            let value = input.read_checked(0usize);
            loss[index].fetch_or(u32::reinterpret(value));
        }
    }
    let count = comptime!(gradients.len());
    #[unroll]
    for k in 0..count {
        let g = gradients.index(k);
        if g.is_in_bounds(i) {
            // Keep the load inside the bounds check even on eager GPU predicates.
            let gradient = g.read(i);
            if invalid_square(gradient) {
                loss[index].fetch_or(0x7fc0_0000u32);
            }
        }
    }
}

pub(super) struct Group {
    loss: CubeTensor,
    gradients: Vec<CubeTensor>,
}

impl Group {
    pub(super) fn new(loss: &BurnTensor<1>) -> Option<Self> {
        let loss = raw(loss)?;
        (loss.shape().num_elements() == 1).then(|| Self {
            loss,
            gradients: Vec::new(),
        })
    }

    pub(super) fn push<const D: usize>(&mut self, g: &BurnTensor<D>) -> bool {
        let Some(g) = raw(g) else { return false };
        if g.device != self.loss.device
            || g.handle.service != self.loss.handle.service
            || !(1..=u32::MAX as usize / 4).contains(&g.shape().num_elements())
        {
            return false;
        }
        self.gradients.push(g);
        true
    }

    pub(super) fn finish(self) -> BurnTensor<1> {
        // Never write to a view of a loss still used by autodiff, a
        // parameter or a retained input. The copy is part of capture.
        let result = self.loss.copy();
        self.launch(&result, None);
        BurnTensor::<1>::from_primitive::<Cuda>(Cuda::import(result))
    }

    fn launch(&self, result: &CubeTensor, slot: Option<u32>) {
        // Bound kernel arguments and unrolling independently of model depth.
        for group in self.gradients.chunks(8) {
            let mut args = SequenceArg::new();
            let mut elements = 0;
            for g in group {
                elements = elements.max(g.shape().num_elements());
                args.push(g.clone().into_linear_view());
            }
            let mut source = SequenceArg::new();
            if slot.is_some() {
                source.push(self.loss.clone().into_linear_view());
            }
            let dim = CubeDim::new(&result.client, elements);
            let count = calculate_cube_count_elemwise(&result.client, elements, dim);
            guard::launch(
                &result.client,
                count,
                dim,
                args,
                source,
                result.clone().into_buffer_arg(),
                slot.unwrap_or_default(),
            );
        }
    }
}

/// A detached loss and one destination slot in the private report.
/// Only the matching optimizer step may consume this reservation.
#[cfg(feature = "profile-rolling")]
pub(crate) struct Report {
    pub(in crate::_adam) source: CubeTensor,
    pub(in crate::_adam) output: CubeTensor,
    pub(in crate::_adam) row: u32,
}

/// A private vector shared only by the guards of one staged fit. No view
/// escapes until the final writer has been submitted on this stream.
pub(super) struct Packed {
    steps: usize,
    used: u32,
    output: Option<CubeTensor>,
}

impl Packed {
    pub(super) fn new(steps: usize) -> Self {
        Self {
            steps,
            used: 0,
            output: None,
        }
    }

    pub(super) fn push(&mut self, group: &Group) -> bool {
        if self.steps < 2 {
            return false;
        }
        let Some((output, slot)) = self.reserve(group) else {
            return false;
        };
        group.launch(output, Some(slot));
        true
    }

    #[cfg(feature = "profile-rolling")]
    pub(super) fn scheduled(&mut self, group: Group, count: usize) -> Result<Report, crate::Error> {
        if group.gradients.len() != count {
            return Err(crate::Error::Dimensions);
        }
        let (output, row) = self.reserve(&group).ok_or(crate::Error::Dimensions)?;
        Ok(Report {
            source: group.loss,
            output: output.clone(),
            row,
        })
    }

    fn reserve(&mut self, group: &Group) -> Option<(&CubeTensor, u32)> {
        if self.steps > u32::MAX as usize / size_of::<f32>()
            || self.used as usize >= self.steps
            || group.gradients.is_empty()
        {
            return None;
        }
        let loss = &group.loss;
        // Initialize inside the recording so each replay clears old flags.
        let output = self.output.get_or_insert_with(|| {
            zeros_client(
                loss.client.clone(),
                loss.device.clone(),
                [self.steps].into(),
                DType::F32,
            )
        });
        if output.device != loss.device
            || output.handle.service != loss.handle.service
            || output.handle.stream != cubecl_environment::stream::StreamId::current()
            || output.meta.is_tiled()
            || !output.is_contiguous()
            || output.handle.size() > u64::from(u32::MAX)
        {
            return None;
        }
        let slot = self.used;
        self.used += 1;
        Some((output, slot))
    }

    pub(super) fn finish(self) -> Option<BurnTensor<1>> {
        let used = self.used as usize;
        if used == 0 {
            return None;
        }
        let vector = BurnTensor::<1>::from_primitive::<Cuda>(Cuda::import(self.output?));
        Some(if used == self.steps {
            vector
        } else {
            vector.narrow(0, 0, used)
        })
    }
}

#[cfg(all(test, not(feature = "cpu")))]
mod tests;

#[cfg(all(test, not(feature = "cpu")))]
#[test]
fn gradient_groups_preserve_views_and_propagate_failures_across_launches() {
    use crate::{_cube::Import, Device};
    if !Cuda::EAGER {
        return;
    }
    let device = Device::cuda(0);
    let loss = BurnTensor::<1>::from_data([0.75], &device);
    let limit = super::LIMIT;
    let good =
        BurnTensor::<2>::from_data([[limit.next_down(), 0.], [-1., -11.]], &device).transpose();
    for invalid in [0., -limit, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for position in [0, 7, 8, 10] {
            // The final strided view must ignore all out-of-view sentinels.
            let values = BurnTensor::<2>::from_data(
                [
                    [f32::NAN, 1., f32::INFINITY],
                    [f32::NAN, invalid, f32::INFINITY],
                ],
                &device,
            )
            .slice([0..2, 1..2]);
            let mut group = Group::new(&loss).unwrap();
            for i in 0..11 {
                assert!(group.push(if i == position { &values } else { &good }));
            }
            let read = group.finish().into_scalar::<f32>();
            if invalid == 0. {
                assert_eq!(read, 0.75);
            } else {
                assert!(read.is_nan(), "{invalid} in {position} yielded {read}");
            }
            assert_eq!(loss.clone().into_scalar::<f32>(), 0.75);
        }
    }
}
