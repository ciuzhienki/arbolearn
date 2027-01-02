//! Fused elementwise Adam on eager CubeCL storage.
use super::fused::{Coefficients, Outputs};
use crate::_cube::{Import, raw};
use burn::{
    backend::{Cuda, DType, TensorMetadata},
    optim::AdamState,
    tensor::Tensor as BurnTensor,
};
use burn_cubecl::tensor::CubeTensor;
#[cfg(feature = "profile-graph")]
use cubecl::std::tensor::layout::linear::LinearViewMut;
use cubecl::{calculate_cube_count_elemwise, prelude::*, std::tensor::layout::linear::LinearView};

#[cube]
#[allow(clippy::too_many_arguments)]
fn adam(
    x: f32,
    grad: f32,
    old_m: &LinearView<'_, f32>,
    old_v: &LinearView<'_, f32>,
    rate: f32,
    bias: f32,
    eps: f32,
    #[comptime] fresh: bool,
) -> (f32, f32, f32) {
    let beta1 = comptime!(crate::_adam::BETA1);
    let beta2 = comptime!(crate::_adam::BETA2);
    let mut first = grad * (1.0f32 - beta1);
    let mut second = grad * grad * (1.0f32 - beta2);
    if comptime!(!fresh) {
        first += old_m.read_checked(ABSOLUTE_POS) * beta1;
        second += old_v.read_checked(ABSOLUTE_POS) * beta2;
    }
    let next = x - rate * ((first * bias) / (f32::sqrt(second) + eps));
    (next, first, second)
}

#[cube(launch)]
#[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
fn step_kernel(
    x: LinearView<'_, f32>,
    g: LinearView<'_, f32>,
    old_m: LinearView<'_, f32>,
    old_v: LinearView<'_, f32>,
    next: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    rate: f32,
    bias: f32,
    eps: f32,
    #[comptime] fresh: bool,
) {
    let i = ABSOLUTE_POS;
    if i < next.len() {
        let (value, first, second) = adam(
            x.read_checked(i),
            g.read_checked(i),
            &old_m,
            &old_v,
            rate,
            bias,
            eps,
            fresh,
        );
        m[i] = first;
        v[i] = second;
        next[i] = value;
    }
}

#[cfg(feature = "profile-graph")]
#[cube(launch)]
// Keep the compile-time branch outside the runtime flag. A fixed
// recording has no target arguments to index in its generated kernel.
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::indexing_slicing
)]
fn step_kernel_group(
    x: Sequence<LinearView<'_, f32>>,
    g: Sequence<LinearView<'_, f32>>,
    old_m: Sequence<LinearView<'_, f32>>,
    old_v: Sequence<LinearView<'_, f32>>,
    mut next: Sequence<LinearViewMut<'_, f32>>,
    mut m: Sequence<LinearViewMut<'_, f32>>,
    mut v: Sequence<LinearViewMut<'_, f32>>,
    controls: Sequence<LinearView<'_, f32>>,
    mut target: Sequence<LinearViewMut<'_, f32>>,
    source: Sequence<LinearView<'_, f32>>,
    output: Sequence<Box<[Atomic<u32>]>>,
    row: u32,
    base_rate: f32,
    base_bias: f32,
    base_eps: f32,
    #[comptime] fresh: bool,
) {
    let i = ABSOLUTE_POS;
    // Empty controls specialize away both device reads and target writes
    // for a fit with a fixed optimizer schedule.
    let rolling = comptime!(controls.len() == 1);
    let mut rate = base_rate;
    let mut bias = base_bias;
    let mut eps = base_eps;
    let mut sync = false;
    if comptime!(rolling) {
        let values = controls.index(0);
        let start = row as usize * 4;
        rate = values.read_checked(start);
        bias = values.read_checked(start + 1);
        eps = values.read_checked(start + 2);
        sync = values.read_checked(start + 3) > 0.0f32;
        if i == 0 {
            let loss = source.index(0).read_checked(0usize);
            output[0][row as usize].fetch_or(u32::reinterpret(loss));
        }
    }
    let count = comptime!(x.len());
    #[unroll]
    for k in 0..count {
        let param = x.index(k);
        if param.is_in_bounds(i) {
            let grad = g.index(k).read(i);
            if comptime!(rolling) {
                // Invalid gradients and the loss share the same zeroed slot.
                // Atomic OR makes multiple chunks idempotent, including -0.
                if crate::_adam::check::cuda::invalid_square(grad) {
                    output[0][row as usize].fetch_or(0x7fc0_0000u32);
                }
            }
            let (value, first, second) = adam(
                param.read(i),
                grad,
                old_m.index(k),
                old_v.index(k),
                rate,
                bias,
                eps,
                fresh,
            );
            m.index_mut(k).write(i, first);
            v.index_mut(k).write(i, second);
            next.index_mut(k).write(i, value);
            if comptime!(target.len() == count) {
                if sync {
                    target.index_mut(k).write(i, value);
                }
            }
        }
    }
}

struct Job {
    reads: [CubeTensor; 4],
    writes: [CubeTensor; 3],
    step: Coefficients,
    fresh: bool,
}

impl Job {
    #[cfg(feature = "profile-graph")]
    fn matches(&self, other: &Self) -> bool {
        let [a, ..] = &self.writes;
        let [b, ..] = &other.writes;
        a.device == b.device
            && a.handle.stream == b.handle.stream
            && a.handle.service == b.handle.service
            && self.fresh == other.fresh
            && self.step.rate.to_bits() == other.step.rate.to_bits()
            && self.step.bias.to_bits() == other.step.bias.to_bits()
            && self.step.eps.to_bits() == other.step.eps.to_bits()
    }

    fn submit(self, _batch: &Queue) {
        #[cfg(feature = "profile-graph")]
        if let Some(batch) = _batch.jobs.upgrade() {
            let mut buffer = batch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // A device schedule owns every parameter in this step. Never
            // send a prefix without its moments, controls or target slots.
            if !_batch.scheduled
                && (buffer.len() == MAX_GROUP
                    || buffer.first().is_some_and(|prev| !prev.matches(&self)))
            {
                launch_group(buffer.drain(..), None);
            }
            buffer.push(self);
            return;
        }
        let [x, g, old_m, old_v] = self.reads;
        let [next, first, second] = self.writes;
        let client = x.client.clone();
        let elements = x.shape().num_elements();
        let dim = CubeDim::new(&client, elements);
        let count = calculate_cube_count_elemwise(&client, elements, dim);
        step_kernel::launch(
            &client,
            count,
            dim,
            x.into_linear_view(),
            g.into_linear_view(),
            old_m.into_linear_view(),
            old_v.into_linear_view(),
            next.into_buffer_arg(),
            first.into_buffer_arg(),
            second.into_buffer_arg(),
            self.step.rate,
            self.step.bias,
            self.step.eps,
            self.fresh,
        );
    }
}

// Only a recorder with a fresh, private optimizer can create a live
// queue. Dropping its flush handle disables batching on every clone.
#[derive(Clone, Default)]
pub(super) struct Queue {
    #[cfg(feature = "profile-graph")]
    jobs: std::sync::Weak<std::sync::Mutex<Vec<Job>>>,
    #[cfg(feature = "profile-graph")]
    scheduled: bool,
}

// Keep the launch argument count bounded for deep networks.
#[cfg(feature = "profile-graph")]
const MAX_GROUP: usize = 4;

impl Queue {
    pub(super) fn flush(&self) {
        #[cfg(feature = "profile-graph")]
        if !self.scheduled
            && let Some(queue) = self.jobs.upgrade()
        {
            drain(&queue);
        }
    }

    #[cfg(feature = "profile-graph")]
    pub(super) fn new() -> (Self, impl FnMut()) {
        let (queue, data) = Self::deferred(false);
        (queue, move || drain(&data))
    }

    #[cfg(feature = "profile-graph")]
    fn deferred(scheduled: bool) -> (Self, std::sync::Arc<std::sync::Mutex<Vec<Job>>>) {
        let data = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Job>::with_capacity(MAX_GROUP)));
        let control = Self {
            jobs: std::sync::Arc::downgrade(&data),
            scheduled,
        };
        (control, data)
    }
}

#[cfg(feature = "profile-graph")]
fn drain(queue: &std::sync::Mutex<Vec<Job>>) {
    launch_group(
        queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain(..),
        None,
    );
}

#[cfg(feature = "profile-graph")]
struct Schedule<'a> {
    controls: &'a CubeTensor,
    source: &'a CubeTensor,
    output: &'a CubeTensor,
    row: u32,
    target: &'a [CubeTensor],
}

#[cfg(feature = "profile-graph")]
fn launch_group(jobs: impl Iterator<Item = Job>, schedule: Option<Schedule<'_>>) {
    let mut jobs = jobs.peekable();
    let Some(first) = jobs.peek() else { return };
    let [out, ..] = &first.writes;
    let client = out.client.clone();
    let fresh = first.fresh && schedule.is_none();
    let mut controls = SequenceArg::new();
    let mut source = SequenceArg::new();
    let mut output = SequenceArg::new();
    let mut target = SequenceArg::new();
    let mut row = 0;
    if let Some(step) = schedule {
        controls.push(step.controls.clone().into_linear_view());
        source.push(step.source.clone().into_linear_view());
        output.push(step.output.clone().into_buffer_arg());
        for slot in step.target {
            target.push(slot.clone().into_linear_view());
        }
        row = step.row;
    }
    let Coefficients { rate, bias, eps } = first.step;
    let [mut x, mut g, mut old_m, mut old_v] = std::array::from_fn(|_| SequenceArg::new());
    let [mut next, mut m, mut v] = std::array::from_fn(|_| SequenceArg::new());
    let mut elements = 0;
    for job in jobs {
        let [w, grad, first, second] = job.reads;
        let [out, first_out, second_out] = job.writes;
        elements = elements.max(out.shape().num_elements());
        x.push(w.into_linear_view());
        g.push(grad.into_linear_view());
        old_m.push(first.into_linear_view());
        old_v.push(second.into_linear_view());
        next.push(out.into_linear_view());
        m.push(first_out.into_linear_view());
        v.push(second_out.into_linear_view());
    }
    let dim = CubeDim::new(&client, elements);
    let count = calculate_cube_count_elemwise(&client, elements, dim);
    step_kernel_group::launch(
        &client, count, dim, x, g, old_m, old_v, next, m, v, controls, target, source, output, row,
        rate, bias, eps, fresh,
    );
}

pub(super) fn update<const D: usize>(
    step: Coefficients,
    batch: &Queue,
    x: &BurnTensor<D>,
    g: &BurnTensor<D>,
    state: Option<&AdamState<D>>,
) -> Option<Outputs<D>> {
    let x = raw(x)?;
    let elements = x.shape().num_elements();
    let bytes = elements.checked_mul(size_of::<f32>())?;
    // The checked CubeCL slice kernel indexes by u32 on CUDA.
    if elements == 0 || bytes > u32::MAX as usize {
        return None;
    }
    let compatible = |t: &BurnTensor<D>| {
        let t = raw(t)?;
        (t.device == x.device && t.handle.service == x.handle.service && t.shape() == x.shape())
            .then_some(t)
    };
    let g = compatible(g)?;
    let (old_m, old_v) = if let Some(state) = state {
        let s = &state.momentum;
        (compatible(&s.moment_1)?, compatible(&s.moment_2)?)
    } else {
        // Read-only placeholders. The initial kernel elides both loads.
        (x.clone(), x.clone())
    };
    let client = x.client.clone();
    let allocate = || {
        CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            x.shape(),
            client.empty(bytes),
            DType::F32,
        )
    };
    let (next, first, second) = (allocate(), allocate(), allocate());
    #[cfg(all(
        test,
        feature = "cuda-graph",
        feature = "cube-loss",
        not(feature = "cpu")
    ))]
    let old_m = if let Some(state) = state
        && adam_fault::select(state.momentum.time, &state.momentum.moment_1.dims())
    {
        // Never damage the original learner's moments or a staged alias.
        let original = &state.momentum.moment_1;
        let scratch = BurnTensor::<D>::zeros(original.dims(), &original.device());
        let stale = raw(&scratch)?;
        crate::_cube::refresh::tests::mark_stale(&stale);
        // Inspect the rejected output only AFTER the public call returned.
        adam_fault::OUTPUT.set(Some(next.clone()));
        stale
    } else {
        old_m
    };
    Job {
        reads: [x, g, old_m, old_v],
        writes: [next.clone(), first.clone(), second.clone()],
        step,
        fresh: state.is_none(),
    }
    .submit(batch);
    let wrap = |t| BurnTensor::from_primitive::<Cuda>(Cuda::import(t));
    Some((wrap(next), wrap(first), wrap(second)))
}

#[cfg(feature = "profile-rolling")]
pub(crate) mod rolling;

#[cfg(test)]
mod tests;

#[cfg(all(
    test,
    feature = "cuda-graph",
    feature = "cube-loss",
    not(feature = "cpu")
))]
mod adam_fault;
