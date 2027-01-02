#![cfg(all(feature = "profile-graph", not(feature = "cpu")))]
#![allow(clippy::unwrap_used)]
use super::Queue;
use crate::{_adam::fused::Fused, _cube::eager_cuda, Device};
use burn::{
    module::{Module, Param},
    optim::{AdamState, GradientsParams, Optimizer},
    tensor::{Tensor, TensorData},
};

fn recording() -> (Fused, impl FnMut()) {
    let (queue, flush) = Queue::new();
    let mut opt = Fused::default();
    opt.1 = queue;
    (opt, flush)
}

fn pending(opt: &Fused) -> usize {
    opt.1.jobs.upgrade().unwrap().lock().unwrap().len()
}

type Update<const D: usize> = (Tensor<D>, Option<AdamState<D>>);

fn pair<const D: usize>(
    opt: &Fused,
    rate: f64,
    (x, state): Update<D>,
    g: Tensor<D>,
) -> [Update<D>; 2] {
    let expected = Fused::default().step(rate, x.clone(), g.clone(), state.clone());
    [opt.step(rate, x, g, state), expected]
}

fn compare<const D: usize>([(x, a), (y, b)]: [Update<D>; 2]) {
    assert_eq!(x.into_data(), y.into_data());
    let a = a.unwrap().momentum;
    let b = b.unwrap().momentum;
    assert_eq!(a.time, b.time);
    assert_eq!(a.moment_1.into_data(), b.moment_1.into_data());
    assert_eq!(a.moment_2.into_data(), b.moment_2.into_data());
}

fn inputs(d: &Device, i: usize) -> (Tensor<2>, Tensor<2>) {
    // The largest operand is neither first nor last in a full group.
    let (rows, cols) = (i + 2, if i % 3 == 1 { 257 } else { 5 });
    let x = Tensor::full([rows, cols], i as f32 + 0.25, d);
    let values = (0..(cols + 2) * rows)
        .map(|j| ((j * 3 + i) % 31) as f32 * 0.125 - 2.)
        .collect::<Vec<_>>();
    let g = Tensor::<2>::from_data(TensorData::new(values, [cols + 2, rows]), d)
        .narrow(0, 1, cols)
        .transpose();
    (x, g)
}

#[test]
fn group_boundaries_keep_views_alive_and_drain_every_tail() {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return;
    }
    let (opt, mut flush) = recording();
    for (count, tail) in [(0, 0), (1, 1), (3, 3), (4, 4), (5, 1), (9, 1)] {
        let pairs = (0..count)
            .map(|i| {
                let (x, g) = inputs(&d, i);
                pair(&opt, 0.01, (x, None), g)
            })
            .collect::<Vec<_>>();
        assert_eq!(pending(&opt), tail);
        flush();
        assert_eq!(pending(&opt), 0);
        flush();
        pairs.into_iter().for_each(compare);
    }
}

#[test]
fn queued_gradients_keep_their_storage_until_launch() {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return;
    }
    let (opt, mut flush) = recording();
    let x = Tensor::<1>::from_floats([1., 2., 3.], &d);
    let g = Tensor::<1>::from_floats([-1., 0., 3.], &d);
    let result = pair(&opt, 0.01, (x.clone(), None), g.clone());
    // Burn can reuse a unique input for the output of a scalar operation.
    // Both original tensors must still be shared until their actual launch.
    assert_eq!((x + 1.).into_data(), TensorData::from([2f32, 3., 4.]));
    assert_eq!((g - 1.).into_data(), TensorData::from([-2f32, -1., 2.]));
    assert_eq!(pending(&opt), 1);
    flush();
    compare(result);
}

#[test]
fn first_use_resumption_and_rate_changes_split_groups() {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return;
    }
    let (opt, mut flush) = recording();
    let mut pairs = Vec::new();
    for (steps, rate, tail) in [
        (0, 0.01, 1),
        (1, 0.01, 1),
        (1, 0.01, 2),
        (3, 0.01, 1),
        (3, 0.02, 1),
        (0, 0.02, 1),
    ] {
        let (x, g) = inputs(&d, pairs.len());
        let mut prior = (x, None);
        for _ in 0..steps {
            prior = Fused::default().step(0.005, prior.0, -g.clone(), prior.1);
        }
        pairs.push(pair(&opt, rate, prior, g));
        assert_eq!(pending(&opt), tail);
    }
    flush();
    pairs.into_iter().for_each(compare);
}

#[derive(Module, Debug)]
struct Ordinary {
    value: Param<Tensor<1>>,
}

#[test]
fn only_the_recording_optimizer_defers_and_its_clones_resume_immediately() {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return;
    }
    let (opt, mut flush) = recording();
    let clone = opt.clone();
    let (x, g) = inputs(&d, 1);
    let matrix = pair(&opt, 0.01, (x, None), g);
    let x = Tensor::<1>::from_floats([2., -1., 0.5], &d);
    let g = Tensor::<1>::from_floats([-1., 3., 0.], &d);
    let vector = pair(&clone, 0.01, (x.clone(), None), g.clone());
    assert_eq!(pending(&opt), 2);

    // A separate module must be readable while this queue is still live.
    let model = Ordinary {
        value: Param::from_tensor(x.clone().autodiff()),
    };
    let mut grads = GradientsParams::new();
    grads.register(model.value.id, g.clone());
    let next = crate::_adam::optimizer().step(0.01, model, grads);
    let [_, (reference, _)] = &vector;
    assert_eq!(next.value.val().into_data(), reference.to_data());
    assert_eq!(pending(&opt), 2);
    flush();
    compare(matrix);
    compare(vector);
    drop(flush);
    assert!(clone.1.jobs.upgrade().is_none());
    compare(pair(&clone, 0.01, (x, None), g));
}

#[cfg(feature = "profile-rolling")]
#[test]
fn a_finite_squared_overflow_in_any_chunk_rejects_the_whole_step() -> Result<(), crate::Error> {
    use super::{MAX_GROUP, rolling::Flow};
    use crate::{_adam::check::LIMIT, _cube::raw, _parallel::Pending};
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    // The forward value is always 3.25. Check the first, middle and tail
    // optimizer launches independently, including a negative gradient.
    let n = 2 * MAX_GROUP + 1;
    for (index, factor) in [
        (0, LIMIT),
        (MAX_GROUP, -LIMIT),
        (n - 1, LIMIT),
        (n - 1, LIMIT.next_down()),
    ] {
        let weights = (0..n)
            .map(|_| Param::from_tensor(Tensor::<1>::zeros([1], &d).autodiff()))
            .collect::<Vec<_>>();
        let z = raw(&Tensor::<1>::zeros([1], &d)).ok_or(crate::Error::Output)?;
        let initial = weights
            .iter()
            .map(|p| [raw(&p.val().inner()).unwrap(), z.clone(), z.clone()])
            .collect();
        let s = Tensor::<2>::from_data([[0.004f32, 1., 1e-5, 0.]], &d);
        let schedule = raw(&s).ok_or(crate::Error::Output)?;
        let (mut flow, mut optimizer) = Flow::new(&initial, None, &schedule)?;
        let mut loss = Tensor::<1>::from_data([3.25f32], &d).autodiff();
        for (i, p) in weights.iter().enumerate() {
            let slope = if i == index { factor } else { 1.0 };
            loss = loss + p.val() * slope;
        }
        let mut batch = Pending::new(1);
        let next = batch.scheduled(weights, &mut optimizer, 0.004, loss, &mut flow)?;
        let report = batch.into_vector(&next)?.try_into_vec_as::<f32>().unwrap();
        if factor.abs() < LIMIT {
            assert_eq!(report, [3.25]);
        } else {
            assert!(matches!(report.as_slice(), [x] if x.is_nan()));
        }
    }
    Ok(())
}
