//! Burn retains ownership of gradients, parameter groups, autodiff,
//! placement and checkpoint serialization. Accelerate only the numerical
//! update for a single f32 parameter and its two moments.
use burn::{
    optim::{Adam, AdamState, Optimizer},
    tensor::{Device, Tensor as BurnTensor},
};

#[cfg(any(feature = "cpu-fast", feature = "cube-adam"))]
use burn::optim::AdaptiveMomentumState;

#[cfg(feature = "cpu-fast")]
use std::ops::ControlFlow;

#[derive(Clone)]
pub(super) struct Fused(
    Adam,
    #[cfg(feature = "cube-adam")] pub(super) super::cube::Queue,
);

// The fused arithmetic is defined only for the default Adam configuration.
// Do not accept an arbitrary Adam, even from the optimizer factory.
impl Default for Fused {
    fn default() -> Self {
        Self(
            super::defaults().build(),
            #[cfg(feature = "cube-adam")]
            Default::default(),
        )
    }
}

impl Optimizer for Fused {
    type State<const D: usize> = AdamState<D>;

    fn step<const D: usize>(
        &self,
        lr: f64,
        tensor: BurnTensor<D>,
        grad: BurnTensor<D>,
        state: Option<Self::State<D>>,
    ) -> (BurnTensor<D>, Option<Self::State<D>>) {
        #[cfg(feature = "cpu-fast")]
        let (mut tensor, mut grad, mut state) = (tensor, grad, state);
        #[cfg(any(feature = "cpu-fast", feature = "cube-adam"))]
        if let Some((time, step)) = coefficients(lr, state.as_ref()) {
            #[cfg(feature = "cpu-fast")]
            if tensor.device() == Device::flex() {
                (tensor, grad, state) = match flex(tensor, grad, state) {
                    ControlFlow::Break(inputs) => return updated(time, step.apply(inputs)),
                    ControlFlow::Continue(original) => original,
                };
            }
            #[cfg(feature = "cube-adam")]
            if let Some(outputs) =
                super::cube::update(step, &self.1, &tensor, &grad, state.as_ref())
            {
                return updated(time, outputs);
            }
        }
        #[cfg(feature = "cube-adam")]
        self.1.flush();
        // Burn 0.22 casts the incremented parameter clock to i32 for
        // powi. Both default beta powers have already rounded to zero
        // well before this boundary. Bound just the exponent and keep
        // the actual count for checkpoints, including resumed runs.
        #[cfg(not(feature = "cpu-fast"))]
        let mut state = state;
        if let Some(saved) = &mut state
            && saved.momentum.time >= i32::MAX as usize
        {
            let time = saved.momentum.time.saturating_add(1);
            saved.momentum.time = (i32::MAX - 1) as usize;
            let (x, mut next) = self.0.step(lr, tensor, grad, state);
            if let Some(s) = &mut next {
                s.momentum.time = time;
            }
            return (x, next);
        }
        self.0.step(lr, tensor, grad, state)
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        Adam::to_device(state, device)
    }
}

#[cfg(any(feature = "cpu-fast", feature = "cube-adam"))]
pub(super) struct Coefficients {
    pub(super) rate: f32,
    pub(super) bias: f32,
    pub(super) eps: f32,
}

#[cfg(any(feature = "cpu-fast", feature = "cube-adam"))]
pub(super) type Outputs<const D: usize> = (BurnTensor<D>, BurnTensor<D>, BurnTensor<D>);

#[cfg(feature = "cpu-fast")]
type Buffer = <burn::backend::Flex as burn::backend::BackendTypes>::FloatTensorPrimitive;

#[cfg(any(feature = "cpu-fast", feature = "cube-adam"))]
fn updated<const D: usize>(
    time: usize,
    (next, first, second): Outputs<D>,
) -> (BurnTensor<D>, Option<AdamState<D>>) {
    let moments = AdaptiveMomentumState::new(time, first, second);
    (next, Some(AdamState::new(moments)))
}

#[cfg(any(feature = "cpu-fast", feature = "cube-adam"))]
fn coefficients<const D: usize>(
    rate: f64,
    state: Option<&AdamState<D>>,
) -> Option<(usize, Coefficients)> {
    let time = match state {
        Some(s) if s.momentum.max_moment_2.is_some() => return None,
        Some(s) => s.momentum.time.checked_add(1)?,
        None => 1,
    };
    let (bias, eps) = super::correction(time).ok()?;
    let step = Coefficients {
        rate: rate as f32,
        bias,
        eps,
    };
    Some((time, step))
}

#[cfg(feature = "cpu-fast")]
impl Coefficients {
    fn apply<const D: usize>(
        self,
        [mut next, grad, mut first, mut second]: [Buffer; 4],
    ) -> Outputs<D> {
        let step = super::Step {
            rate: self.rate,
            correction: self.bias,
            eps: self.eps,
            shrink: 0.,
        };
        // checked_loss validates the squared gradients before a Flex
        // step. With no decay, dense always writes the entire update.
        step.dense(
            next.storage_mut::<f32>(),
            first.storage_mut::<f32>(),
            second.storage_mut::<f32>(),
            grad.storage::<f32>(),
            0..0,
        );
        let wrap = BurnTensor::from_primitive::<burn::backend::Flex>;
        (wrap(next), wrap(first), wrap(second))
    }
}

#[cfg(feature = "cpu-fast")]
type Inputs<const D: usize> = (BurnTensor<D>, BurnTensor<D>, Option<AdamState<D>>);

#[cfg(feature = "cpu-fast")]
fn flex<const D: usize>(
    x: BurnTensor<D>,
    g: BurnTensor<D>,
    state: Option<AdamState<D>>,
) -> ControlFlow<[Buffer; 4], Inputs<D>> {
    use crate::_matrix::packed_f32;
    use burn::backend::{
        BackendTensor, DType, DispatchAutodiffContext, DispatchTensor, DispatchTensorKind,
    };
    // The consuming downcast drops a mismatched input. Match all handles before moving any buffer out of the original dispatch tensors.
    macro_rules! plain {
        ($name:ident) => {
            DispatchTensor {
                kind: DispatchTensorKind::Flex(BackendTensor::Float($name)),
                autodiff: DispatchAutodiffContext::Disabled,
            }
        };
    }
    let dims = x.dims();
    if dims.contains(&0) {
        return ControlFlow::Continue((x, g, state));
    }
    let valid =
        |t: &Buffer| t.dtype() == DType::F32 && t.layout().shape().as_slice() == dims.as_slice();
    let moments = state.map(|s| {
        let m = s.momentum;
        (
            m.time,
            m.moment_1.into_dispatch(),
            m.moment_2.into_dispatch(),
            m.max_moment_2,
        )
    });
    match (x.into_dispatch(), g.into_dispatch(), moments) {
        (plain!(x), plain!(g), Some((_, plain!(a), plain!(b), None)))
            if [&x, &g, &a, &b].into_iter().all(valid) =>
        {
            ControlFlow::Break([x, g, a, b].map(packed_f32))
        }
        (plain!(x), plain!(g), None) if valid(&x) && valid(&g) => {
            let zeros = || Buffer::zeros(dims.into(), DType::F32);
            ControlFlow::Break([packed_f32(x), packed_f32(g), zeros(), zeros()])
        }
        (x, g, moments) => {
            let wrap = BurnTensor::<D>::from_dispatch;
            let state = moments.map(|(time, a, b, max_moment_2)| {
                AdamState::new(AdaptiveMomentumState {
                    time,
                    moment_1: wrap(a),
                    moment_2: wrap(b),
                    max_moment_2,
                })
            });
            ControlFlow::Continue((wrap(x), wrap(g), state))
        }
    }
}

#[test]
fn default_moments_keep_their_clock_past_signed_exponents() {
    use burn::optim::AdaptiveMomentumState;
    let d = crate::default_device();
    let make = |v: f32| BurnTensor::<1>::from_data([v], &d);
    let state = |t| {
        Some(AdamState::new(AdaptiveMomentumState::new(
            t,
            make(0.25),
            make(0.5),
        )))
    };
    let adam = Fused::default();
    let run = |t| adam.step(0.01, make(1.), make(0.), state(t));
    let (reference, _) = run(131072);
    let expected = reference.try_into_scalar::<f32>().unwrap();
    for previous in [
        i32::MAX as usize - 1,
        i32::MAX as usize,
        u32::MAX as usize,
        usize::MAX,
    ] {
        let (weight, next) = run(previous);
        let actual = weight.try_into_scalar::<f32>().unwrap();
        assert!((actual - expected).abs() < 1e-6);
        assert_eq!(next.unwrap().momentum.time, previous.saturating_add(1));
    }
}

#[cfg(test)]
#[cfg(any(feature = "cpu-fast", feature = "cube-adam"))]
mod tests {
    use super::*;
    use burn::{optim::AdamConfig, tensor::TensorData};

    fn accelerated(device: &Device) -> bool {
        #[cfg(feature = "cpu-fast")]
        let flex = *device == Device::flex();
        #[cfg(not(feature = "cpu-fast"))]
        let flex = false;
        #[cfg(feature = "cube-adam")]
        let cube = crate::_cube::eager_cuda(device);
        #[cfg(not(feature = "cube-adam"))]
        let cube = false;
        flex || cube
    }

    fn supported<const D: usize>(
        rate: f64,
        x: &BurnTensor<D>,
        grad: &BurnTensor<D>,
        state: Option<&AdamState<D>>,
    ) -> bool {
        let Some((_, _step)) = coefficients(rate, state) else {
            return false;
        };
        #[cfg(feature = "cpu-fast")]
        if x.device() == Device::flex() {
            return flex(x.clone(), grad.clone(), state.cloned()).is_break();
        }
        #[cfg(feature = "cube-adam")]
        return super::super::cube::update(_step, &Default::default(), x, grad, state).is_some();
        #[cfg(not(feature = "cube-adam"))]
        false
    }

    fn check(x: &BurnTensor<2>, expected: &BurnTensor<2>) {
        let a = x.to_data();
        let b = expected.to_data();
        let a = a.as_slice::<f32>().unwrap();
        let b = b.as_slice::<f32>().unwrap();
        assert_eq!(a.len(), b.len());
        for (&x, &y) in a.iter().zip(b) {
            assert!((x - y).abs() < 2e-6 * (1. + y.abs()), "{x} != {y}");
        }
    }

    #[test]
    fn moments_and_parameters_match_stock_adam_across_optimizer_switches() {
        let device = crate::default_device();
        let stock = AdamConfig::new().build();
        let fused = Fused::default();
        for [n, k] in [[1, 1], [5, 7], [29, 33], [11, 577]] {
            let make = |seed: usize| {
                let data = (0..n * k)
                    .map(|i| ((seed + i * 3) % 31) as f32 * 0.125 - 2.)
                    .collect::<Vec<_>>();
                BurnTensor::<2>::from_data(TensorData::new(data, [n, k]), &device)
            };
            let mut x = make(1);
            let mut expected = x.clone();
            let mut state = None;
            let mut reference = None;
            for i in 0..7 {
                let g = make(i * 11);
                let rate = 0.001 * (1. + i as f64);
                let saved = x.clone();
                let use_fast = supported(rate, &x, &g, state.as_ref());
                assert_eq!(use_fast, accelerated(&device), "shape={n}x{k} step={i}");
                (x, state) = if i == 4 {
                    stock.step(rate, x, g.clone(), state)
                } else {
                    fused.step(rate, x, g.clone(), state)
                };
                // Transactional fits hold aliases to pre-step tensors.
                check(&saved, &expected);
                (expected, reference) = stock.step(rate, expected, g, reference);
                check(&x, &expected);
                let a = &state.as_ref().unwrap().momentum;
                let b = &reference.as_ref().unwrap().momentum;
                assert_eq!(a.time, i + 1);
                check(&a.moment_1, &b.moment_1);
                check(&a.moment_2, &b.moment_2);
            }
        }
    }

    #[cfg(feature = "cpu-fast")]
    #[test]
    fn flex_restores_unsupported_inputs_and_their_context() -> Result<(), &'static str> {
        let d = Device::flex();
        let x = BurnTensor::<1>::from_floats([1., -2.], &d);
        let g = BurnTensor::<1>::from_floats([0.25, -0.5], &d);
        let a = BurnTensor::<1>::from_floats([0.75, 0.5], &d);
        let ad = x.clone().autodiff();
        assert_eq!(ad.device(), x.device());
        assert!(!ad.is_tracked());
        assert!(!supported(0.1, &ad, &g, None));
        assert!(!supported(0.1, &x, &ad, None));
        let tracked = ad.require_grad();
        for bad in [
            tracked.clone(),
            a.clone().cast(burn::backend::DType::F64),
            BurnTensor::<1>::zeros([1], &d),
        ] {
            let make = |p, q| AdamState::new(AdaptiveMomentumState::new(7, p, q));
            assert!(!supported(0.1, &x, &bad, None));
            assert!(!supported(0.1, &x, &g, Some(&make(bad.clone(), a.clone()))));
            let s = make(a.clone(), bad.clone());
            let ControlFlow::Continue((p, q, Some(s))) = flex(x.clone(), g.clone(), Some(s)) else {
                return Err("the unsupported last moment must restore all inputs");
            };
            assert_eq!(p.into_data(), x.to_data());
            assert_eq!(q.into_data(), g.to_data());
            assert_eq!(s.momentum.time, 7);
            assert_eq!(s.momentum.moment_1.into_data(), a.to_data());
            let restored = s.momentum.moment_2;
            assert_eq!(restored.dtype(), bad.dtype());
            assert_eq!(restored.dims(), bad.dims());
            assert_eq!(restored.is_autodiff(), bad.is_autodiff());
            if bad.is_tracked() {
                let gradients = restored.sum().backward();
                assert!(tracked.grad(&gradients).is_some());
            } else {
                assert_eq!(restored.into_data(), bad.into_data());
            }
        }
        Ok(())
    }

    #[cfg(feature = "cpu-fast")]
    #[test]
    fn owned_moments_reuse_storage_while_snapshots_keep_the_original_values() {
        use burn::backend::Flex;
        fn storage(t: &BurnTensor<1>) -> *const f32 {
            t.clone()
                .try_into_primitive::<Flex>()
                .unwrap()
                .storage::<f32>()
                .as_ptr()
        }
        let d = Device::flex();
        let optimizer = Fused::default();
        let g = BurnTensor::<1>::from_floats([1., 2., -1.], &d);
        let (x, s) = optimizer.step(0.01, g.clone(), g.clone(), None);
        let s = s.unwrap();
        let old = &s.momentum;
        let weight = storage(&x);
        let first = storage(&old.moment_1);
        let second = storage(&old.moment_2);
        let (x, s) = optimizer.step(0.01, x, g.clone(), Some(s));
        let s = s.unwrap();
        assert_eq!(weight, storage(&x));
        assert_eq!(first, storage(&s.momentum.moment_1));
        assert_eq!(second, storage(&s.momentum.moment_2));

        let snapshot = s.clone();
        let saved = snapshot.momentum.moment_1.clone().into_data();
        let (_, next) = optimizer.step(0.01, x, g, Some(s));
        let next = next.unwrap().momentum;
        assert_ne!(first, storage(&next.moment_1));
        assert_ne!(second, storage(&next.moment_2));
        assert_eq!(snapshot.momentum.moment_1.into_data(), saved);
        assert_ne!(next.moment_1.into_data(), saved);
    }

    #[cfg(feature = "cpu-fast")]
    #[test]
    fn flex_reads_only_the_requested_rows_of_a_larger_buffer() {
        let device = Device::flex();
        let full =
            BurnTensor::<2>::from_data([[2.0f32, -4.], [-3., 1.], [5., -2.], [-6., 7.]], &device);
        let x = full.clone().slice([1..3, 0..2]);
        for start in 0..=2 {
            let grad = full.clone().slice([start..start + 2, 0..2]);
            assert!(supported(0.1, &x, &grad, None));
            let (actual, _) = Fused::default().step(0.1, x.clone(), grad.clone(), None);
            let (expected, _) = AdamConfig::new().build().step(0.1, x.clone(), grad, None);
            check(&actual, &expected);
        }
    }

    #[test]
    fn transposed_gradients_are_read_in_logical_order() {
        let device = crate::default_device();
        let x = BurnTensor::<2>::zeros([3, 5], &device);
        let grad = BurnTensor::<2>::from_data(
            [
                [1.0f32, -1., 0.],
                [0., 1., -1.],
                [-1., 0., 1.],
                [-1., -1., 0.],
                [1., 0., -1.],
            ],
            &device,
        )
        .transpose();
        assert_eq!(supported(0.1, &x, &grad, None), accelerated(&device));
        let stock = AdamConfig::new().build();
        let (actual, _) = Fused::default().step(0.1, x.clone(), grad.clone(), None);
        let (expected, _) = stock.step(0.1, x, grad, None);
        check(&actual, &expected);
    }
}
