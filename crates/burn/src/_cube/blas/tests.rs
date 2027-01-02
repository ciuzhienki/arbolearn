#![allow(clippy::unwrap_used)]
use super::*;
use crate::{Device, Error};
use burn::tensor::Tensor;

fn left(d: &Device) -> Tensor<2> {
    Tensor::from_floats([[1., 2., -3.], [-1., 3., 0.]], d)
}

fn right(d: &Device) -> Tensor<2> {
    Tensor::from_floats([[1., 2.], [3., 4.], [5., 6.]], d)
}

fn download(t: Tensor<2>) -> Result<Vec<f32>, Error> {
    t.try_into_data()
        .map_err(|_| Error::Output)?
        .try_into_vec()
        .map_err(|_| Error::Output)
}

#[test]
fn accepts_dense_and_transposed_only_on_eager_cuda() {
    let d = Device::cuda(0);
    let l = left(&d);
    let r = right(&d);
    let out = try_product(l.clone(), r.clone());
    if !super::super::eager_cuda(&d) {
        assert!(out.is_none());
        return;
    }
    let expected = [-8., -8., 8., 10.];
    assert_eq!(download(out.unwrap()).unwrap(), expected);
    let lt = Tensor::from_floats([[1., -1.], [2., 3.], [-3., 0.]], &d).transpose();
    let rt = Tensor::from_floats([[1., 3., 5.], [2., 4., 6.]], &d).transpose();
    for (x, y) in [(lt.clone(), rt.clone()), (lt, r.clone()), (l.clone(), rt)] {
        assert_eq!(download(try_product(x, y).unwrap()).unwrap(), expected);
    }
    assert!(try_product(l.clone(), l).is_none());
    let broadcast = Tensor::<2>::from_floats([[1., 2., 3.]], &d).expand([5, 3]);
    assert!(try_product(broadcast, r).is_none());
}

#[test]
fn visible_extent_counts_pitch_between_rows_and_checked_offsets() {
    use crate::_cube::f32_extent;
    // Two live rows of three floats, with five floats between row starts.
    for suffix in [0, 4, 8, 124] {
        assert_eq!(f32_extent(2, 3, 5, 48 + suffix, 4, 12), Some(24));
    }
    assert_eq!(f32_extent(2, 3, 5, 47, 4, 12), None);
    assert_eq!(f32_extent(2, 3, 2, 48, 0, 0), None);
    assert_eq!(f32_extent(2, 3, 5, 48, 1, 0), None);
    assert_eq!(f32_extent(1, 1, 1, 64, 48, 20), None);
    assert_eq!(f32_extent(1, 1, 1, 64, 68, 0), None);
    assert_eq!(f32_extent(0, 1, 1, 64, 0, 0), None);
    assert_eq!(f32_extent(2, 0, 1, 64, 0, 0), None);
    assert_eq!(f32_extent(2, 1, usize::MAX, u64::MAX, 0, 0), None);
    assert_eq!(f32_extent(1, usize::MAX, usize::MAX, u64::MAX, 0, 0), None);
}

#[test]
fn offset_views_with_tail_padding_reach_the_same_product_in_both_orders() {
    let d = Device::cuda(0);
    if !super::super::eager_cuda(&d) {
        return;
    }
    // Use the runtime's own alignment so the slice can stay a view.
    let source = super::super::raw(&left(&d)).unwrap();
    let bytes = source.client.properties().memory.alignment as usize;
    let pitch = 7usize.next_multiple_of(bytes.max(4) / 4);
    let mut storage = vec![f32::NAN; pitch * 2 + 6];
    storage
        .get_mut(pitch..pitch + 6)
        .unwrap()
        .copy_from_slice(&[1., 2., -3., -1., 3., 0.]);
    let values =
        Tensor::<1>::from_data(burn::tensor::TensorData::new(storage, [pitch * 2 + 6]), &d);
    let input = values.clone().narrow(0, pitch, 6).reshape([2, 3]);
    let view = super::super::raw(&input).unwrap();
    let full = super::super::raw(&values).unwrap();
    assert_eq!(
        view.handle.memory.binding().id(),
        full.handle.memory.binding().id()
    );
    let rhs = right(&d);
    let product = try_product(input.clone(), rhs.clone()).unwrap();
    assert_eq!(download(product).unwrap(), [-8., -8., 8., 10.]);
    let transposed = try_product(rhs.transpose(), input.transpose()).unwrap();
    assert_eq!(download(transposed).unwrap(), [-8., 8., -8., 10.]);
}

#[test]
fn resolves_producers_before_multiplying_across_streams() {
    let d = Device::cuda(0);
    if !super::super::eager_cuda(&d) {
        return;
    }
    let producer = StreamId::allocate();
    let consumer = StreamId::allocate();
    for n in 1..=8 {
        let f = n as f32;
        let a = producer.executes(|| left(&d) * f);
        let b = right(&d);
        let out = consumer.executes(|| try_product(a, b).unwrap());
        assert_eq!(download(out).unwrap(), [-8. * f, -8. * f, 8. * f, 10. * f]);
    }
}

// None selects plain GEMM. Some selects a bias epilogue with or without ReLU.
// A capability miss is distinct from a failed launch or a wrong answer.
fn temporary_products(d: &Device, relu: Option<bool>) -> Result<bool, Error> {
    const X: [usize; 2] = [1024, 2048];
    const W: [usize; 2] = [2048, 512];
    const B: [usize; 1] = [512];
    let producer = StreamId::allocate();
    let consumer = StreamId::allocate();
    for i in 1..=8 {
        let scale = i as f32;
        let (x, w, bias) = producer.executes(|| {
            (
                Tensor::<2>::full(X, scale, d),
                Tensor::<2>::ones(W, d),
                relu.map(|_| Tensor::<1>::full(B, -4096., d)),
            )
        });
        let result = consumer.executes(|| {
            #[cfg(feature = "cube-lt")]
            if let (Some(b), Some(relu)) = (&bias, relu) {
                return dense(&x, &w, b, relu);
            }
            try_product(x, w)
        });
        drop(bias);
        let Some(y) = result else {
            return Ok(false);
        };
        // No input tensor is still held by the caller. Ask the producer to
        // refill those exact sizes before the first read waits for GEMM.
        let scratch = producer.executes(|| {
            let biases = std::array::from_fn::<_, 8, _>(|_| Tensor::<1>::full(B, 37., d));
            (biases, Tensor::<2>::zeros(X, d), Tensor::<2>::zeros(W, d))
        });
        let values = consumer.executes(|| download(y))?;
        drop(scratch);
        let product = scale * 2048.;
        let expected = match relu {
            None => product,
            Some(false) => product - 4096.,
            Some(true) => (product - 4096.).max(0.),
        };
        assert_eq!(values.len(), 1024 * 512);
        assert!(
            values.iter().all(|v| v.to_bits() == expected.to_bits()),
            "temporary input overwritten in round {i}, relu={relu:?}"
        );
    }
    Ok(true)
}

#[test]
fn temporary_inputs_survive_producer_reuse() -> Result<(), Error> {
    let d = Device::cuda(0);
    if super::super::eager_cuda(&d) {
        assert!(temporary_products(&d, None)?);
        #[cfg(feature = "cube-lt")]
        for relu in [false, true] {
            let _ = temporary_products(&d, Some(relu))?;
        }
    }
    Ok(())
}

#[cfg(feature = "cube-lt")]
#[test]
#[ignore = "requires eager CUDA and both zero-workspace cuBLASLt epilogues"]
fn require_both_lt_epilogues() -> Result<(), Error> {
    let d = Device::cuda(0);
    assert!(super::super::eager_cuda(&d));
    for relu in [false, true] {
        assert!(temporary_products(&d, Some(relu))?, "Lt miss, relu={relu}");
    }
    Ok(())
}

fn poison<const D: usize>(t: &Tensor<D>) {
    let binding = Cuda::eager(t.clone().try_into_primitive::<Cuda>().ok().unwrap())
        .unwrap()
        .handle
        .binding();
    DeviceHandle::<Server>::new(binding.service.device).submit(move |server| {
        let _ = cubecl_server::stream::ExecuteScope::over(server, binding.stream, vec![binding])
            .execute(|_| Err::<(), _>(error("injected input failure")))
            .into_result();
    });
}

#[test]
fn failed_input_poisoning_reaches_output_and_is_local() {
    let d = Device::cuda(0);
    if !super::super::eager_cuda(&d) {
        return;
    }
    let a = left(&d);
    poison(&a);
    assert!(try_product(a, right(&d)).unwrap().try_into_data().is_err());
    assert_eq!(
        download(try_product(left(&d), right(&d)).unwrap()).unwrap(),
        [-8., -8., 8., 10.]
    );
}

#[cfg(feature = "cuda-graph")]
#[test]
fn graph_retains_intermediate_products_between_replays() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !super::super::eager_cuda(&d) {
        return Ok(());
    }
    let l = left(&d);
    let r = right(&d);
    let mut graph = crate::_capture::Recording::new(&d, || {
        let hidden = try_product(l.clone(), r.clone()).ok_or(Error::Dimensions)?;
        try_product(hidden, l.clone()).ok_or(Error::Dimensions)
    })?;
    let other = StreamId::allocate();
    for n in 0..8 {
        // Keep another product alive during replay. Exercise both allocator
        // reuse on this stream and rebinding the handle on another stream.
        let multiply = || try_product(left(&d), right(&d)).unwrap() + 37.;
        let tmp = if n % 2 == 0 {
            multiply()
        } else {
            other.executes(multiply)
        };
        // SAFETY: both read-only inputs are local, private and live for
        // the entire recording. The host download waits on this stream.
        let out = unsafe { graph.read(|x| download(x.clone())) }?;
        assert_eq!(out, [0., -40., 24., -2., 46., -24.]);
        assert_eq!(download(tmp)?, [29., 29., 45., 47.]);
    }
    Ok(())
}

#[cfg(feature = "cube-lt")]
fn dense(x: &Tensor<2>, w: &Tensor<2>, bias: &Tensor<1>, relu: bool) -> Option<Tensor<2>> {
    let x = x.clone().try_into_primitive::<Cuda>().ok()?;
    let w = w.clone().try_into_primitive::<Cuda>().ok()?;
    let bias = bias.clone().try_into_primitive::<Cuda>().ok()?;
    try_affine(&x, &w, &bias, relu).map(Tensor::<2>::from_primitive::<Cuda>)
}

#[cfg(feature = "cube-lt")]
#[test]
fn epilogue_reads_every_bias_and_validates_layout() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !super::super::eager_cuda(&d) {
        return Ok(());
    }
    let x = left(&d);
    let w = right(&d);
    let producer = StreamId::allocate();
    let b = producer.executes(|| Tensor::<1>::from_floats([1., -13.], &d) + 2.);
    let short = Tensor::<1>::from_floats([5.], &d);
    let wt = Tensor::from_floats([[1., 3., 5.], [2., 4., 6.]], &d).transpose();
    assert!(dense(&x, &w, &short, false).is_none());
    assert!(dense(&x, &wt, &b, true).is_none());
    // Older libraries may lack a zero-workspace epilogue. A miss hands
    // the projection back to the ordinary product and activation.
    if let Some(z) = dense(&x, &w, &b, false) {
        assert_eq!(download(z)?, [-5., -19., 11., -1.]);
    }
    if let Some(z) = dense(&x, &w, &b, true) {
        assert_eq!(download(z)?, [0., 0., 11., 0.]);
    }
    let b = Tensor::<1>::from_floats([f32::NAN, -10.], &d);
    if let Some(z) = dense(&x, &w, &b, true) {
        let z = download(z)?;
        assert!(
            matches!(z.as_slice(), [a, b, c, d] if a.is_nan() && c.is_nan() && b.to_bits() == 0 && d.to_bits() == 0)
        );
    }
    Ok(())
}

#[cfg(all(feature = "cube-lt", feature = "cuda-graph"))]
#[test]
fn epilogue_retains_bias_for_all_graph_replays() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !super::super::eager_cuda(&d) {
        return Ok(());
    }
    let x = left(&d);
    let w = right(&d);
    let b = Tensor::<1>::from_floats([3., -11.], &d);
    if dense(&x, &w, &b, true).is_none() {
        return Ok(());
    }
    let mut graph = crate::_capture::Recording::new(&d, || {
        dense(&x, &w, &(b.clone() + 1.), true).ok_or(Error::Dimensions)
    })?;
    for i in 1..=6 {
        let tmp = b.clone() * (i as f32);
        // SAFETY: inputs are private to this test. Reading waits on this stream.
        let out = unsafe { graph.read(|t| download(t.clone())) }?;
        assert_eq!(out, [0., 0., 12., 0.]);
        drop(tmp);
    }
    Ok(())
}

#[cfg(feature = "cube-lt")]
#[test]
fn failed_projection_inputs_cannot_trigger_a_second_launch() {
    let d = Device::cuda(0);
    if !super::super::eager_cuda(&d) {
        return;
    }
    for failed in 0..3 {
        let x = left(&d);
        let w = right(&d);
        let b = Tensor::<1>::from_floats([3., -11.], &d);
        match failed {
            0 => poison(&x),
            1 => poison(&w),
            _ => poison(&b),
        }
        // A poisoned input fails before heuristic selection. Returning
        // None here would incorrectly send the call to the fallback.
        for relu in [false, true] {
            assert!(dense(&x, &w, &b, relu).unwrap().try_into_data().is_err());
        }
    }
}
