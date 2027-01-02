// Include at the end of burn/src/_network/dense.rs in a disposable source copy.
// The rounded sum models finite input rounding. It does not identify the GPU instruction.
#[cfg(all(test, feature = "cube-blas", not(feature = "cpu")))]
#[test]
#[allow(clippy::unwrap_used)]
fn inspect_backend_precision() {
    use burn::module::Module;
    let d = crate::default_device();
    let layer = super::layer(2, 3, &d, &mut arbolearn::rng::Rng::new(1)).unwrap();
    let trainable = layer.clone().to_device(&d.clone().autodiff()).train();
    let bad = Tensor::<2>::from_floats([[f32::NAN, 2.]], &d)
        .autodiff()
        .require_grad();
    let w = layer
        .weight
        .val()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let grads = project::apply::<true>(&trainable, &bad)
        .unwrap()
        .sum()
        .backward();
    let reference = activation::relu(trainable.forward(bad.clone()))
        .sum()
        .backward();
    let accelerated = bad
        .grad(&grads)
        .unwrap()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let plain = bad
        .grad(&reference)
        .unwrap()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    // Nearest-even, keeping ten fraction bits for these finite operands.
    let tf = |x: f32| {
        f32::from_bits(x.to_bits().wrapping_add(0xfff + ((x.to_bits() >> 13) & 1)) & !0x1fff)
    };
    let exact = w
        .chunks_exact(3)
        .map(|r| r.iter().sum::<f32>())
        .collect::<Vec<_>>();
    let rounded = w
        .chunks_exact(3)
        .map(|r| r.iter().copied().map(tf).sum::<f32>())
        .collect::<Vec<_>>();
    println!(
        "dx_project={accelerated:?} dx_burn={plain:?} dx_f32={exact:?} dx_rounded={rounded:?} w={w:?}"
    );
    for hi in [0.5 * f32::MAX, 3. * 2.0_f32.powi(125)] {
        let x = Tensor::<2>::from_floats([[2.]], &d);
        let w = Tensor::<2>::from_floats([[500.0, hi, -hi, 0.5]], &d);
        let scores = x.matmul(w).into_data().try_into_vec::<f32>().unwrap();
        println!("scores={scores:?} fp32={} tf32={}", 2. * hi, 2. * tf(hi));
    }
}
