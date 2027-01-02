//! Float32 ReLU for packed projections and residual blocks. Keep the
//! comparison direction used by Burn and the CubeCL projection. Multiplying
//! by a mask would retain signed zero and could leak a non-finite derivative.

#[inline]
pub(crate) fn gate(activation: f32, upstream: f32) -> f32 {
    if activation <= 0. { 0. } else { upstream }
}

#[inline]
pub(crate) fn relu(x: f32) -> f32 {
    gate(x, x)
}

/// Add a bias vector to a contiguous product, optionally applying ReLU.
#[inline]
pub(crate) fn bias<const RELU: bool>(product: &mut [f32], offsets: &[f32]) {
    // Both callers already validate the shape before matrix multiplication.
    debug_assert!(product.len().is_multiple_of(offsets.len()));
    for row in product.chunks_exact_mut(offsets.len()) {
        for (out, &b) in row.iter_mut().zip(offsets) {
            let x = *out + b;
            *out = if RELU { relu(x) } else { x };
        }
    }
}

#[test]
fn fused_and_plain_bias_follow_the_same_scalar_edges() {
    let tiny = f32::from_bits(1);
    let b = [-0., 1., 0., -1., 0., 0., 1.];
    let mut raw = [-0., -1., -tiny, 2., f32::NAN, tiny, f32::NEG_INFINITY].repeat(2);
    let mut activated = raw.clone();
    bias::<false>(&mut raw, &b);
    bias::<true>(&mut activated, &b);
    for (x, y) in raw.into_iter().zip(activated) {
        if x.is_nan() {
            assert!(y.is_nan());
        } else {
            let target = if x <= 0. { 0. } else { x };
            assert_eq!(y.to_bits(), target.to_bits());
        }
        let masked = gate(y, f32::NAN);
        if x <= 0. {
            assert_eq!(masked.to_bits(), 0);
        } else {
            assert!(masked.is_nan());
            assert_eq!(gate(y, -0.).to_bits(), (-0f32).to_bits());
        }
    }
}
