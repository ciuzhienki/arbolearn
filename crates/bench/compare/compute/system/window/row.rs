//! Compare the same hidden input alone and in a batch, including the ReLU boundary.

fn project(rows: usize, inner: usize, out: usize) -> u32 {
    let e = f32::EPSILON;
    let mut input = vec![0.; inner];
    input[0] = 1.;
    input[1] = (1. + e) / 16.;
    let mut matrix = vec![0.; inner * out];
    matrix[0] = 1. / 16.;
    matrix[out] = e - 1.;
    let mut result = vec![0.; rows * out];
    product::<false, false, false>(&input.repeat(rows), &matrix, &mut result, rows, inner, out);
    assert!(result.chunks_exact(out).all(|row| row == &result[..out]));
    result[0].max(0.).to_bits()
}

fn main() {
    let e = f32::EPSILON;
    let fused = ((1. + e) / 16.).mul_add(e - 1., 1. / 16.);
    let split = ((1. + e) / 16.) * (e - 1.) + 1. / 16.;
    assert_eq!((fused, split), (2f32.powi(-50), 0.));
    println!(
        "fused={:08x} split={:08x}",
        fused.to_bits(),
        split.to_bits()
    );
    for (inner, out) in [(3, 2), (13, 127), (13, 128)] {
        let values = [1, 2, 4, 10].map(|n| project(n, inner, out));
        println!("shape={inner}x{out} rows=1,2,4,10 bits={values:08x?}");
    }
}
