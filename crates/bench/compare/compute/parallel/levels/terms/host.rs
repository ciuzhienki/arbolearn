// The host keeps a separate low part for each sum.
fn roundoff<F: Number>(a: F, b: F, sum: F) -> F {
    if a.into().abs() > b.into().abs() {
        (a - sum) + b
    } else {
        (b - sum) + a
    }
}

fn conditional<F: Number>(image: &Image<F>, d: &Shape, values: &[F], i: usize) -> F {
    let start = image.index[d.s + 1 + i] as usize;
    let end = image.index[d.s + 2 + i] as usize;
    let base = 3 * d.s + 2 * d.a;
    let weights = &image.data[base..];
    let pair = |k: usize| {
        let j = image.index[d.s + d.a + 2 + k] as usize;
        (weights[d.e + k], weights[2 * d.e + k] * values[j])
    };
    let (r0, c0) = pair(start);
    if start + 1 == end {
        return r0 + c0;
    }
    let equal = weights[start..end].iter().all(|&w| w == weights[start]);
    let zero = F::narrow(0.);
    let (mut r, mut c, mut dr, mut dc) = (zero, zero, zero, zero);
    let mut constant = true;
    for (k, &weight) in weights.iter().enumerate().take(end).skip(start) {
        let (a, b) = pair(k);
        constant &= a == r0 && b == c0;
        let w = if equal { F::narrow(1.) } else { weight };
        let (x, y) = (a * w, b * w);
        let (rs, cs) = (r + x, c + y);
        dr = dr + roundoff(r, x, rs);
        dc = dc + roundoff(c, y, cs);
        r = rs;
        c = cs;
    }
    if constant {
        return r0 + c0;
    }
    let sum = r + c;
    let scale = F::narrow(if equal { (end - start) as f64 } else { 1. });
    let estimate = (sum + (roundoff(r, c, sum) + (dr + dc))) / scale;
    if estimate.into().is_finite() {
        estimate
    } else {
        fallback(image, d, values, i)
    }
}
