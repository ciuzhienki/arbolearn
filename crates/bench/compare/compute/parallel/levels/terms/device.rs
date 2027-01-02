// Preserve the residuals of both components until the two sums meet.
#[cube]
fn roundoff<F: Float>(a: F, b: F, sum: F) -> F {
    if a.abs() > b.abs() {
        (a - sum) + b
    } else {
        (b - sum) + a
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn conditional<F: Float>(
    action: usize,
    s: usize,
    a: usize,
    e: usize,
    role: usize,
    index: &[u32],
    data: &[F],
    output: &[F],
) -> F {
    let base = 3 * s + 2 * a;
    let first = index[s + 1 + action] as usize;
    let end = index[s + 2 + action] as usize;
    let child = index[s + a + 2 + first] as usize;
    let r0 = data[base + e + first];
    let c0 = data[base + 2 * e + first] * output[role * s + child];
    let mut value = r0 + c0;
    if first + 1 < end {
        let one = F::cast_from(1.0_f32);
        let zero = F::cast_from(0.0_f32);
        let mut equal = true;
        for k in first + 1..end {
            if data[base + k] != data[base + first] {
                equal = false;
            }
        }
        let mut rewards = zero;
        let mut continuation = zero;
        let mut dr = zero;
        let mut dc = zero;
        let mut constant = true;
        for k in first..end {
            let j = index[s + a + 2 + k] as usize;
            let r = data[base + e + k];
            let c = data[base + 2 * e + k] * output[role * s + j];
            if r != r0 || c != c0 {
                constant = false;
            }
            let w = select(equal, one, data[base + k]);
            let rx = fma(w, r, zero);
            let cx = fma(w, c, zero);
            let rs = rewards + rx;
            let cs = continuation + cx;
            dr += roundoff::<F>(rewards, rx, rs);
            dc += roundoff::<F>(continuation, cx, cs);
            rewards = rs;
            continuation = cs;
        }
        if !constant {
            let total = rewards + continuation;
            let tail = roundoff::<F>(rewards, continuation, total) + (dr + dc);
            let scale = select(equal, F::cast_from(end - first), one);
            let estimate = (total + tail) / scale;
            if estimate.abs() <= F::max_value() {
                value = estimate;
            } else {
                value = fallback(action, s, a, e, role, index, data, output);
            }
        }
    }
    value
}
