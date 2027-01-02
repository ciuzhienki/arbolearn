//! Certify the forward gain of a single integer fill. See `certify.md`.

fn down(x: u128) -> f64 {
    (x as f64).next_down()
}

fn up(x: u128) -> f64 {
    (x as f64).next_up()
}

// The logarithms only suggest the fill. Round a small deficit from the maximum before subtracting it in integers.
fn choose(top: u64, loss: f64) -> u64 {
    if loss < 0.5 {
        let gap = top as f64 * -(-loss).exp_m1();
        top.saturating_sub(gap.round() as u64)
    } else {
        (top as f64 * (-loss).exp()).round() as u64
    }
}

// Lower bound on (R + (Bk - A)(Z - Pk)/(Pk))/Z. Form both differences exactly.
fn endpoint(r: f64, bk: u128, a: u128, x: u128, z: u128) -> Option<f64> {
    let d = bk.abs_diff(a);
    let e = z.abs_diff(x);
    let correction = if d == 0 || e == 0 {
        0.
    } else if (bk > a) == (z > x) {
        ((down(d) * down(e)).next_down() / up(x)).next_down()
    } else {
        -((up(d) * up(e)).next_up() / down(x)).next_up()
    };
    let numerator = (r + correction).next_down();
    let bound = (numerator / up(z)).next_down();
    (bound > 0. && bound.is_finite()).then_some(bound)
}

/// For distinct paid labels return a common unpaid multiplier and a positive gain bound in natural units.
///
/// Use exact integer products for all weights. A missing result gives no certificate.
pub fn proposal(total: u64, paid: &[u64], m: &[u64], low: u64, high: u64) -> Option<(u64, f64)> {
    if low == 0 || low >= high || paid.len() != m.len() {
        return None;
    }
    let first = *m.iter().min()?;
    let top = *m.iter().max()?;
    if first < low || top > high || first == top {
        return None;
    }
    let (mut b, mut a, mut loss) = (0_u64, 0_u128, 0.);
    for (&p, &value) in paid.iter().zip(m) {
        b = b.checked_add(p)?;
        if p == 0 || b >= total {
            return None;
        }
        let weight = u128::from(p) * u128::from(value);
        a += weight;
        loss += weight as f64 * ((top - value) as f64 / value as f64).ln_1p();
    }
    let fill = choose(top, loss / a as f64).clamp(first, top);
    let k = u128::from(fill);
    let mut r = 0.;
    for (&p, &value) in paid.iter().zip(m) {
        let y = u128::from(value);
        let d = y.abs_diff(k);
        if d != 0 {
            // Jensen's inequality applied to the integral remainder of m log(m/k).
            let product = (down(u128::from(p) * d) * down(3 * d)).next_down();
            let term = (product / up(2 * (2 * k + y))).next_down();
            r = (r + term).next_down();
        }
    }
    let u = u128::from(total - b);
    let endpoint_gain = |t| endpoint(r, u128::from(b) * k, a, u128::from(total) * k, a + u * t);
    let bound = endpoint_gain(u128::from(low))?.min(endpoint_gain(u128::from(high))?);
    Some((fill, bound))
}

#[cfg(test)]
mod tests {
    use super::proposal;

    #[test]
    fn reject_invalid_and_inactive_menus() {
        let p = [1, 1];
        let m = [1, 4];
        let top = u64::MAX;
        for (total, paid, value, low, high) in [
            (0, &p[..], &m[..], 1, 4),
            (3, &[], &[], 1, 4),
            (3, &p, &m[..1], 1, 4),
            (3, &p, &m, 0, 4),
            (3, &p, &m, 4, 4),
            (3, &p, &m, 4, 1),
            (3, &p, &m, 2, 4),
            (3, &p, &m, 1, 3),
            (3, &[0, 1], &m, 1, 4),
            (3, &p, &[2, 2], 1, 4),
            (2, &p, &m, 1, 4),
            (top, &[top - 1, 2], &m, 1, 4),
        ] {
            assert_eq!(proposal(total, paid, value, low, high), None);
        }
    }

    #[test]
    fn rounding_can_reverse_the_gain() {
        assert_eq!(proposal(4, &[1, 1], &[1, 2], 1, 2), None);
        let (k, bound) = proposal(3, &[1, 1], &[1, 4], 1, 4).unwrap();
        assert_eq!(k, 3);
        assert!(bound > 0.11);
    }

    #[test]
    fn preserve_integer_differences_near_the_limit() {
        let top = u64::MAX;
        let (k, bound) = proposal(3, &[1, 1], &[top - 2, top], 1, top).unwrap();
        assert_eq!(k, top - 1);
        assert!(bound > 0. && bound < 1e-38);
    }
}
