//! Round integer ratios to the nearest binary64 value, with ties to even.

const FRACTION: u32 = f64::MANTISSA_DIGITS - 1;

/// Round `n / d` once to the nearest `f64`, breaking ties to even.
///
/// Both counts may span all 128 bits. The quotient can exceed one, as in an inverse sampling weight. A zero denominator returns `None`.
///
/// ```
/// use arbolearn_sampling::count_ratio;
///
/// let n = 1_u128 << 53;
/// assert_eq!(count_ratio(n, n + 1), Some(1_f64.next_down()));
/// assert_eq!(count_ratio(7, 2), Some(3.5));
/// assert_eq!(count_ratio(1, 0), None);
/// ```
#[inline]
#[must_use]
pub fn count_ratio(n: u128, d: u128) -> Option<f64> {
    const EXACT: u128 = 1 << f64::MANTISSA_DIGITS;
    if d == 0 {
        return None;
    }
    if n <= EXACT && d <= EXACT {
        return Some(n as u64 as f64 / d as u64 as f64);
    }
    if n == 0 || n == d {
        return Some(f64::from(n != 0));
    }
    if n < d && d.leading_zeros() >= f64::MANTISSA_DIGITS {
        return Some(probability(n, d));
    }
    Some(wide(n, d))
}

// Compare the remainder with its distance from the divisor to avoid doubling it. A carry out of the fraction advances the exponent.
fn rounded(bits: u64, remainder: u128, divisor: u128) -> f64 {
    let gap = divisor - remainder;
    let up = remainder > gap || (remainder == gap && bits & 1 != 0);
    f64::from_bits(bits + u64::from(up))
}

// For 0 < n < d < 2^75, choose e so d <= n * 2^e < 2d. Another 52 bits of shift fit in u128, giving a 53-bit quotient in one division.
#[cold]
fn probability(n: u128, d: u128) -> f64 {
    let gap = n.leading_zeros() - d.leading_zeros();
    let exponent = gap + u32::from((n << gap) < d);
    let dividend = n << (exponent + FRACTION);
    let q = (dividend / d) as u64;
    // The leading bit of q supplies one unit of exponent.
    let base = 1_f64.to_bits() - (u64::from(exponent + 1) << FRACTION);
    rounded(base + q, dividend % d, d)
}

#[cold]
fn wide(n: u128, d: u128) -> f64 {
    // Align both leading ones. Their ratio is in (1/2, 2). Every possible positive result is a normal f64.
    let top = n << n.leading_zeros();
    let divisor = d << d.leading_zeros();
    let mut exponent =
        (1_f64.to_bits() >> FRACTION) + u64::from(d.leading_zeros()) - u64::from(n.leading_zeros());
    let mut remainder = if top >= divisor {
        top - divisor
    } else {
        // The leading one of the quotient costs an extra shift. Since 2 * top > divisor, subtract the gap directly.
        exponent -= 1;
        top - (divisor - top)
    };
    let mut bits = exponent << FRACTION;
    for bit in (0..FRACTION).rev() {
        // Keep 0 <= remainder < divisor. Double only if the result fits below the divisor. Otherwise compute 2 * remainder - divisor by subtraction.
        let gap = divisor - remainder;
        if remainder >= gap {
            remainder -= gap;
            bits |= 1 << bit;
        } else {
            remainder += remainder;
        }
    }
    rounded(bits, remainder, divisor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_and_extreme_counts() {
        assert_eq!(count_ratio(0, 0), None);
        assert_eq!(count_ratio(u128::MAX, 0), None);
        assert_eq!(count_ratio(0, u128::MAX), Some(0.));
        assert_eq!(count_ratio(u128::MAX, u128::MAX), Some(1.));
        assert_eq!(count_ratio(1, u128::MAX), Some(2_f64.powi(-128)));
        assert_eq!(count_ratio(u128::MAX, 1), Some(2_f64.powi(128)));
    }

    #[test]
    fn halfway_and_one_integer_either_side() {
        for shift in 54..=127 {
            let d = 1_u128 << shift;
            let half = d >> 53;
            let next = 1_f64.next_up();
            let below = d - half / 2;
            assert_eq!(count_ratio(below - 1, d), Some(1_f64.next_down()));
            assert_eq!(count_ratio(below, d), Some(1.));
            assert_eq!(count_ratio(d + half, d), Some(1.));
            assert_eq!(count_ratio(d + half + 1, d), Some(next));
            assert_eq!(count_ratio(d + 3 * half - 1, d), Some(next));
            assert_eq!(count_ratio(d + 3 * half, d), Some(next.next_up()));
        }
    }

    #[test]
    fn scaled_exact_operands_cover_all_exponents() {
        // Keep each operand exactly representable even when it uses the top bit.
        for i in 0..128 {
            let n = (1_u128 << i) | ((1_u128 << i) >> 3);
            for j in 0..128 {
                let d = (1_u128 << j) | ((1_u128 << j) >> 1);
                assert_eq!(count_ratio(n, d), Some(n as f64 / d as f64));
            }
        }
    }

    #[test]
    fn short_division_agrees_with_bitwise_division_at_every_shift() {
        for bits in 54..=75 {
            let base = 1_u128 << (bits - 1);
            for d in [base, base + 1, 2 * base - 1] {
                for i in 0..bits - 1 {
                    let leading = 1_u128 << i;
                    for n in [leading, 2 * leading - 1, d - leading] {
                        assert_eq!(count_ratio(n, d), Some(wide(n, d)));
                    }
                }
            }
        }
    }
}
