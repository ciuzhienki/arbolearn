//! Dense policies and sparse draws use the same rounded integer ratios.

fn probability(count: u64, total: u128) -> f64 {
    super::Samples::count_ratio(u128::from(count), total)
}

// On a dense row each input is a u32 visit count represented exactly in f64. Up to this width the sum is exact too, even with u32::MAX visits everywhere. The scalar fast path supplies the total it already checked.
#[inline]
pub(super) fn normalize_counts(
    weights: &mut [f64],
    subtotal: Option<u64>,
) -> Result<(), super::Error> {
    const EXACT_WIDTH: usize = 1 << (f64::MANTISSA_DIGITS - u32::BITS);
    let mass = if weights.len() <= EXACT_WIDTH {
        subtotal.map_or_else(|| weights.iter().sum(), |n| n as f64)
    } else {
        // The scalar pass uses wrapping addition. A row of at most (2^64 - 1) / (2^32 - 1) entries cannot have wrapped.
        const FITS_U64: u64 = u64::MAX / u32::MAX as u64;
        let total = match subtotal {
            Some(n) if weights.len() as u64 <= FITS_U64 => u128::from(n),
            _ => weights.iter().map(|&n| u128::from(n as u32)).sum(),
        };
        if total as f64 as u128 != total {
            normalize_wide(weights, total);
            return Ok(());
        }
        total as f64
    };
    if mass == 0. {
        return Err(super::Error::NoVisits);
    }
    for p in weights {
        *p /= mass;
    }
    Ok(())
}

#[cold]
fn normalize_wide(weights: &mut [f64], total: u128) {
    let mut probability = probabilities(total);
    for w in weights {
        *w = probability(*w as u64);
    }
}

// The nonnegative counts share this exact total. When it fits in 53 bits, every numerator does too. Otherwise reuse the previous exact quotient across repeated counts, including masked zero runs.
#[inline]
pub(super) fn probabilities(total: u128) -> impl FnMut(u64) -> f64 {
    debug_assert_ne!(total, 0);
    let exact = (total <= 1_u128 << f64::MANTISSA_DIGITS).then_some(total as u64 as f64);
    let (mut previous, mut p) = (0, 0.);
    move |n| {
        if let Some(mass) = exact {
            return n as f64 / mass;
        }
        if n != previous {
            p = probability(n, total);
            previous = n;
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{Branch, Rule, VisitSampler};

    #[test]
    fn dense_visits_keep_an_odd_total_above_the_exact_float_range() {
        // (2^32 - 1) * 2^21 + 2^21 + 1 = 2^53 + 1.
        let n = 1 << 21;
        let common = f64::from(u32::MAX);
        let mut weights = vec![common; n];
        weights.extend([0., (n + 1) as f64]);
        let total = (1_u128 << 53) + 1;
        let expected = probability(u64::from(u32::MAX), total);
        assert_ne!(expected, common / total as f64);
        for hint in [None, Some(total as u64)] {
            normalize_counts(&mut weights, hint).unwrap();
            assert_eq!(weights[0], expected);
            assert_eq!(weights[n - 1], expected);
            assert_eq!(weights[n], 0.);
            assert_eq!(weights[n + 1], probability((n + 1) as u64, total));
            weights[..n].fill(common);
            weights[n + 1] = (n + 1) as f64;
        }
    }

    #[test]
    fn branch_probabilities_match_exact_ratios_across_repeated_runs() {
        let exact = 1_u64 << f64::MANTISSA_DIGITS;
        for large in [0, exact - 4, exact - 3, exact - 2, u64::MAX] {
            let counts = [0, 1, 1, large, 0, 0, 1];
            let total = counts.iter().map(|&n| u128::from(n)).sum();
            let branches = counts.map(|visits| Branch {
                action: (),
                visits,
                value: 1.,
            });
            let mut policy = [f64::NAN; 7];
            assert_eq!(
                Rule::Visits.write_branches(0, &branches, &mut policy),
                Ok(1.)
            );
            for (n, p) in counts.into_iter().zip(policy) {
                assert_eq!(p.to_bits(), probability(n, total).to_bits());
            }
        }
    }

    #[test]
    fn rare_intervals_contribute_even_after_a_very_large_first_count() {
        let n = 1_u64 << 54;
        let masses = [n, 1, 0, 1, 2, 1, 1, 1, 1];
        let row = masses.into_iter().collect::<VisitSampler>();
        let branches = masses.map(|visits| Branch {
            action: (),
            visits,
            value: 1.,
        });
        let mut policy = [0.; 9];
        assert_eq!(
            Rule::Visits.write_branches(0, &branches, &mut policy),
            Ok(1.)
        );
        for (i, &p) in policy.iter().enumerate() {
            assert_eq!(row.probability(i), Some(p));
            assert_eq!(p, masses[i] as f64 / (n + 8) as f64);
        }
        assert!(policy[0] < 1.);
    }

    #[test]
    fn visit_frequencies_round_the_integer_ratio_only_once() {
        let n = 1_u64 << 53;
        let half = (1_u64 << 63) + 1024;
        for (masses, expected) in [
            ([n - 1, 1], 1_f64.next_down()),
            ([n, 1], 1_f64.next_down()),
            // One less than 2^64 in the denominator breaks a midpoint tie.
            ([half, u64::MAX - half], 0.5_f64.next_up()),
            // Both casts round to 2^64 if performed before division.
            ([u64::MAX, 2049], 1_f64.next_down()),
        ] {
            let row = masses.into_iter().collect::<VisitSampler>();
            assert_eq!(row.probability(0), Some(expected));
            let branches = masses.map(|visits| Branch {
                action: (),
                visits,
                value: 1.,
            });
            let mut policy = [0.; 2];
            assert_eq!(
                Rule::Visits.write_branches(0, &branches, &mut policy),
                Ok(1.)
            );
            assert_eq!(policy.first(), Some(&expected));
        }
    }
}
