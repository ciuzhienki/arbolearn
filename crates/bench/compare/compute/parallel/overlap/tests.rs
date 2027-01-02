//! Hand inputs only. No study key or answer table.
use super::*;
use crate::contrast::{slots, tick, TICKS};
use crate::model::{cumulative, inverse, Record, Q, R};

#[test]
fn inverse_edges_and_exact_residuals() {
    for tilt in [-3, -2, 2, 3] {
        for i in [0, 1, Q / 2 - 1, Q / 2, Q - 2, Q - 1] {
            let z = 2 * i + 1 - Q;
            for residual in [true, false] {
                let lo = cumulative(i, tilt, residual);
                let hi = cumulative(i + 1, tilt, residual);
                let mass = if residual {
                    16 * (tilt.signum() * z).max(0)
                } else {
                    R + tilt * z
                };
                assert_eq!(hi - lo, mass);
                if hi > lo {
                    assert_eq!(inverse(lo, tilt, residual), i);
                    assert_eq!(inverse(hi - 1, tilt, residual), i);
                }
            }
        }
    }
}

#[test]
fn stratum_boundary_can_split_a_bin() {
    // At Q = 8 and tilt 3, the interval of bin 5 crosses the half.
    assert_eq!(contrast::split_mass(115, 156, 128), [13, 28]);
    let tilt = 3;
    let bin = inverse(D / 2, tilt, false);
    let [a, b, c, d] = slots(bin, tilt);
    assert!(a > 0 && b > 0);
    assert_eq!(a + b, R + tilt * (2 * bin + 1 - Q));
    assert_eq!(a + b + c + d, 2 * R);
}

#[test]
fn exact_ties_and_closest_neighbors() {
    let divisor = 1 << 90;
    for eighths in -2..=2 {
        let point = eighths * (UNIT / 8) * divisor;
        for delta in [-1, 0, 1] {
            let score = I::from(tick(point + delta, divisor));
            assert_eq!(score, eighths * (TICKS / 8) + I::from(delta > 0));
        }
    }
}

#[test]
fn conditioning_respects_common_offsets() {
    let rows = [
        Record {
            bin: 1,
            y: 6 * UNIT,
        },
        Record {
            bin: Q - 1,
            y: -6 * UNIT,
        },
        Record {
            bin: Q / 2,
            y: 3 * UNIT,
        },
        Record {
            bin: 5,
            y: -4 * UNIT,
        },
    ];
    let mut a = [0; 12];
    let mut b = a;
    let shift = UNIT / 2;
    estimate(Design::Independent, rows, 3, 0, &mut a);
    let moved = rows.map(|x| Record {
        y: x.y + shift,
        ..x
    });
    estimate(Design::Independent, moved, 3, shift, &mut b);
    assert_ne!(a[3], a[4]);
    for i in 0..12 {
        assert_eq!(a[i] == b[i], i != 7);
    }
}

#[test]
fn constant_returns_and_mirror_pairs() {
    for word in [0, D / 8, D / 2, D - 1] {
        let raw = [word; WORDS];
        let task = Task {
            tilt: 2,
            direction: -1,
            edge: false,
        };
        let observed = generate(task, Design::Mirror, &raw).map(|x| x.expose(0, 1));
        for i in 0..2 {
            assert_eq!(observed[i].bin + observed[i + 2].bin, Q - 1);
            assert!(observed[i].y < observed[i + 2].y);
        }
        let flat = generate(task, Design::Strata, &raw).map(|x| Record {
            y: UNIT,
            ..x.expose(0, 0)
        });
        let mut values = [0; 5];
        estimate(Design::Strata, flat, 2, 0, &mut values);
        assert_eq!(values[..2], [0, 0]);
    }
}

#[test]
fn packet_lengths_and_invalid_input() {
    let mut out = Vec::new();
    let data = [0; 512];
    run(0, 1, &data[..], &mut out).unwrap();
    assert_eq!(out.len(), PER_BLOCK * PACKET_BYTES);
    assert!(run(0, 1, &data[..511], io::sink()).is_err());
    assert!(run(0, 1, &[0u8; 513][..], io::sink()).is_err());
}

#[test]
fn product_ceiling_bounds() {
    let factor: I = 7 * Q;
    let packet = 24 * factor.pow(4);
    let gross = packet * 4 * 7 * UNIT;
    assert!(gross < (1 << 107));
    assert!(gross * 32 < (1 << 112));
    assert_eq!(tick(gross, 2 * packet), (14 * TICKS) as i32);
    assert_eq!(tick(-gross, 2 * packet), (-14 * TICKS) as i32);
}

#[test]
#[should_panic]
fn reject_overflow_even_in_optimized_builds() {
    let a = std::hint::black_box(I::MAX);
    let _ = tick(a, 1);
}
