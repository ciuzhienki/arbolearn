//! Evaluate interior decisions without a separate scan after the final mass probe.

use crate::stage;
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// The root still emits a policy. Each other slot only needs the player-zero value.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "cuda", cube)]
pub fn propagate(
    slot: usize,
    c: f64,
    direction: f64,
    estimate: f64,
    reward: f64,
    meta: &[u32],
    q: &mut [f64],
    policy: &mut [f64],
) -> f64 {
    let mut error = 0.0_f64;
    if slot == 0 {
        error = stage::propagate(0usize, c, direction, estimate, reward, meta, q, policy);
    } else {
        let size = stage::size(meta[slot]);
        let mut value = estimate;
        if size > 1 {
            let start = slot + 1;
            let end = slot + size;
            let second = start + stage::size(meta[start]);
            let mut expected = q[start];
            if second < end {
                let penalty = c / ((size - 1) as f64).sqrt();
                if second + stage::size(meta[second]) == end {
                    // Rationalize the smaller root and avoid subtracting nearly equal terms.
                    let mut hi = start;
                    let mut lo = second;
                    if direction * q[second] > direction * q[start] {
                        hi = second;
                        lo = start;
                    }
                    let a = stage::weight(meta[hi]) as f64;
                    let b = stage::weight(meta[lo]) as f64;
                    let total = a + b;
                    let gap = direction * (q[hi] - q[lo]);
                    let diff = total * (penalty - gap);
                    let disc = (diff * diff + 4.0_f64 * a * total * penalty * gap).sqrt();
                    let bad = 2.0_f64 * b * penalty / (total * (penalty + gap) + disc);
                    let good = if diff >= 0.0_f64 {
                        2.0_f64 * a * penalty / (diff + disc)
                    } else {
                        (disc - diff) / (2.0_f64 * total * gap)
                    };
                    // Check the two formulas independently. Interpolate from the more probable end.
                    error = (good + bad - 1.0_f64).abs();
                    expected = if good >= bad {
                        q[hi] + bad * (q[lo] - q[hi])
                    } else {
                        q[lo] + good * (q[hi] - q[lo])
                    };
                } else {
                    let mut best = direction * q[start];
                    let mut winners = 0u32;
                    let mut total = 0u32;
                    let mut i = start;
                    while i < end {
                        let score = direction * q[i];
                        let w = stage::weight(meta[i]);
                        if score > best {
                            best = score;
                            winners = 0u32;
                        }
                        if score == best {
                            winners += w;
                        }
                        total += w;
                        i += stage::size(meta[i]);
                    }
                    let mut d = winners as f64 / total as f64;
                    let mut steps = 0u32;
                    // Even a capped or stalled solve must normalize with the same offset it reports.
                    while steps <= 48u32 {
                        let mut mass = 0.0_f64;
                        let mut slope = 0.0_f64;
                        let mut weighted = 0.0_f64;
                        let mut j = start;
                        while j < end {
                            let gap = (best - direction * q[j]) / penalty;
                            let p = stage::weight(meta[j]) as f64 / (d + gap);
                            mass += p;
                            slope += p / (d + gap);
                            weighted += p * q[j];
                            j += stage::size(meta[j]);
                        }
                        if mass <= (1.0_f64 + 2e-14_f64) * total as f64
                            || d >= 1.0_f64
                            || steps == 48u32
                        {
                            error = (mass / total as f64 - 1.0_f64).abs();
                            expected = weighted / mass;
                            break;
                        }
                        d = (d + (mass - total as f64) / slope).min(1.0_f64);
                        steps += 1u32;
                    }
                }
            }
            value = (estimate + (size - 1) as f64 * expected) / size as f64;
        }
        q[slot] = value + reward;
    }
    error
}

#[cfg(all(test, not(feature = "cuda")))]
mod tests {
    use super::*;

    // Feed one completed sibling group into each branch. Poison descendants to catch a step of one.
    fn backup(children: &[(u32, u32, f64)], sign: f64, c: f64) -> f64 {
        let size = 1 + children.iter().map(|x| x.0).sum::<u32>();
        let mut meta = vec![stage::pack(1, 1, 0); size as usize + 1];
        let mut q = vec![f64::NAN; meta.len()];
        meta[1] = stage::pack(size, 1, 0);
        let mut slot = 2;
        for (i, &(count, weight, value)) in children.iter().enumerate() {
            meta[slot] = stage::pack(count, weight, i as u32);
            q[slot] = value;
            slot += count as usize;
        }
        let mut untouched = [42.; 33];
        let mut reference = q.clone();
        let residual = propagate(1, c, sign, 0., 0., &meta, &mut q, &mut untouched);
        let baseline = stage::propagate(1, c, sign, 0., 0., &meta, &mut reference, &mut untouched);
        assert_eq!(untouched, [42.; 33]);
        assert!(residual < 1e-11);
        if children.len() > 2 {
            assert_eq!(residual, baseline);
            assert_eq!(q[1], reference[1]);
        }
        q[1]
    }

    #[test]
    fn leaf_and_single_child_keep_the_prediction_and_incoming_reward() {
        let meta = [0, stage::pack(1, 1, 0)];
        let mut q = [9., f64::NAN];
        let error = propagate(1, 1., -1., -0.75, 1., &meta, &mut q, &mut [0.; 3]);
        assert_eq!((error, q), (0., [9., 0.25]));
        assert_eq!(backup(&[(3, 19, -0.5)], -1., 1.), -0.375);
    }

    #[test]
    fn closed_pair_changes_order_and_player_at_unit_gap() {
        for a in [1u32, 17, 32767] {
            for b in [1u32, 17, 32767] {
                for sign in [1., -1.] {
                    let target = sign * (f64::from(a) / f64::from(a + b)).sqrt() * 0.8;
                    let mut row = [(3, a, sign), (1, b, 0.)];
                    for _ in 0..2 {
                        let v = backup(&row, sign, 2.);
                        assert!((v - target).abs() <= 1e-14 * target.abs());
                        row.reverse();
                    }
                }
            }
        }
    }

    #[test]
    fn both_sides_of_the_quadratic_remain_resolved() {
        let row = [(1, 7, 0.), (1, 1, -1e-12)];
        assert!((backup(&row, 1., 1e6) * 1.5 + 1.25e-13).abs() < 1e-27);
        let row = [(1, 1, 0.), (1, 32767, -1e6)];
        let v = backup(&row, 1., 1e-6) * 1.5;
        assert!((v + 1e-6 / 2_f64.sqrt() * 32767. / 32768.).abs() < 1e-18);
    }

    #[test]
    fn final_probe_uses_the_same_weights_as_a_separate_scan() {
        let row = [(6, 6, 0.), (1, 1, 0.), (1, 1, -1e-12)];
        assert!((backup(&row, 1., 1e6) * 1.125 + 1.25e-13).abs() < 1e-27);
        let mut row = [(3, 32767, -1.); 32];
        row[20] = (12, 1, 1.);
        for c in [1e-6, 1., 1e6] {
            for sign in [1., -1.] {
                assert!(backup(&row, sign, c).is_finite());
            }
        }
        row[20].2 = -1.;
        assert!(backup(&row, 1., 1.).is_finite());
    }
}
