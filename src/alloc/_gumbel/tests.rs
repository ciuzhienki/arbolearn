use super::*;
use crate::alloc::{Waterfill, deficits, track};
use crate::rng::Rng;

#[test]
fn two_completed_arms_match_the_sparse_packet_rule_in_both_orders() {
    let mut work = Waterfill::new();
    let mut out = Vec::new();
    for c in [0, 1, 9, 1 << 53, u64::MAX / 2] {
        for prior in [0., 0.01, 0.5, 0.99999, 1.] {
            for (x, y) in [
                (-f64::MAX, f64::MAX),
                (0., -0.),
                (1e300, 1e300),
                (1., 1. + f64::EPSILON),
                (0.75, -2.),
            ] {
                let a = Touched {
                    edge: 1,
                    prior,
                    q: x,
                    count: c,
                };
                let b = Touched {
                    edge: 0,
                    prior: 1. - prior,
                    q: y,
                    count: 9,
                };
                for [p, q] in [[a, b], [b, a]] {
                    for scale in [0., -0.5, 1e-308, 1., 1e300] {
                        track_improved_wide(&mut work, &[p, q], &[], 0., 0., scale, 1, &mut out);
                        assert_eq!(out, [(track_pair(p, q, scale), 1)]);
                    }
                }
            }
        }
    }
}

#[test]
fn scaling_large_equal_values_preserves_priors_and_tracks_the_same_target() {
    for value in [1e302, -1e302] {
        let mut policy = Vec::new();
        improved_policy(&[0.75, 0.25], &[value; 2], 1e8, &mut policy);
        assert_eq!(policy, [0.75, 0.25]);

        let mut out = Vec::new();
        track_improved(
            &mut Waterfill::new(),
            &[Touched {
                edge: 0,
                prior: 0.75,
                q: value,
                count: 3,
            }],
            &[(1, 0.25)],
            0.25,
            value,
            1e8,
            1,
            &mut out,
        );
        assert_eq!(out, [(1, 1)]);
    }
}

#[test]
fn rounded_priors_neither_overflow_nor_starve_untouched_edges() {
    // Priors that round to one on the touched edge leave the caller an untouched mass of zero, and a large scale favors the unvisited value.
    let touched = [Touched {
        edge: 0,
        prior: 1.0,
        q: 0.0,
        count: 1,
    }];
    let untouched = [(1, 1e-9), (2, 1e-9)];
    let mut out = Vec::new();
    track_improved(
        &mut Waterfill::new(),
        &touched,
        &untouched,
        0.0,
        1.0,
        5000.0,
        2,
        &mut out,
    );
    assert_eq!(out, vec![(1, 1), (2, 1)]);
}

#[test]
fn visited_only_tracking_equals_tracking_every_edge() {
    let mut rng = Rng::new(5);
    let mut scratch = Waterfill::new();
    let mut short = Vec::new();
    for case in 0..3000 {
        let b = 1 + (rng.next_u64() % 12) as usize;
        // Priors sorted in decreasing order, with ties and the occasional zero.
        let mut raw: Vec<f64> = (0..b).map(|_| (rng.next_u64() % 5) as f64).collect();
        raw.sort_by(|a, b| b.total_cmp(a));
        let sum: f64 = raw.iter().sum();
        let priors: Vec<f64> = if sum > 0.0 {
            raw.iter().map(|x| x / sum).collect()
        } else {
            vec![1.0 / b as f64; b]
        };
        let q_unvisited = (rng.next_u64() % 5) as f64 / 4.0;
        let scale = (rng.next_u64() % 8) as f64 / 2.0;
        let k = (rng.next_u64() % 30) as u32;
        let mut q = vec![q_unvisited; b];
        let mut counts = vec![0_u32; b];
        let mut touched = Vec::new();
        let mut untouched = Vec::new();
        let mut mass = 0.0;
        for a in 0..b {
            match rng.next_u64() % 3 {
                // Completed visits with a value of their own.
                0 => {
                    q[a] = (rng.next_u64() % 5) as f64 / 4.0;
                    counts[a] = 1 + (rng.next_u64() % 5) as u32;
                    touched.push(Touched {
                        edge: a,
                        prior: priors[a],
                        q: q[a],
                        count: counts[a],
                    });
                }
                // Visits in flight only: the shared value, but a count of their own.
                1 => {
                    counts[a] = 1 + (rng.next_u64() % 3) as u32;
                    touched.push(Touched {
                        edge: a,
                        prior: priors[a],
                        q: q_unvisited,
                        count: counts[a],
                    });
                }
                _ => {
                    untouched.push((a, priors[a]));
                    mass += priors[a];
                }
            }
        }
        let mut pi = Vec::new();
        improved_policy(&priors, &q, scale, &mut pi);
        let mut d = Vec::new();
        deficits(&pi, &counts, k, &mut d);
        let mut full = vec![0_u32; b];
        track(&mut scratch, &d, k, &mut full);
        let expected: Vec<(usize, u32)> = full
            .iter()
            .enumerate()
            .filter(|&(_, &u)| u > 0)
            .map(|(a, &u)| (a, u))
            .collect();
        track_improved(
            &mut scratch,
            &touched,
            &untouched,
            mass,
            q_unvisited,
            scale,
            k,
            &mut short,
        );
        // The two paths sum the normalizer in different orders, so exact ties may break differently; the chosen marginals must still be the k largest, which their total shows.
        let chosen = |alloc: &[(usize, u32)]| -> f64 {
            alloc
                .iter()
                .map(|&(a, u)| (0..u).map(|t| d[a] - f64::from(t)).sum::<f64>())
                .sum()
        };
        let units = |alloc: &[(usize, u32)]| alloc.iter().map(|&(_, u)| u).sum::<u32>();
        assert_eq!(units(&short), units(&expected), "case {case}");
        assert!(
            (chosen(&short) - chosen(&expected)).abs() < 1e-9,
            "case {case}: {short:?} vs {expected:?}"
        );
    }
}

#[test]
fn mixed_value_falls_back_to_the_evaluation() {
    assert!((mixed_value(0.3, [(0.5, 0, 1.0), (0.5, 0, -1.0)]) - 0.3).abs() < 1e-12);
    assert!((mixed_value(0.3, [(0.0, 4, 1.0)]) - 0.3).abs() < 1e-12);
}

#[test]
fn mixed_value_weights_by_prior_among_visited_edges() {
    // Visited priors 0.6 and 0.2 with values 1 and 0, three visits in all: (0.0 + 3 * 0.75) / 4.
    let v = mixed_value(0.0, [(0.6, 2, 1.0), (0.2, 1, 0.0), (0.2, 0, -1.0)]);
    assert!((v - 0.5625).abs() < 1e-12);
}

#[test]
fn mixed_value_keeps_later_priors_after_their_sum_overflows() {
    let m = f64::MAX;
    for (a, b) in [(0., 10.), (10., 0.)] {
        assert_eq!(mixed_value(0., [(m, 1, a), (m, 1, b)]), 10. / 3.);
    }
    let mut edges = [
        (m, 2, 0.),
        (m, 1, 10.),
        (m / 2., 3, -5.),
        (m / 4., 4, 3.),
        (0., 2, f64::NAN),
        (m, 0, f64::NAN),
    ];
    // Mean 3 over supported edges, twelve completed visits and one evaluation.
    for _ in 0..edges.len() {
        assert!((mixed_value(2., edges) - 38. / 13.).abs() < 4e-15);
        edges.rotate_left(1);
    }
    let rare = [(m, 1, 0.), (m, 1, 0.), (1., 1, m)];
    assert!((mixed_value(0., rare) - 3. / 8.).abs() < 1e-15);
    let stream = (0..257).map(|i| (m, 1, f64::from(i)));
    assert!((mixed_value(128., stream) - 128.).abs() < 1e-12);
}

#[test]
fn mixed_value_preserves_unchecked_nonfinite_inputs() {
    let inf = f64::INFINITY;
    assert_eq!(mixed_value(0., [(1., 1, 1.), (inf, 1, 3.)]), 2.);
    assert!(mixed_value(0., [(inf, 1, 1.), (inf, 1, 3.)]).is_nan());
    assert!(mixed_value(inf, [(1., 1, inf)]).is_nan());
    let m = f64::MAX;
    assert!(mixed_value(0., [(m, 1, 1.), (m, 1, 3.), (m, 1, f64::NAN)]).is_nan());
    assert!(mixed_value(0., [(m, 1, 1.), (m, 1, 3.), (inf, 1, 2.)]).is_nan());
    assert_eq!(mixed_value(0., [(f64::NAN, 2, 3.), (1., 1, 4.)]), 3.);
}

#[test]
fn mixing_matching_predictions_preserves_their_value() {
    let value = 1e12 + 0.99;
    assert_eq!(mixed_value(value, [(0.75, 2, value)]), value);
}

#[test]
fn a_small_prior_can_still_contribute_to_the_mixed_value() {
    let rare = (1e-20, 1, 1e20);
    let common = (1., 1, 0.);
    for edges in [[rare, common], [common, rare]] {
        assert!((mixed_value(0., edges) - 2. / 3.).abs() < 1e-15);
    }
}

#[test]
fn rescale_handles_opposite_finite_extremes() {
    let mut values = [-f64::MAX, 0., f64::MAX];
    rescale(&mut values);
    assert_eq!(values, [0., 0.5, 1.]);
}

#[test]
fn rescale_maps_to_the_unit_interval_and_equal_values_to_zero() {
    let mut v = vec![-1.0, 0.0, 1.0];
    rescale(&mut v);
    assert_eq!(v, vec![0.0, 0.5, 1.0]);
    let mut flat = vec![0.25, 0.25];
    rescale(&mut flat);
    assert_eq!(flat, vec![0.0, 0.0]);
}

#[test]
fn improved_policy_equals_softmax_of_logits_plus_sigma() {
    let priors = [0.5, 0.3, 0.2, 0.0];
    let q = [0.0, 1.0, 0.5, 1.0];
    let scale = 2.0;
    let mut out = Vec::new();
    improved_policy(&priors, &q, scale, &mut out);
    let logits: Vec<f64> = priors[..3].iter().map(|p: &f64| p.ln()).collect();
    let e: Vec<f64> = logits
        .iter()
        .zip(&q)
        .map(|(l, v)| (l + scale * v).exp())
        .collect();
    let z: f64 = e.iter().sum();
    for (got, want) in out.iter().zip(e.iter().map(|x| x / z)) {
        assert!((got - want).abs() < 1e-12);
    }
    assert_eq!(out[3], 0.0);
}
