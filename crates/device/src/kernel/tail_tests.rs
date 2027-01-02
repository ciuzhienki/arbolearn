//! A small unnormalized weight can still affect a tracking decision.

use super::*;

// A visited interior node with two supported children. The standardized scale is one. Additional slots alternate between excluded actions and legal actions with zero prior.
fn read(width: usize, prior: [f32; 2], q: [f32; 2], counts: [u32; 2]) -> ([f32; 2], usize, usize) {
    let node = 1;
    let d = dims(&[1, width as u32, 1, 4, 3, 0, 1, u32::MAX, 0, 4, 4, 0, 4]);
    let mut tree = vec![0; (6 + width) * d.n];
    let mut data = vec![0.; (4 + width) * d.n];
    let mut out = vec![0; 3 + 2 * width];
    let mut scores = vec![0.; out.len() + 1];
    scores[0] = 1.;
    scores[out.len()] = (counts[0].max(counts[1]) as f32).sqrt();
    let parent = 1 + counts[0] + counts[1];
    tree[node + 4 * d.n] = parent;
    for a in 0..2 {
        let child = 2 + a;
        tree[node + (6 + a) * d.n] = child as u32;
        tree[child + 4 * d.n] = counts[a];
        data[node + (4 + a) * d.n] = prior[a];
        data[child + 3 * d.n] = q[a];
    }
    for a in 2..width {
        data[node + (4 + a) * d.n] = if a % 2 == 0 { -1. } else { 0. };
    }
    let general = policy::choose(
        d,
        0,
        node,
        &tree,
        &data,
        &mut out,
        &mut scores,
        &[],
        &[],
        parent,
        false,
    );
    let fast = policy::allocate(d, 0, node, &tree, &data, &mut out, &mut scores, &[], parent);
    for width in [0, 2] {
        out[3 + d.a] = 1;
        out[4 + d.a] = 2;
        policy::improve(
            d,
            0,
            node,
            &tree,
            &data,
            &out,
            &mut scores,
            &[],
            width,
            true,
        );
        assert!(scores[5..3 + d.a].iter().all(|&p| p == 0.));
        assert!(scores[3..5].iter().all(|&p| (0. ..=1.).contains(&p)));
    }
    ([scores[3], scores[4]], general, fast)
}

#[test]
fn normalized_tails_match_the_double_precision_reference() {
    for p in [1e-35, f32::MIN_POSITIVE, f32::from_bits(1)] {
        for gap in [-88., -101., -104., -105., -120., -180., -207., -208., -400.] {
            let (actual, _, _) = read(3, [p, 1.], [0., gap], [3, 1]);
            let mut expected = Vec::new();
            arbolearn::root::improved_policy(
                &[f64::from(p), 1.],
                &[0., f64::from(gap)],
                1.,
                &mut expected,
            );
            for (&got, want) in actual.iter().zip(expected) {
                let want = want as f32;
                assert_eq!(got == 0., want == 0., "{p:e} {gap} {got:e} {want:e}");
                assert!(
                    got.to_bits().abs_diff(want.to_bits()) <= 2,
                    "{p:e} {gap} {got:e} {want:e}"
                );
            }
        }
    }
}

#[test]
fn the_product_can_underflow_even_when_both_factors_are_normal() {
    use super::policy::tilt;
    let priors = [1e-35_f32, 1e-20, 1.];
    let gaps = [0_f32, -60., -300.];
    let exponential = gaps[1].exp();
    assert!(exponential.is_normal() && priors[1].is_normal());
    assert_eq!(priors[1] * exponential, 0.);
    let mut actual: [f32; 3] = std::array::from_fn(|i| tilt::weight(priors[i], gaps[i]));
    tilt::normalize(&mut actual, 0, 1, 3, &priors, 0, 1, false);
    let mut expected = Vec::new();
    arbolearn::root::improved_policy(
        &priors.map(f64::from),
        &gaps.map(f64::from),
        1.,
        &mut expected,
    );
    assert!(actual[1] > 0.);
    assert_eq!(actual[2], 0.);
    for (&got, want) in actual.iter().zip(expected) {
        assert!(got.to_bits().abs_diff((want as f32).to_bits()) <= 2);
    }
}

#[test]
fn tiny_normalizer_changes_binary_short_and_general_tracking() {
    // The second probability is about 0.327. Its deficit exceeds the first after three visits to the higher value and one to the lower.
    let tiny = f32::from_bits(1);
    for width in [2, 3, 8, 9, 32, 33, 128, 129] {
        let (p, general, fast) = read(width, [tiny, 1.], [0., -104.], [3, 1]);
        assert_eq!((general, fast), (1, 1), "{width} {p:?}");
        let (opposite, general, fast) = read(width, [1., tiny], [-104., 0.], [1, 3]);
        assert_eq!((general, fast), (0, 0), "{width} {opposite:?}");
        assert_eq!(opposite, [p[1], p[0]]);
    }
}

#[test]
fn tracking_includes_the_next_visit_before_rounding_the_total() {
    // The two counts sum to 2^24 + 1. Its successor is representable.
    // The exact deficits tie at 0.5, so the larger prior must win.
    for width in [2, 3, 9, 33, 129] {
        for (prior, counts, expected) in [
            ([0.25, 0.75], [4_194_304, 12_582_913], 1),
            ([0.75, 0.25], [12_582_913, 4_194_304], 0),
        ] {
            let (actual, general, fast) = read(width, prior, [0., 0.], counts);
            assert_eq!(actual, prior);
            assert_eq!((general, fast), (expected, expected), "width {width}");
        }
    }
}

#[test]
fn ordinary_weights_keep_the_original_rounding_and_ties() {
    for gap in [0., -1., -4.5, -36., -82.] {
        for prior in [[0.5, 0.5], [0.125, 0.875], [0.7, 0.3]] {
            let (actual, general, fast) = read(2, prior, [0., gap], [1, 1]);
            let a = prior[0];
            let b = prior[1] * gap.exp();
            assert_eq!(actual, [a / (a + b), b / (a + b)]);
            assert_eq!(fast, general);
            if a == b {
                assert_eq!(general, 0);
            }
        }
    }
}

#[test]
fn a_subnormal_peak_keeps_the_same_deficit_as_binary_tracking() {
    for (prior, gap, counts) in [
        (f32::from_bits(1), f32::from_bits(0xc2d0_2c0b), [32, 14]),
        (f32::from_bits(1), -105., [8539, 1527]),
        (f32::from_bits(133), f32::from_bits(0xc2c5_cc7f), [2, 1]),
    ] {
        let a = f64::from(prior);
        let b = f64::from(gap).exp();
        let expected = [(a / (a + b)) as f32, (b / (a + b)) as f32];
        // A second rounding of the product or the sum can change the deficit. A tie goes to the larger prior.
        for width in [2, 3, 8, 9, 32, 33, 128, 129] {
            let (policy, general, fast) = read(width, [prior, 1.], [0., gap], counts);
            assert_eq!(policy, expected, "width {width}, gap {gap}");
            assert_eq!((general, fast), (1, 1));
            let (policy, general, fast) =
                read(width, [1., prior], [gap, 0.], [counts[1], counts[0]]);
            assert_eq!(policy, [expected[1], expected[0]]);
            assert_eq!((general, fast), (0, 0));
        }
    }
}

#[test]
fn mixed_units_stay_in_one_interleaved_row() {
    let d = dims(&[3, 7, 1, 30, 3, 0, 1, u32::MAX, 0, 30, 30, 0, 30]);
    let row = 1;
    let node = row + d.b;
    let mut tree = vec![0; (6 + d.a) * d.n];
    let mut data = vec![0.; (4 + d.a) * d.n];
    let out = vec![1; (3 + 2 * d.a) * d.b];
    let priors = [1e-35_f32, 1e-20, 0.4, -1., 0., 0.6, 1e-30];
    let q = [0_f32, -60., -105., 0., 1e12, -114., -8.];
    let mut expected = [0_f64; 7];
    for a in 0..d.a {
        let child = node + (1 + a) * d.b;
        data[node + (4 + a) * d.n] = priors[a];
        if priors[a] >= 0. {
            tree[node + (6 + a) * d.n] = child as u32;
            tree[child + 4 * d.n] = 1;
            tree[node + 4 * d.n] += 1;
            data[child + 3 * d.n] = q[a];
        }
        if priors[a] > 0. {
            expected[a] = f64::from(priors[a]) * f64::from(q[a]).exp();
        }
    }
    tree[node + 4 * d.n] += 1;
    let mass: f64 = expected.iter().sum();
    for width in [0, d.a] {
        let mut scores = vec![-42.; out.len() + d.b];
        scores[row] = 1.;
        scores[out.len() + row] = 1.;
        policy::improve(
            d,
            row,
            node,
            &tree,
            &data,
            &out,
            &mut scores,
            &[],
            width,
            true,
        );
        for (a, w) in expected.iter().enumerate() {
            let p = scores[row + (3 + a) * d.b];
            let want = (w / mass) as f32;
            assert_eq!(p == 0., want == 0.);
            assert!(
                p.to_bits().abs_diff(want.to_bits()) <= 2,
                "{a} {p:e} {want:e}"
            );
        }
        for (i, &v) in scores.iter().enumerate() {
            if i % d.b != row {
                assert_eq!(v, -42., "slot {i}");
            }
        }
    }
}

#[test]
fn several_tiny_products_preserve_a_three_action_tie() {
    use super::policy::tilt;
    let priors = [f32::from_bits(3), 7. / 32., 25. / 32.];
    let gaps = [0., f32::from_bits(0xc2c9_522c), f32::from_bits(0xc2cb_4aa3)];
    let counts = [1., 1., 2.];
    let mut actual: [f32; 3] = std::array::from_fn(|i| tilt::weight(priors[i], gaps[i]));
    tilt::normalize(&mut actual, 0, 1, 3, &priors, 0, 1, false);
    let reference: [f64; 3] =
        std::array::from_fn(|i| f64::from(priors[i]) * f64::from(gaps[i]).exp());
    let total: f64 = reference.iter().sum();
    assert_eq!(actual, reference.map(|w| (w / total) as f32));
    let scores: [f32; 3] = std::array::from_fn(|i| policy::deficit(actual[i], 5., counts[i]));
    assert_eq!(scores[0], scores[1]);
    assert!(scores[0] > scores[2]);
}

#[test]
fn the_last_positive_probability_survives_a_tiny_normalizer() {
    let p = f32::from_bits(1);
    // The gap at half the smallest positive probability is near −299 × ln(2).
    for (bits, expected) in [(0xc34f_4041, 1), (0xc34f_4042, 0)] {
        let gap = f32::from_bits(bits);
        let (prob, _, _) = read(3, [p, 1.], [0., gap], [1, 1]);
        let w = f64::from(gap).exp();
        assert_eq!(prob[1], (w / (f64::from(p) + w)) as f32);
        assert_eq!(prob[1].to_bits(), expected);
    }
}

#[test]
fn uniform_replay_ignores_the_model_prior_even_when_it_is_zero() {
    use super::policy::tilt;
    let gaps = [0., -88., -99., -103.];
    let mut actual = gaps.map(|gap| tilt::weight(1., gap));
    tilt::normalize(&mut actual, 0, 1, 4, &[0.5, 0., 0.5, 0.], 0, 1, true);
    let reference = gaps.map(|gap| f64::from(gap).exp());
    let total: f64 = reference.iter().sum();
    assert_eq!(actual, reference.map(|w| (w / total) as f32));
}

#[test]
fn a_tail_marker_needs_positive_support_and_a_strictly_lower_score() {
    use super::policy::tilt;
    assert_eq!(tilt::weight(0., -4.), 0.);
    let p = f32::from_bits(1);
    for gap in [-0., 0., f32::EPSILON] {
        assert_eq!(tilt::weight(p, gap), p);
    }
}
