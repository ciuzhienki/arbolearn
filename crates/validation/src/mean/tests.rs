use super::*;

#[test]
fn invalid_observations_leave_the_mean_unchanged() {
    for bad in [0. ..=0., f64::NAN..=1., -f64::MAX..=f64::MAX] {
        assert_eq!(BoundedMean::new(bad, 0.1), Err(ConfigError::Bounds));
    }
    for risk in [0., 1., f64::NAN] {
        assert_eq!(BoundedMean::new(0. ..=1., risk), Err(ConfigError::Risk));
    }
    let mut b = BoundedMean::new(-4. ..=2., 0.05).unwrap();
    assert_eq!(b.fixed(), (-4., 2.));
    assert_eq!(b.anytime(), (-4., 2.));
    b.observe(0.).unwrap();
    b.observe_n(1., (1_u64 << 53) - 1).unwrap();
    let kept = b;
    assert_eq!(b.observe(-5.), Err(SampleError::OutOfRange));
    assert_eq!(b.observe_n(f64::NAN, 0), Err(SampleError::OutOfRange));
    assert_eq!(b.observe_n(2., u64::MAX), Err(SampleError::TooMany));
    assert_eq!(b.observe(1.), Err(SampleError::TooMany));
    assert_eq!(b, kept);
    for (l, h) in [b.fixed(), b.anytime()] {
        assert!((0.99999..1.0).contains(&l));
        assert!((1.0..1.00001).contains(&h));
    }
}

fn observed(n: u64, k: u64, risk: f64) -> BoundedMean {
    let mut b = BoundedMean::new(0. ..=1., risk).unwrap();
    b.observe_n(1., k).unwrap();
    b.observe_n(0., n - k).unwrap();
    b
}

#[test]
fn invert_known_chernoff_limits_and_handle_tiny_risk() {
    let b = observed(25, 25, 0.05);
    assert_eq!(b.count(), 25);
    let (l, h) = b.fixed();
    assert_eq!(h, 1.);
    assert!((l - 0.025_f64.powf(1. / 25.)).abs() < 1e-13);
    let (l, h) = observed(100, 50, 0.05).fixed();
    let expected = (1. - 0.025_f64.powf(1. / 50.)).sqrt();
    assert!((h - l - expected).abs() < 1e-13);
    let tiny = observed(2, 1, f64::from_bits(1));
    assert_eq!(tiny.fixed(), (0., 1.));
    assert_eq!(tiny.anytime(), (0., 1.));
}

#[test]
fn non_binary_observations_and_affine_reward_scales() {
    let mut b = BoundedMean::new(-10. ..=90., 0.01).unwrap();
    for _ in 0..100 {
        b.observe(0.).unwrap();
        b.observe(40.).unwrap();
    }
    let unit = observed(200, 60, 0.01);
    for method in [BoundedMean::fixed, BoundedMean::anytime] {
        let (l, h) = method(&b);
        let (x, y) = method(&unit);
        assert!((l - (100. * x - 10.)).abs() < 1e-12);
        assert!((h - (100. * y - 10.)).abs() < 1e-12);
        assert!(l < 20. && h > 20.);
    }
    let mut near = BoundedMean::new(f64::MAX.next_down()..=f64::MAX, 0.01).unwrap();
    near.observe_n(f64::MAX, 10_000).unwrap();
    assert_eq!(near.fixed(), (f64::MAX.next_down(), f64::MAX));
}

#[test]
fn count_paths_that_ever_cross_or_miss_at_one_fixed_count() {
    // Exact Bernoulli path weights on the count lattice. Remove a path
    // after its first anytime miss. Keep every path for the fixed bounds.
    let risk = 0.05;
    let table: Vec<Vec<_>> = (1..=96)
        .map(|n| {
            (0..=n)
                .map(|k| {
                    let b = observed(n, k, risk);
                    (b.fixed(), b.anytime())
                })
                .collect()
        })
        .collect();
    let mut some_miss = false;
    for i in 0..=100 {
        let p = f64::from(i) * 0.01;
        let mut mass = vec![(1., 1.)];
        let mut ever = 0.;
        for row in &table {
            let mut next = vec![(0., 0.); row.len()];
            for (k, (x, y)) in mass.into_iter().enumerate() {
                next[k].0 += x * (1. - p);
                next[k].1 += y * (1. - p);
                next[k + 1].0 += x * p;
                next[k + 1].1 += y * p;
            }
            let mut missed = 0.;
            for (&((l, h), (a, b)), (x, y)) in row.iter().zip(&mut next) {
                if !(l..=h).contains(&p) {
                    missed += *x;
                }
                if !(a..=b).contains(&p) {
                    ever += *y;
                    *y = 0.;
                }
            }
            assert!(missed <= risk);
            mass = next;
        }
        assert!(ever <= risk);
        some_miss |= ever > 0.;
    }
    assert!(some_miss);
}
