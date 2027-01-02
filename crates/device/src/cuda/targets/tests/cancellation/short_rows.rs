//! Compare compact row reductions and verify repair after cancellation.
use super::*;

// Compare the one-slot-per-lane reduction with a single small batch
// using the general path, including the repaired rows between successes.
#[test]
fn short_rows_match_full_reduction_across_warps_and_partial_blocks() {
    let pool = RootStaging::new(0, 1 << 20);
    for width in [1, 7, 8, 9, 15, 16, 17, 24, 31, 32] {
        let mut q = Vec::new();
        let mut y = Vec::new();
        let mut counts = Vec::new();
        let mut mask = Vec::new();
        for r in 0..9 {
            for i in 0..width {
                let legal = i < 3 || (i + 3 * r) % 5 != 1;
                let logit = match (r, i) {
                    (0, _) | (1, _) | (5, _) => 0.,
                    (2, 0) => -740.,
                    (3, 0) => f64::MAX,
                    (3, _) => -f64::MAX,
                    _ => (i as f64 - 4.) * 0.13,
                };
                let pay = match (r, i) {
                    (0, 0) => -0.,
                    (0, _) => 0.,
                    (1, 0) | (5, 0) => f64::MAX,
                    (1, 1) => 1.,
                    (1, 2) => -f64::MAX,
                    (4, _) => f64::from_bits(3),
                    (5, _) => f64::MAX,
                    _ => 0.2 - i as f64 * 0.08,
                };
                mask.push(legal);
                q.push(if legal { logit } else { f64::NAN });
                y.push(if legal { pay } else { f64::INFINITY });
                counts.push(if r == 7 && i > 0 {
                    0
                } else if r < 6 {
                    u32::MAX
                } else {
                    1 + i as u32
                });
            }
        }
        let roots = |n| {
            CudaRootBatch::from_owned_pair(
                width,
                q.repeat(n),
                y.repeat(n),
                Some(counts.repeat(n)),
                Some(&mask.repeat(n)),
                0,
            )
            .unwrap()
        };
        let mut small = roots(1);
        let mut large = roots(235);
        for rule in [
            Rule::Visits,
            Rule::Boltzmann(1.),
            Rule::Boltzmann(0.13),
            Rule::GREEDY,
            Rule::EpsilonGreedy(0.125),
            Rule::EpsilonGreedy(0.37),
            Rule::EpsilonGreedy(1.),
        ] {
            let reference = small.run(rule).unwrap();
            let actual = large.run(rule).unwrap();
            assert_eq!(actual.policy, reference.policy.repeat(235));
            let check = |path: &str, values: &[f64]| {
                assert_eq!(values.len(), reference.value.len() * 235);
                for (i, (&x, &y)) in values
                    .iter()
                    .zip(reference.value.iter().cycle())
                    .enumerate()
                {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{path} {rule:?} width={width} row={i} actual={x:?} expected={y:?}"
                    );
                }
            };
            check("policy", &actual.value);
            check("values", &large.values(rule).unwrap());
            let x = q.repeat(235);
            let payoffs = y.repeat(235);
            let ns = counts.repeat(235);
            let m = mask.repeat(235);
            let input = RootSlices {
                actions: width,
                scores: &x,
                critic: Some(&payoffs),
                visits: Some(&ns),
                mask: Some(&m),
            };
            let pending = input
                .submit(&pool, 2100, rule, |x| *x, |n| *n, |b| u8::from(*b))
                .unwrap();
            check("stream", pending.read().unwrap().as_ref());
        }
    }
}

#[test]
fn short_row_repair_checks_invalid_unvisited_scores_in_row_order() {
    // Exercise the raw CUDA path even on hosts with SIMD packing.
    let width = 15;
    let rows = 2051;
    let mut scores = vec![1.; width * rows];
    let mut counts = vec![2; width * rows];
    counts[width * 31..width * 32].fill(0);
    let mask = vec![1u8; width * rows];
    let pool = RootStaging::new(0, 1 << 20);
    let read = |q: &[f64]| {
        RootSlices {
            actions: width,
            scores: q,
            critic: None,
            visits: Some(&counts),
            mask: Some(&mask),
        }
        .submit(&pool, rows, Rule::Visits, |x| *x, |n| *n, |m| *m)
        .unwrap()
        .read()
        .err()
    };
    scores[width * 32] = f64::NAN;
    assert_eq!(read(&scores), Some(Error::Root { row: 31 }));
    scores[width * 31] = f64::INFINITY;
    assert_eq!(read(&scores), Some(Error::Numerical { row: 31 }));
}

#[test]
fn compact_fixed_critic_preserves_repairs_coverage_and_signed_zero() -> Result<(), Error> {
    for width in [3, 8, 9, 16] {
        let rows = 4103;
        let mut q = vec![0.; width * rows];
        let mut y = vec![0.; width * rows];
        let tiny = f64::from_bits(1);
        for (r, (a, b)) in q
            .chunks_exact_mut(width)
            .zip(y.chunks_exact_mut(width))
            .enumerate()
        {
            a[..3].fill(1.);
            let triple = match r % 7 {
                0 => [1., 2., 3.],
                1 => [-0., 0., 0.],
                2 => [f64::MAX, 1., -f64::MAX],
                3 => [f64::MAX; 3],
                4 => [tiny, 2. * tiny, 3. * tiny],
                5 => [-1., 1., -f64::EPSILON],
                _ => [5., -18., 4.],
            };
            b[..3].copy_from_slice(&triple);
        }
        let mut mask: Vec<_> = (0..q.len()).map(|i| i % width < 3).collect();
        let evaluate = |q: &[f64], y: &[f64], m: &[bool]| -> Result<_, Error> {
            let fixed =
                CudaRootBatch::from_scores(width, q, None, None, 0)?.prepare(Rule::GREEDY)?;
            let critic = CudaRootBatch::from_scores(width, y, None, Some(m), 0)?;
            let values = fixed.critic_values(&critic)?.read()?;
            let resident = fixed.with_critic(&critic)?.read()?;
            assert_eq!(resident.value.as_slice(), values.as_slice());
            Ok(values.into_vec())
        };
        let slots = 7 * width;
        let control = evaluate(&q[..slots], &y[..slots], &mask[..slots])?;
        let got = evaluate(&q, &y, &mask)?;
        assert_eq!(got.len(), rows);
        for (r, value) in got.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                control[r % 7].to_bits(),
                "width={width} row={r}"
            );
        }
        mask[(rows - 1) * width + 1] = false;
        assert_eq!(evaluate(&q, &y, &mask), Err(Error::Root { row: rows - 1 }));
    }
    Ok(())
}

// Inspect all statuses directly. The public streaming API returns the
// first error, which would mask a skipped row after an early exit.
#[test]
fn contiguous_repairs_keep_going_after_errors_and_single_winners() -> Result<(), Error> {
    let width = 8;
    let rows = 2055;
    let mut scores = vec![1.; width * rows];
    let mut mask = vec![1u8; scores.len()];
    let mut counts = vec![1u32; scores.len()];
    let mut batch = CudaRootBatch::from_scores(width, &scores, None, None, 0)?;
    for (row, values) in scores.chunks_exact_mut(width).enumerate() {
        let start = row * width;
        match row % 8 {
            0 => values[1] = f64::NAN,
            1 => values.fill(-0.),
            2 => mask[start..start + width].fill(0),
            3 => values.fill(f64::MAX),
            4 => counts[start..start + width].fill(0),
            5 => values[0] = f64::NEG_INFINITY,
            6 => {
                values.fill(-1000.);
                values[2] = 0.;
            }
            _ => values[..3].copy_from_slice(&[f64::MAX, 1., -f64::MAX]),
        }
    }
    let c = &batch.client;
    batch.scores = Buffer::owned(c, scores);
    batch.counts = Buffer::owned(c, counts);
    batch.policy = Buffer::allocate::<f64>(c, width * rows);
    let flags = Buffer::owned(c, mask);
    for mean in [
        Mean::Peak(0.),
        Mean::Peak(1.),
        Mean::Visits,
        Mean::Explore(0.25),
    ] {
        let status = Buffer::owned(c, vec![u32::MAX; rows]);
        batch.average(mean, true, Some(&flags), Some(&status));
        let raw = fence::read(c, vec![status.handle])?;
        let codes = bytemuck::try_cast_slice::<_, u32>(&raw[0]).unwrap();
        let (policy, values) = batch.download(true)?;
        let policy = policy.unwrap();
        let policy = policy.as_slice();
        let values = values.as_slice();
        assert_eq!(codes.len(), rows);
        for (r, &code) in codes.iter().enumerate() {
            let expected = match r % 8 {
                0 | 5 => 1,
                2 => 2,
                4 if matches!(mean, Mean::Visits) => 2,
                _ => 0,
            };
            assert_eq!(code, expected, "row {r}");
            let p = &policy[r * width..(r + 1) * width];
            if code != 0 {
                assert_eq!(values[r], 0.);
                assert_eq!(p, [0.; 8]);
            } else {
                assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-14, "row {r}");
                match r % 8 {
                    1 => assert_eq!(values[r].to_bits(), (-0.0_f64).to_bits()),
                    3 => assert_eq!(values[r], f64::MAX),
                    6 if matches!(mean, Mean::Peak(_)) => assert_eq!(p[2], 1.),
                    7 if matches!(mean, Mean::Visits) => assert_eq!(values[r], 0.75),
                    _ => {}
                }
            }
        }
    }
    Ok(())
}
