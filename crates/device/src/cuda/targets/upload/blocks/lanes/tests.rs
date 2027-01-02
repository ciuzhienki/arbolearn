//! Check the packed value path against the public row rule.

use super::*;
use std::cell::Cell;

#[test]
fn wide_columns_keep_action_identity_first_failure_and_one_read_per_cell() -> Result<(), Error> {
    let pool = RootStaging::new(0, 1024 * 1024);
    for actions in [8, 16, 24, 32, 64, 96, 128, 255, 256, 288, 512, 4096] {
        let n = 7 * actions;
        let mut scores = (0..n)
            .map(|i| (i % 57) as f64 * 0.125 - 4.)
            .collect::<Vec<_>>();
        let critic = (0..n)
            .map(|i| (i % 71) as f64 * 0.25 - 9.)
            .collect::<Vec<_>>();
        let mut counts = (0..n).map(|i| (i % 11) as u32).collect::<Vec<_>>();
        let mask = (0..n)
            .map(|i| if i % 13 == 0 { 0 } else { 255 })
            .collect::<Vec<u8>>();
        for i in (0..n).step_by(13) {
            scores[i] = f64::NAN;
        }
        counts[3] = u32::MAX;
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::EpsilonGreedy(1.),
            Rule::EpsilonGreedy(0.25),
        ] {
            for y in [None, Some(critic.as_slice())] {
                let input = RootSlices {
                    actions,
                    scores: &scores,
                    critic: y,
                    visits: Some(&counts),
                    mask: Some(&mask),
                };
                let [read_q, read_n, read_m] = [const { Cell::new(0) }; 3];
                let out = input
                    .submit(
                        &pool,
                        3,
                        rule,
                        |&v| {
                            read_q.set(read_q.get() + 1);
                            v
                        },
                        |&c| {
                            read_n.set(read_n.get() + 1);
                            c
                        },
                        |&m| {
                            read_m.set(read_m.get() + 1);
                            m
                        },
                    )?
                    .read()?;
                assert_eq!(read_q.get(), n * (1 + usize::from(y.is_some())));
                assert_eq!((read_n.get(), read_m.get()), (n, n));
                for (r, &value) in out.as_slice().iter().enumerate() {
                    let slots = r * actions..(r + 1) * actions;
                    let live = mask[slots.clone()]
                        .iter()
                        .map(|&x| x != 0)
                        .collect::<Vec<_>>();
                    let want = rule
                        .expected_masked(
                            &scores[slots.clone()],
                            y.map(|q| &q[slots.clone()]),
                            Some(&counts[slots]),
                            Some(&live),
                        )
                        .unwrap();
                    assert!(
                        (value - want).abs() < 1e-12,
                        "{actions} {rule:?} row {r} {value} vs {want}"
                    );
                }
            }
        }
        counts[actions * 4..actions * 5].fill(0);
        let first = (actions * 4..n).find(|&i| mask[i] != 0).unwrap();
        let later = (actions * 5..n).find(|&i| mask[i] != 0).unwrap();
        scores[later] = f64::INFINITY;
        let read = |q: &[f64]| {
            let input = RootSlices {
                actions,
                scores: q,
                critic: Some(&critic),
                visits: Some(&counts),
                mask: Some(&mask),
            };
            input
                .submit(&pool, 3, Rule::Visits, |&x| x, |&n| n, |&m| m)?
                .read()
                .map(HostColumn::into_vec)
        };
        assert_eq!(read(&scores), Err(Error::Root { row: 4 }));
        scores[first] = f64::NAN;
        assert_eq!(read(&scores), Err(Error::Numerical { row: 4 }));
    }
    Ok(())
}

#[test]
fn wide_exceptional_rows_keep_extremes_and_zero_mass_padding() -> Result<(), Error> {
    let pool = RootStaging::new(0, 2048);
    let mut q = [f64::NAN; 512];
    let mut flags = [0; 512];
    let mut visits = [u32::MAX; 512];
    flags[0] = 1;
    flags[511] = 1;
    visits[0] = 1;
    visits[511] = 3;
    for (a, b) in [
        (f64::MAX, -f64::MAX),
        (f64::from_bits(1), f64::from_bits(3)),
        (f64::MAX, f64::MAX),
        (-3., 1.),
    ] {
        q[0] = a;
        q[511] = b;
        let raw = RootSlices {
            actions: q.len(),
            scores: &q,
            critic: None,
            visits: Some(&visits),
            mask: Some(&flags),
        };
        for rule in [
            Rule::Visits,
            Rule::EpsilonGreedy(1.),
            Rule::EpsilonGreedy(0.5),
        ] {
            let out = raw.submit(&pool, 1, rule, |&x| x, |&n| n, |&m| m)?.read()?;
            let want = rule
                .expected_masked(&[a, b], None, Some(&[1, 3]), None)
                .unwrap();
            assert_eq!(out.as_slice(), [want]);
        }
    }
    Ok(())
}

#[test]
fn opposite_visit_weighted_payoffs_cancel_even_in_the_same_lane() -> Result<(), Error> {
    let pool = RootStaging::new(0, 2048);
    if !available(512) {
        return Ok(());
    }
    for paid in [1, 32, 64, 511] {
        let mut values = [0_f64; 512];
        let mut visits = [0; 512];
        visits[0] = u32::MAX;
        visits[paid] = u32::MAX;
        for a in [-1.234567890123e204, 3.125e-48, 0.1, -0.] {
            values[0] = a;
            values[paid] = -a;
            for critic in [None, Some(values.as_slice())] {
                let raw = RootSlices::<_, _, u8> {
                    actions: 512,
                    scores: &values,
                    critic,
                    visits: Some(&visits),
                    mask: None,
                };
                let out = raw
                    .submit(
                        &pool,
                        1,
                        Rule::Visits,
                        |&x| x,
                        |&n| n,
                        |_| panic!("no mask"),
                    )?
                    .read()?;
                let expected = if a == 0. { a } else { 0. };
                assert_eq!(
                    out.as_slice()[0].to_bits(),
                    expected.to_bits(),
                    "{a} slot {paid}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn unmasked_rows_use_all_actions_and_reject_nonfinite_zero_count_scores() -> Result<(), Error> {
    let pool = RootStaging::new(0, 2048);
    for width in [256, 512, 513] {
        let mut q = (0..width * 7)
            .map(|slot| f64::from((slot % 29) as u32) - 7.)
            .collect::<Vec<_>>();
        let mut counts = vec![3; q.len()];
        counts[2 * width - 1] = 0;
        let read = |scores: &[f64], rule| {
            RootSlices::<_, _, u8> {
                actions: width,
                scores,
                critic: None,
                visits: Some(&counts),
                mask: None,
            }
            .submit(&pool, 3, rule, |&x| x, |&n| n, |_| panic!("no mask"))?
            .read()
        };
        for rule in [
            Rule::Visits,
            Rule::EpsilonGreedy(1.),
            Rule::EpsilonGreedy(0.1),
        ] {
            let out = read(&q, rule)?;
            assert_eq!(out.as_slice().len(), 7);
            for (i, (&y, row)) in out.as_slice().iter().zip(q.chunks_exact(width)).enumerate() {
                let target = rule
                    .expected_masked(row, None, Some(&counts[i * width..(i + 1) * width]), None)
                    .unwrap();
                assert!((y - target).abs() < 2e-12);
            }
        }
        q[2 * width - 1] = f64::INFINITY;
        assert_eq!(
            read(&q, Rule::Visits).err(),
            Some(Error::Numerical { row: 1 })
        );
    }
    Ok(())
}

#[test]
fn paired_value_rows_preserve_masked_ties_and_first_failure() -> Result<(), Error> {
    const WIDTH: usize = 96;
    let staging = RootStaging::new(0, 4096);
    let read = |scores: &[f64], critic: &[f64], mask: Option<&[u8]>, rule| {
        RootSlices::<_, u32, _> {
            actions: WIDTH,
            scores,
            critic: Some(critic),
            visits: None,
            mask,
        }
        .submit(&staging, 2, rule, |&x| x, |_| panic!("no counts"), |&m| m)?
        .read()
        .map(HostColumn::into_vec)
    };
    let mut scores = [f64::NAN; WIDTH];
    let mut flags = [0; WIDTH];
    let mut critic = [f64::INFINITY; WIDTH];
    for (k, x) in [(2, 0.), (34, -0.), (95, -1.)] {
        scores[k] = x;
        flags[k] = 1;
    }
    for (x, y, z) in [
        (2., 6., -8.),
        (1e299, -1e299, 1.),
        (f64::MAX, f64::MAX, -f64::MAX),
        (f64::from_bits(1), f64::from_bits(3), 0.),
        (-0., 0., -0.),
    ] {
        critic[2] = x;
        critic[34] = y;
        critic[95] = z;
        for rule in [Rule::GREEDY, Rule::EpsilonGreedy(0.25)] {
            let got = read(&scores, &critic, Some(&flags), rule)?;
            let expected = rule
                .expected_masked(&[0., -0., -1.], Some(&[x, y, z]), None, None)
                .unwrap();
            assert_eq!(got, [expected], "{rule:?}, {x}, {y}, {z}");
        }
    }
    scores[34] = f64::from_bits(1);
    for v in [-0., f64::from_bits(1), -f64::MAX] {
        critic[34] = v;
        let values = read(&scores, &critic, Some(&flags), Rule::GREEDY)?;
        assert_eq!(values[0].to_bits(), v.to_bits());
    }
    for bad in [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0x7ff0_0000_0000_0001),
    ] {
        critic[95] = bad;
        assert_eq!(
            read(&scores, &critic, Some(&flags), Rule::GREEDY),
            Err(Error::Numerical { row: 0 })
        );
    }
    let scores = [3.; WIDTH * 6];
    let mut payoffs = [1.; WIDTH * 6];
    payoffs[WIDTH * 4 + 7] = f64::NAN;
    let mut mask = [1; WIDTH * 6];
    mask[WIDTH * 3..WIDTH * 4].fill(0);
    for rule in [Rule::GREEDY, Rule::EpsilonGreedy(0.1)] {
        assert_eq!(
            read(&scores, &payoffs, Some(&mask), rule),
            Err(Error::Root { row: 3 })
        );
        assert_eq!(
            read(&scores, &payoffs, None, rule),
            Err(Error::Numerical { row: 4 })
        );
    }
    Ok(())
}

#[test]
fn uncounted_rows_reconstruct_support_for_rare_fallbacks() -> Result<(), Error> {
    let pool = RootStaging::new(0, 16 * 1024);
    // Disabled slots include finite and nonfinite values. The first
    // enabled slot changes in every row that reuses the scratch space.
    let mut scores = [f64::MAX; 4 * 96];
    let mut flags = [0; 4 * 96];
    let rows = [
        (86, -0., 95, 0.),
        (23, f64::MAX, 61, -f64::MAX),
        (57, 0., 88, -0.),
        (15, -3., 90, 1.),
    ];
    for (row, (a, q, b, y)) in rows.into_iter().enumerate() {
        scores[row * 96] = f64::NAN;
        for (i, value) in [(a, q), (b, y)] {
            scores[row * 96 + i] = value;
            flags[row * 96 + i] = 2u8;
        }
    }
    let input = RootSlices::<f64, u32, u8> {
        actions: 96,
        scores: &scores,
        critic: None,
        visits: None,
        mask: Some(&flags),
    };
    for rule in [Rule::EpsilonGreedy(1.), Rule::EpsilonGreedy(0.5)] {
        let reads = Cell::new(0);
        let values = input
            .submit(
                &pool,
                3,
                rule,
                |&q| {
                    reads.set(reads.get() + 1);
                    q
                },
                |&n| n,
                |&m| m,
            )?
            .read()?;
        assert_eq!(reads.get(), scores.len());
        for ((_, a, _, b), &actual) in rows.into_iter().zip(values.as_slice()) {
            let expected = rule.expected_masked(&[a, b], None, None, None).unwrap();
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
    Ok(())
}

#[test]
fn ordered_fallback_preserves_small_residuals_for_visits_and_uniform_exploration()
-> Result<(), Error> {
    let pool = RootStaging::new(0, 2048);
    if !available(64) {
        eprintln!("skipping compact lanes without AVX-512");
        return Ok(());
    }
    let mut q = [0.; 64];
    q[..3].copy_from_slice(&[1e16, 1., -1e16]);
    let counts = [1; 64];
    let input = RootSlices::<_, _, u8> {
        actions: 64,
        scores: &q,
        critic: None,
        visits: Some(&counts),
        mask: None,
    };
    for rule in [Rule::Visits, Rule::EpsilonGreedy(1.)] {
        let values = input
            .submit(&pool, 1, rule, |&v| v, |&n| n, |&m| m)?
            .read()?;
        let expected = rule.expected_masked(&q, None, Some(&counts), None).unwrap();
        assert_eq!(values.as_slice(), &[expected]);
    }
    Ok(())
}

#[test]
fn paired_rows_keep_the_first_supported_zero_and_check_clipped_logits() -> Result<(), Error> {
    if !available(64) {
        eprintln!("skipping compact lanes without AVX-512");
        return Ok(());
    }
    let pool = RootStaging::new(0, 8192);
    let mut q = [f64::NEG_INFINITY; 6 * 64];
    let mut y = [f64::NAN; 6 * 64];
    let mut mask = [0u8; 6 * 64];
    for (i, ((a, b), (x, z))) in [
        ((-9., 0.), (-0., 0.)),
        ((-1., 0.), (-0., 0.)),
        ((0., 0.), (0., -0.)),
        ((-f64::MAX, f64::MAX), (5., 1.)),
        ((-7.05, 0.), (1e288, 0.)),
        ((-7.05, 0.), (42., 1.)),
    ]
    .into_iter()
    .enumerate()
    {
        for (j, v, w) in [(7, a, x), (48, b, z)] {
            q[i * 64 + j] = v;
            y[i * 64 + j] = w;
            mask[i * 64 + j] = 1;
        }
    }
    let input = RootSlices::<_, u32, _> {
        actions: 64,
        scores: &q,
        critic: Some(&y),
        mask: Some(&mask),
        visits: None,
    };
    for rule in [
        Rule::GREEDY,
        Rule::EpsilonGreedy(0.2),
        Rule::Boltzmann(0.01),
        Rule::Boltzmann(f64::MIN_POSITIVE.recip()),
        Rule::Boltzmann(f64::MAX),
    ] {
        let stream = Stream::supported(&input, rule, 2).unwrap();
        let client = cubecl::Device::Cuda(CudaDevice { index: 0 }).client();
        let buf = Buffer::allocate::<f64>(&client, 6);
        let result = stream
            .submit(&pool, client, buf, |&v| v, |&n| n, |&m| m)?
            .read()?;
        assert_eq!(result.as_slice().len(), 6);
        for (i, &got) in result.as_slice().iter().enumerate() {
            let r = i * 64..i * 64 + 64;
            let live = mask[r.clone()].iter().map(|&x| x != 0).collect::<Vec<_>>();
            let expected = rule
                .expected_masked(&q[r.clone()], Some(&y[r]), None, Some(&live))
                .unwrap();
            if expected == 0. || expected.is_subnormal() {
                assert_eq!(got.to_bits(), expected.to_bits(), "{rule:?} {i}");
            } else {
                assert!(
                    (got - expected).abs() <= expected.abs() * 3e-13,
                    "{rule:?} {i} {got} {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_winners_in_different_vectors_keep_the_first_zero_sign() -> Result<(), Error> {
    for actions in [64, 96, 512, 4096] {
        if !available(actions) {
            continue;
        }
        let pool = RootStaging::new(0, 8192);
        let mut x = vec![-3.; actions * 32];
        let mut y = vec![99.; actions * 32];
        let mut flags = vec![1; actions * 32];
        for (i, base) in (0..32).map(|i| (i, i * actions)) {
            flags[base] = 0;
            x[base] = f64::MAX;
            y[base] = f64::NAN;
            let winner = base + actions - 64 + i;
            let other = base + actions - 1;
            if winner == base {
                flags[base] = 1;
            }
            x[winner] = 2.;
            x[other] = 2.;
            y[winner] = if i % 2 == 0 { -0. } else { 0. };
            y[other] = -y[winner];
        }
        let input = RootSlices {
            actions,
            scores: &x,
            critic: Some(&y),
            visits: None::<&[u32]>,
            mask: Some(&flags),
        };
        let out = input
            .submit(&pool, 3, Rule::GREEDY, |&v| v, |&n| n, |&m| m)?
            .read()?;
        for (i, &v) in out.as_slice().iter().enumerate() {
            assert_eq!(v.to_bits(), if i % 2 == 0 { (-0_f64).to_bits() } else { 0 });
        }
    }
    Ok(())
}
