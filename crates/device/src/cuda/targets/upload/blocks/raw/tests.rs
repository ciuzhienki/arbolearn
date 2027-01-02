use super::*;

fn read(input: &RootSlices<'_>, rule: Rule) -> Result<Vec<f64>, Error> {
    input
        .submit(&RootStaging::new(0, 2048), 3, rule, |&x| x, |&n| n, |&m| m)?
        .read()
        .map(HostColumn::into_vec)
}

#[test]
fn invalid_rows_stay_private_and_keep_their_offset_across_blocks() {
    let mut q = [3.; 72];
    let mut y = [1.; 72];
    let mut n = [1; 72];
    let mut mask = [255; 72];
    fn input<'a>(q: &'a [f64], y: &'a [f64], n: &'a [u32], mask: &'a [u8]) -> RootSlices<'a> {
        RootSlices {
            actions: 9,
            scores: q,
            critic: Some(y),
            visits: Some(n),
            mask: Some(mask),
        }
    }
    q[46] = f64::INFINITY;
    y[62] = f64::NAN;
    n[46] = 0;
    for rule in [
        Rule::Argmax,
        Rule::GREEDY,
        Rule::Boltzmann(0.25),
        Rule::Visits,
        Rule::EpsilonGreedy(1.),
        Rule::Elite(8),
    ] {
        assert_eq!(
            read(&input(&q, &y, &n, &mask), rule),
            Err(Error::Numerical { row: 5 })
        );
    }
    mask[46] = 0;
    assert_eq!(
        read(&input(&q, &y, &n, &mask), Rule::Visits),
        Err(Error::Numerical { row: 6 })
    );
    mask[62] = 0;
    assert_eq!(
        read(&input(&q, &y, &n, &mask), Rule::Visits).unwrap(),
        [1.; 8]
    );
    n[36..45].fill(0);
    assert_eq!(
        read(&input(&q, &y, &n, &mask), Rule::Visits),
        Err(Error::Root { row: 4 })
    );
    mask[36..44].fill(0);
    assert_eq!(
        read(&input(&q, &y, &n, &mask), Rule::Elite(8)),
        Err(Error::Config)
    );
    mask[44] = 0;
    assert_eq!(
        read(&input(&q, &y, &n, &mask), Rule::Elite(8)),
        Err(Error::Root { row: 4 })
    );
}

#[test]
fn fused_means_exclude_masked_ties_even_during_recovery() {
    // The eligible extrema require a second pass. A masked score tied
    // with the best eligible action cannot take any exploitation mass.
    let mut q = [f64::NAN; 65];
    q[0] = f64::MAX;
    q[32] = f64::MAX;
    q[64] = -f64::MAX;
    let mut mask = [0; 65];
    mask[0] = 1;
    mask[64] = 128;
    let mut n = [u32::MAX; 65];
    n[0] = 3;
    n[64] = 1;
    let mut input = RootSlices {
        actions: 65,
        scores: &q,
        critic: None,
        visits: Some(&n),
        mask: Some(&mask),
    };
    for rule in [Rule::GREEDY, Rule::Elite(1), Rule::Boltzmann(0.25)] {
        assert_eq!(read(&input, rule).unwrap(), [f64::MAX]);
    }
    let epsilon = Rule::EpsilonGreedy(0.5);
    for rule in [epsilon, Rule::Visits] {
        let value = read(&input, rule).unwrap()[0];
        assert!((value / f64::MAX - 0.5).abs() < 1e-15);
    }
    let mut critic = q;
    critic.swap(0, 64);
    input.critic = Some(&critic);
    for rule in [Rule::GREEDY, Rule::Elite(1), Rule::Boltzmann(0.25)] {
        assert_eq!(read(&input, rule).unwrap(), [-f64::MAX]);
    }
    let value = read(&input, Rule::Boltzmann(f64::MAX)).unwrap()[0];
    assert!((value / f64::MAX + 1_f64.tanh()).abs() < 1e-14);
    for rule in [epsilon, Rule::Visits] {
        let value = read(&input, rule).unwrap()[0];
        assert!((value / f64::MAX + 0.5).abs() < 1e-15);
    }
    input.mask = None;
    for rule in [epsilon, Rule::Visits] {
        assert_eq!(read(&input, rule), Err(Error::Numerical { row: 0 }));
    }
}

#[test]
fn fused_validation_checks_the_original_support_before_readout() {
    let input = RootSlices {
        actions: 2,
        scores: &[1., 2., 3., f64::NEG_INFINITY],
        visits: Some(&[2, 1, 0, 0]),
        critic: None,
        mask: None,
    };
    for rule in [
        Rule::Visits,
        Rule::EpsilonGreedy(0.3),
        Rule::GREEDY,
        Rule::Boltzmann(0.3),
    ] {
        assert_eq!(read(&input, rule), Err(Error::Numerical { row: 1 }));
    }
    let empty = RootSlices {
        scores: &[1., 2., 3., 4.],
        mask: Some(&[1, 1, 0, 0]),
        ..input
    };
    for rule in [
        Rule::Visits,
        Rule::EpsilonGreedy(0.3),
        Rule::GREEDY,
        Rule::Boltzmann(0.3),
    ] {
        assert_eq!(read(&empty, rule), Err(Error::Root { row: 1 }));
    }
}

#[test]
fn missing_optional_columns_are_never_read() {
    let mut input = RootSlices {
        actions: 3,
        scores: &[1., -1., 0., 1., 1., 4.],
        critic: None,
        visits: None,
        mask: None,
    };
    assert_eq!(read(&input, Rule::Visits).unwrap(), [0., 2.]);
    assert_eq!(read(&input, Rule::Argmax).unwrap(), [1., 4.]);
    input.visits = Some(&[1]);
    assert_eq!(read(&input, Rule::Visits), Err(Error::Dimensions));
}

fn targets(
    input: &RootSlices<'_>,
    rule: Rule,
    block: usize,
) -> Result<crate::TargetColumns, Error> {
    let data = input
        .submit_targets(
            &RootStaging::new(0, 8192),
            block,
            rule,
            |&x| x,
            |&n| n,
            |&m| m,
        )?
        .read()?;
    Ok(crate::TargetColumns {
        actions: data.actions,
        policy: data.policy.into_vec(),
        value: data.value.into_vec(),
    })
}

#[test]
fn streamed_policy_and_critic_match_resident_targets() {
    for (width, rows, block) in [
        (8, 2051, 2051),
        (16, 2048, 2048),
        (9, 25, 6),
        (33, 31, 14),
        (55, 7, 3),
    ] {
        let n = width * rows;
        let flags: Vec<_> = (0..n).map(|i| if i % 5 == 1 { 0 } else { 193 }).collect();
        let mask: Vec<_> = flags.iter().map(|x| *x != 0).collect();
        let q: Vec<_> = (0..n)
            .map(|i| {
                if mask[i] {
                    (i % 6) as f64 - 2.
                } else {
                    f64::NAN
                }
            })
            .collect();
        let y: Vec<_> = (0..n)
            .map(|i| {
                if mask[i] {
                    9. - (i % 41) as f64
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        let ns: Vec<_> = (0..n).map(|i| (i % 7) as u32).collect();
        let input = RootSlices {
            actions: width,
            scores: &q,
            critic: Some(&y),
            visits: Some(&ns),
            mask: Some(&flags),
        };
        let mut one = CudaRootBatch::from_owned_pair(
            width,
            q.clone(),
            y.clone(),
            Some(ns.clone()),
            Some(&mask),
            0,
        )
        .unwrap();
        for rule in [
            Rule::Visits,
            Rule::Boltzmann(0.25),
            Rule::GREEDY,
            Rule::Argmax,
            Rule::EpsilonGreedy(0.1),
            Rule::Elite(4),
            Rule::EpsilonGreedy(1.),
        ] {
            let got = targets(&input, rule, block).unwrap();
            let reference = one.run(rule).unwrap();
            assert_eq!(got.actions, reference.actions);
            assert_eq!(got.policy, reference.policy, "{width} {rule:?}");
            assert_eq!(got.value, reference.value, "{width} {rule:?}");
        }
    }
}

#[test]
fn streamed_policy_checks_unit_counts_and_defers_late_errors() {
    let mut input = RootSlices {
        actions: 2,
        scores: &[1., 3., 1., 1., 3., 9., 0., 4., 7., 2.],
        critic: None,
        visits: None,
        mask: None,
    };
    let got = targets(&input, Rule::Visits, 2).unwrap();
    assert_eq!(got.policy, [0.5; 10]);
    assert_eq!(got.value, [2., 1., 6., 2., 4.5]);
    input.visits = Some(&[1, 1, 2, 0, 2, 1, 0, 1, 0, 0]);
    assert_eq!(
        targets(&input, Rule::Visits, 2),
        Err(Error::Root { row: 4 })
    );
    input.critic = Some(&[0., 1., 1., 2., 3., 4., 2., 2., f64::NAN, 3.]);
    for rule in [
        Rule::Visits,
        Rule::Boltzmann(1.),
        Rule::Argmax,
        Rule::Elite(2),
    ] {
        assert_eq!(targets(&input, rule, 2), Err(Error::Numerical { row: 4 }));
    }
    input.mask = Some(&[1, 1, 1, 1, 1, 1, 1, 1, 0, 1]);
    assert_eq!(targets(&input, Rule::Elite(2), 2), Err(Error::Config));
    assert_eq!(targets(&input, Rule::GREEDY, 2).unwrap().value[4], 3.);
}
