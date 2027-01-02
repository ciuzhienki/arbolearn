//! The sign of a weighted return can determine the next root decision.
//! Compare adjacent slots and pairs separated by a whole warp.
use super::*;

mod short_rows;

#[test]
fn charged_advantages_keep_bootstrap_residuals() -> Result<(), Error> {
    let e = f64::EPSILON;
    let m = 2_f64.powi(104);
    let client = cubecl::Device::Cuda(CudaDevice { index: 0 }).client();
    // As in CudaForest::prior_decisions, the two values precede one
    // (actor, unit, doubled, transfer) trailer per decision.
    let priced = Buffer::upload(&client, &[m, 0., 0., m, 0., 0., 0., 1., 0., 0.]);
    let batch = CudaDecisionBatch {
        actions: 2,
        players: 1,
        scores: None,
        policy: Buffer::upload(&client, &[0.1_f64, 0.9, 1., 0.]),
        value: priced.section::<f64>(0, 2)?,
        priced: Some(priced),
        client,
    };
    let steps = crate::VTraceSteps {
        lanes: 2,
        rewards: &[m, 0.],
        discounts: &[1. - e, f64::MIN_POSITIVE * (0.5 + e)],
        roots: None,
        actions: &[0, 0],
        behavior: &[1., 1.],
        cuts: None,
        bootstrap: Some(&[m * (1. + e), 2_f64.powi(1023) * (1. - 2. * e)]),
        bootstrap_roots: None,
    };
    // Both rewards cancel their baselines. Subtracting the charges
    // leaves -m * e² and -4e², with ratios 0.1 and one respectively.
    let mut gpu = batch.advantages(steps, 1.)?;
    assert_eq!(gpu.run(1., 1.)?, [-0.1, -4. * e * e]);
    Ok(())
}

#[test]
fn exact_residuals_in_each_resident_readout() {
    let u = f64::from_bits(1);
    for width in [16, 47, 128] {
        let mut q = Vec::new();
        let mut y = Vec::new();
        let mut mask = Vec::new();
        let mut expected = Vec::new();
        for (big, small, other, value) in [
            (1e18, 3., -2., 0.0625),
            (-1e18, -3., 2., -0.0625),
            (f64::MAX, 1., 0., 0.0625),
            (-f64::MAX, -3., 1., -0.125),
            (1e200, 9. * u, 0., u),
            (1e200, -8. * u, -u, -u),
            (u, 3. * u, 5. * u, 0.),
            (1., f64::MIN_POSITIVE, -f64::MIN_POSITIVE, 0.),
        ] {
            for i in 0..width {
                let on = i < 14 || i + 2 >= width;
                mask.push(on);
                q.push(if on { 0. } else { f64::NAN });
                y.push(match i {
                    0 => big,
                    1 => small,
                    _ if !on => f64::NEG_INFINITY,
                    x if x + 2 == width => -big,
                    x if x + 1 == width => other,
                    _ => 0.,
                });
            }
            expected.push(value);
        }
        let mut roots = CudaRootBatch::from_owned_pair(
            width,
            q,
            y,
            Some(vec![u32::MAX; mask.len()]),
            Some(&mask),
            0,
        )
        .unwrap();
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::EpsilonGreedy(0.25),
            Rule::Boltzmann(1.),
            Rule::Elite(4),
        ] {
            let values = roots.values(rule).unwrap();
            let full = roots.run(rule).unwrap();
            assert_eq!(values, expected, "values {rule:?} width={width}");
            assert_eq!(full.value, expected, "full {rule:?} width={width}");
            let frozen = roots.prepare(rule).unwrap();
            let checked = frozen.critic_values(&roots).unwrap().read().unwrap();
            assert_eq!(checked.as_ref(), expected, "critic {rule:?} width={width}");
        }
    }
}

#[test]
fn a_constant_zero_keeps_the_sign_at_the_first_supported_original_slot() {
    let pool = RootStaging::new(0, 1 << 20);
    for width in [16, 47, 64, 512] {
        // The later tied action has a smaller lane number in a wide row.
        let later = if width > 32 { 32 } else { width - 1 };
        let mut q = vec![f64::NAN; width * 2];
        let mut y = q.clone();
        let mut flags = vec![false; q.len()];
        let mut counts = vec![0; q.len()];
        for (row, zero) in [0.0f64, -0.].into_iter().enumerate() {
            let base = row * width;
            for (index, x) in [(3, zero), (later, -zero)] {
                let i = base + index;
                y[i] = x;
                q[i] = x;
                flags[i] = true;
                counts[i] = 1;
            }
        }
        let check = |v: &[f64], rule: Rule| {
            assert_eq!(v.len(), 2);
            for (&a, b) in v.iter().zip([0.0_f64, -0.]) {
                assert_eq!(a.to_bits(), b.to_bits(), "width={width} rule={rule:?}");
            }
        };
        let compressed = pool
            .masked_maxima(width, &q, &flags, |&x| x, |&m| m)
            .unwrap()
            .read()
            .unwrap();
        check(compressed.as_ref(), Rule::Argmax);
        let mut single =
            CudaRootBatch::from_scores(width, &q, Some(&counts), Some(&flags), 0).unwrap();
        for rule in [
            Rule::Argmax,
            Rule::GREEDY,
            Rule::Visits,
            Rule::Boltzmann(0.2),
            Rule::EpsilonGreedy(0.2),
            Rule::Elite(2),
        ] {
            check(&single.values(rule).unwrap(), rule);
            check(&single.run(rule).unwrap().value, rule);
        }
        for (base, zero) in [(0, 0.0_f64), (width, -0.)] {
            // A legal but unvisited slot with a vanishing exponential
            // and an opposite zero sign must not win a sparse tie.
            flags[base + 1] = true;
            q[base + 1] = -10000.;
            y[base + 1] = -zero;
        }
        let mut pair =
            CudaRootBatch::from_owned_pair(width, q, y, Some(counts), Some(&flags), 0).unwrap();
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::Argmax,
            Rule::Boltzmann(0.2),
            Rule::Elite(2),
        ] {
            check(&pair.values(rule).unwrap(), rule);
            check(&pair.run(rule).unwrap().value, rule);
            let frozen = pair.prepare(rule).unwrap();
            check(
                frozen
                    .critic_values(&pair)
                    .unwrap()
                    .read()
                    .unwrap()
                    .as_ref(),
                rule,
            );
        }
    }
}

#[test]
fn ordinary_and_cancelled_visit_rows_share_one_submission() -> Result<(), Error> {
    // Mix both paths in the same warp group, at a block boundary, and
    // in the final partial block. Padding and unvisited slots still differ.
    let width = 65;
    let mut scores = vec![f64::NAN; 11 * width];
    let mut critic = scores.clone();
    let mut counts = vec![u32::MAX; scores.len()];
    let mut mask = vec![0u8; scores.len()];
    let mut expected = Vec::new();
    for row in 0..11 {
        let (x, w, y) = match row % 4 {
            0 => ([3., 6., 9.], [1, 1, 1], 6.),
            1 => ([3. * 2f64.powi(33), -2f64.powi(33), 0.], [1, 3, 6], 0.),
            2 => (
                [f64::MAX, 5., -f64::MAX],
                [u32::MAX, 1, u32::MAX],
                5. / 8589934591.,
            ),
            _ => ([0., 3., -4.], [0, 4, 0], 3.),
        };
        expected.push(y);
        for ((slot, score), n) in [0, 1, 64].into_iter().zip(x).zip(w) {
            let i = row * width + slot;
            scores[i] = slot as f64;
            critic[i] = score;
            counts[i] = n;
            mask[i] = 1;
        }
    }
    let submitted = RootSlices {
        actions: width,
        scores: &scores,
        critic: Some(&critic),
        visits: Some(&counts),
        mask: Some(&mask),
    }
    .submit(
        &RootStaging::new(0, 4096),
        3,
        Rule::Visits,
        |&q| q,
        |&n| n,
        |&m| m,
    )?;
    let eligible = mask.into_iter().map(|x| x != 0).collect::<Vec<_>>();
    let mut roots =
        CudaRootBatch::from_owned_pair(width, scores, critic, Some(counts), Some(&eligible), 0)?;
    let frozen = roots.prepare(Rule::Visits)?;
    assert_eq!(roots.values(Rule::Visits)?, expected);
    assert_eq!(roots.run(Rule::Visits)?.value, expected);
    assert_eq!(frozen.read()?.value.as_slice(), expected);
    assert_eq!(submitted.read()?.as_slice(), expected);
    Ok(())
}

#[test]
fn resident_probabilities_round_an_odd_visit_total_only_once() -> Result<(), Error> {
    // (2^32 - 1) * 2^21 + 2^21 + 1 = 2^53 + 1.
    let n = 1 << 21;
    let mut visits = vec![u32::MAX; n];
    visits.extend([0, n as u32 + 1]);
    let width = visits.len();
    let mut roots =
        CudaRootBatch::from_owned_scores(width, vec![1.; width], Some(visits), None, 0)?;
    let row = roots.run(Rule::Visits)?;
    let mass = (1_u64 << 53) + 1;
    let top = u64::from(u32::MAX);
    let sampler = [top, mass - top]
        .into_iter()
        .collect::<arbolearn::root::VisitSampler>();
    let p = sampler.probability(0).unwrap();
    assert_ne!(p, top as f64 / mass as f64);
    assert_eq!(row.policy[0], p);
    assert_eq!(row.policy[n - 1], p);
    assert_eq!(row.policy[n], 0.);
    assert_eq!(row.value[0], 1.);
    Ok(())
}
