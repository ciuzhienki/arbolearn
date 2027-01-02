//! A group has exactly the same order, errors and lifetime as individual snapshots.

use super::*;

#[test]
fn prepare_many_checks_the_whole_list_and_keeps_independent_snapshots() -> Result<(), Error> {
    let q = vec![1., 1., f64::NAN, 0., 2., -3.];
    let y = vec![4., 2., f64::INFINITY, -8., 2., 3.];
    let mask = [true, true, false, true, true, true];
    let visits = vec![2, 1, 3, 4, 0, 1];
    let mut roots = CudaRootBatch::from_owned_pair(3, q, y, Some(visits), Some(&mask), 0)?;
    let rules = [
        Rule::Visits,
        Rule::GREEDY,
        Rule::Argmax,
        Rule::EpsilonGreedy(0.5),
        Rule::Boltzmann(2.),
        Rule::Elite(2),
        Rule::Visits,
    ];
    let expected = rules.map(|r| roots.run(r).unwrap());
    let snapshots = roots.prepare_many(&rules)?;
    assert_eq!(snapshots.len(), rules.len());
    assert!(matches!(roots.prepare_many(&[]), Err(Error::Dimensions)));
    assert!(matches!(
        roots.prepare_many(&[Rule::Visits, Rule::Elite(3)]),
        Err(Error::Config)
    ));
    assert!(matches!(
        roots.prepare_many(&[Rule::Argmax, Rule::Boltzmann(0.)]),
        Err(Error::Config)
    ));
    let later = roots.prepare_many(&[Rule::GREEDY])?;
    drop(roots);

    for (snapshot, expected) in snapshots.iter().zip(&expected) {
        let actual = snapshot.read()?;
        assert_eq!(actual.policy.as_ref(), expected.policy);
        assert_eq!(actual.value.as_ref(), expected.value);
    }
    let last = later.first().ok_or(Error::Dimensions)?.read_decisions()?;
    assert_eq!(last.labels().value, expected[1].value);
    Ok(())
}

#[test]
fn greedy_winners_keep_the_lowest_finite_score_and_both_zero_signs() -> Result<(), Error> {
    for width in [1, 3, 32, 33, 96, 131] {
        let n = width * 4;
        let mut q = vec![f64::NEG_INFINITY; n];
        let mut y = vec![f64::NAN; n];
        let mut legal = vec![false; n];
        for (i, ((x, z), on)) in q.iter_mut().zip(&mut y).zip(&mut legal).enumerate() {
            let row = i / width;
            let slot = i % width;
            if slot + 1 == width || (row != 3 && slot % 5 == 3) {
                *on = true;
                *x = match row {
                    0 | 3 => -f64::MAX,
                    1 if slot + 1 == width => 0.,
                    1 => -0.,
                    _ => slot as f64,
                };
                *z = if row == 2 || row == 3 {
                    -0.
                } else {
                    slot as f64
                };
            }
        }
        let mut single = CudaRootBatch::from_scores(width, &q, None, Some(&legal), 0)?;
        let mut pair =
            CudaRootBatch::from_owned_pair(width, q.clone(), y.clone(), None, Some(&legal), 0)?;
        for (batch, critic) in [(&mut single, None), (&mut pair, Some(y.as_slice()))] {
            let reference = crate::RootReadout {
                actions: width,
                scores: &q,
                critic,
                visits: None,
                eligible: Some(&legal),
                rule: Rule::GREEDY,
                workers: 1,
            }
            .targets()?;
            let targets = batch.run(Rule::GREEDY)?;
            close(&targets.policy, &reference.policy);
            let values = batch.values(Rule::GREEDY)?;
            close(&targets.value, &reference.value);
            for ((x, y), z) in targets.value.iter().zip(values).zip(&reference.value) {
                assert_eq!(x.to_bits(), y.to_bits());
                if *z == 0. {
                    assert_eq!(x.to_bits(), z.to_bits());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn new_reads_preserve_a_saved_value_and_a_shared_policy() -> Result<(), Error> {
    let mut rows = CudaRootBatch::from_scores(3, &[1., 2., 0.], Some(&[2, 1, 1]), None, 0)?;
    let q = CudaRootBatch::from_scores(3, &[7., 3., -9.], None, None, 0)?;
    let first = rows.prepare(Rule::Visits)?;
    assert!(!rows.policy.handle.can_mut() && !rows.value.handle.can_mut());
    let other = first.with_critic(&q)?;
    drop(first);
    assert!(!rows.policy.handle.can_mut());
    let second = rows.prepare(Rule::Argmax)?;
    assert_eq!(rows.values(Rule::Visits)?, [1.]);
    let third = rows.run(Rule::EpsilonGreedy(1.))?;
    close(&third.policy, &[1. / 3.; 3]);
    let fixed = other.read()?;
    close(fixed.policy.as_ref(), &[0.5, 0.25, 0.25]);
    close(fixed.value.as_ref(), &[2.]);
    let original = second.read()?;
    close(original.policy.as_ref(), &[0., 1., 0.]);
    close(original.value.as_ref(), &[2.]);
    Ok(())
}
