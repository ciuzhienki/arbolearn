//! Hold out entire roots, including all reads and every action.

use arbolearn::root::{Error, masked_argmax};
use arbolearn_validation::{CandidateCalibration, ConfigError, SearchCalibration};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn dependent_reads_get_one_rank_per_root() -> Result {
    // Each trace contains 256 copies of the same mistake. Three roots cannot justify a finite 90% radius, regardless of their budgets.
    let mut calibration = SearchCalibration::new(0.1)?;
    for _ in 0..3 {
        calibration.observe(&[0., 1.], std::iter::repeat_n(&[0., 2.][..], 256))?;
    }
    let guard = calibration.finish()?;
    assert_eq!(guard.radius(), f64::INFINITY);
    let mut review = guard.start(1);
    assert_eq!(review.observe(&[f64::MAX, -f64::MAX])?, f64::INFINITY);
    assert_eq!(review.action(), 1);
    assert_eq!(guard.start(0).observe(&[0.])?, 0.);
    Ok(())
}

#[test]
fn simultaneous_coverage_at_every_held_out_rank() -> Result {
    // Correlated estimates with a large shared offset. The bad checkpoint changes with the root. Include both signs of the error.
    let rows = (0..32)
        .map(|i| {
            let x = f64::from(i);
            let biased = [102. + x, 101., 100. - x];
            let clean = [5., 6., 7.];
            if i % 2 == 0 {
                [biased, clean]
            } else {
                [clean, biased]
            }
        })
        .collect::<Vec<_>>();
    for misses in 1..32 {
        let mut failures = 0;
        for (i, excluded) in rows.iter().enumerate() {
            let mut calibration = SearchCalibration::new(f64::from(misses) / 32.)?;
            for (j, row) in rows.iter().enumerate() {
                if i != j {
                    calibration.observe(&[0., 1., 2.], row.iter().map(|a| &a[..]))?;
                }
            }
            let guard = calibration.finish()?;
            let mut review = guard.start(0);
            let covered = guard.covers(&[0., 1., 2.], excluded.iter().map(|q| &q[..]))?;
            assert_eq!(covered, 4. + 2. * i as f64 <= guard.radius());
            for q in excluded {
                let upper = review.observe(q)?;
                let action = review.action();
                let actual = *[0., 1., 2.].get(action).ok_or("unknown action")?;
                if covered {
                    assert!(upper >= 2. - actual);
                }
            }
            failures += i32::from(!covered);
        }
        assert_eq!(failures, misses);
    }
    Ok(())
}

#[test]
fn promote_only_on_a_clear_gap_and_remember_earlier_bounds() -> Result {
    let mut calibration = SearchCalibration::new(0.5)?;
    calibration.observe(&[0., 0.5], [&[0., 0.][..], &[0., 1.], &[0., 1.]])?;
    let guard = calibration.finish()?;
    assert!((guard.radius() - 0.5).abs() < 1e-12);
    let mut review = guard.start(1);
    let initial = review.observe(&[1., 0.5, -1.])?;
    assert_eq!(review.action(), 1);
    assert_eq!(initial, f64::INFINITY);
    let gain = review.observe(&[1., 0., 0.75])?;
    assert_eq!(review.action(), 0);
    assert!((gain - 0.25).abs() < 1e-12);
    assert_eq!(review.observe(&[1., 1., 1.1])?, gain);
    assert_eq!(review.action(), 0);
    Ok(())
}

#[test]
fn exact_scores_ties_and_floating_point_boundaries() -> Result {
    let mut calibration = SearchCalibration::new(0.5)?;
    calibration.observe(&[0., 1.], [&[0., 1.][..]])?;
    let guard = calibration.finish()?;
    assert_eq!(guard.radius(), 0.);
    let mut review = guard.start(1);
    assert_eq!(review.observe(&[0., 0.])?, f64::INFINITY);
    assert_eq!(review.action(), 1);
    let mut extreme = guard.start(1);
    assert_eq!(extreme.observe(&[f64::MAX, -f64::MAX])?, 0.);
    assert_eq!(extreme.action(), 0);

    let mut overflow = SearchCalibration::new(0.5)?;
    overflow.observe(&[f64::MAX, 1.], [&[-f64::MAX, 1.][..]])?;
    assert_eq!(overflow.finish()?.radius(), f64::INFINITY);

    // As binary64, 0.3 lies just below three tenths. Ten times that rounds to three, but allowing three ranks to fail exceeds the risk.
    let mut below = SearchCalibration::new(0.3)?;
    for i in 0..9 {
        below.observe(&[1., 0.], [&[0., f64::from(i)][..]])?;
    }
    assert!((below.finish()?.radius() - 8.).abs() < 1e-12);
    Ok(())
}

#[test]
fn rounding_can_change_coverage_at_a_near_tie() -> Result {
    // Contracts, first read. Both roots attain the trace maximum on the two slots below.
    // Iterate the fitted payment rows to the recorded checkpoint, then discount once at entry.
    for (fused, radius_bits, covered) in [
        (false, 0x400a_ffff_ffff_e186, false),
        (true, 0x400a_ffff_ffff_e18c, true),
    ] {
        let entry = |count: i32| {
            let payment = f64::from(count) / 16.;
            let mut v = 0_f64;
            for _ in 0..262 {
                v = if fused {
                    0.9_f64.mul_add(v, payment)
                } else {
                    0.9 * v + payment
                };
            }
            0.9 * v
        };
        // Keep 520036 (slots 4, 5) at rank 116 of 127 with strictly lower and higher controls.
        let mut calibration = SearchCalibration::new(0.1)?;
        for _ in 0..115 {
            calibration.observe(&[0., 0.], [&[0., 0.][..]])?;
        }
        calibration.observe(&[11, 14].map(entry), [&[15, 12].map(entry)[..]])?;
        for _ in 0..11 {
            calibration.observe(&[0., 5.], [&[1., 0.][..]])?;
        }
        let guard = calibration.finish()?;
        assert_eq!(guard.radius().to_bits(), radius_bits);

        // 540007 (slots 0, 7) has the same exact gap sum, (4 + 2) * 9/16 vs (3 + 3) * 9/16.
        let labels = [11, 13].map(entry);
        let forecast = [15, 11].map(entry);
        let mut held_out = SearchCalibration::new(0.5)?;
        held_out.observe(&labels, [&forecast[..]])?;
        assert_eq!(held_out.finish()?.radius().to_bits(), 0x400a_ffff_ffff_e189);
        assert_eq!(guard.covers(&labels, [&forecast[..]])?, covered);

        // At 610211 both radii still leave positive potential for a zero-price search.
        let first = [9, 15, 5, 1, 9, 3, 3, 9].map(entry);
        let reading = guard.start(1).read(1, &first)?;
        let ulp = guard.radius().next_up() - guard.radius();
        let steps = if fused { 11. } else { 5. };
        assert_eq!(reading.potential, (steps * ulp).next_up());
    }
    Ok(())
}

#[test]
fn covered_traces_protect_every_incumbent_and_gain_bound() -> Result {
    let values = [0., 1., 2.];
    let mut triples = Vec::new();
    for a in values {
        for b in values {
            for c in values {
                triples.push([a, b, c]);
            }
        }
    }
    for radius in 0..=4 {
        let mut c = SearchCalibration::new(0.5)?;
        c.observe(&[0., f64::from(radius)], [&[0., 0.][..], &[0., 0.]])?;
        let guard = c.finish()?;
        for labels in &triples {
            let best = labels.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for a in &triples {
                for b in &triples {
                    let trace = [&a[..], &b[..]];
                    if !guard.covers(labels, trace)? {
                        continue;
                    }
                    for q in trace {
                        assert!(
                            guard
                                .candidate_mask(q)?
                                .zip(labels)
                                .any(|(on, &y)| on && y == best)
                        );
                    }
                    for (i, &y) in labels.iter().enumerate() {
                        let mut review = guard.start(i);
                        let mut incumbent = y;
                        for q in trace {
                            let gain = review.observe(q)?;
                            let chosen = *labels.get(review.action()).ok_or("invalid slot")?;
                            assert!(chosen >= incumbent);
                            assert!(gain >= best - chosen);
                            incumbent = chosen;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn rejected_observations_change_neither_ranks_nor_review_state() -> Result {
    for risk in [0., 1., f64::NAN, f64::INFINITY] {
        assert!(matches!(
            SearchCalibration::new(risk),
            Err(ConfigError::Risk)
        ));
    }
    assert!(matches!(
        SearchCalibration::new(0.5)?.finish(),
        Err(Error::NoVisits)
    ));
    let mut c = SearchCalibration::new(0.25)?;
    let q = &[1., 2.][..];
    assert_eq!(c.observe(&[], []), Err(Error::NoDecision));
    assert_eq!(c.observe(q, []), Err(Error::Dimensions));
    assert_eq!(c.observe(q, [q, &[1.]]), Err(Error::Dimensions));
    assert_eq!(c.observe(&[0., f64::NAN], [q]), Err(Error::NonFinite));
    for _ in 0..3 {
        c.observe(q, [q, q])?;
    }
    assert_eq!(c.observe(q, [&[0., -100.][..]]), Err(Error::Dimensions));
    assert_eq!(c.observe(q, [q, &[f64::NAN, 0.]]), Err(Error::NonFinite));
    let guard = c.finish()?;
    assert_eq!(guard.radius(), 0.);
    assert_eq!(guard.start(2).observe(q), Err(Error::Dimensions));
    let mut review = guard.start(0);
    assert_eq!(review.observe(q)?, 0.);
    assert_eq!(review.observe(&[4.]), Err(Error::Dimensions));
    assert_eq!(review.observe(&[4., f64::NAN]), Err(Error::NonFinite));
    assert_eq!(review.action(), 1);
    // The shape alone can be checked. Read the same slot order at run time.
    assert_eq!(review.observe(q)?, 0.);
    assert_eq!(review.observe(q), Err(Error::Dimensions));
    Ok(())
}

#[test]
fn candidate_mask_handles_ties_bad_inputs_and_insufficient_data() -> Result {
    let mut c = SearchCalibration::new(0.5)?;
    c.observe(&[2., 1.], [&[2., 1.][..]])?;
    let guard = c.finish()?;
    assert!(guard.candidate_mask(&[5., 1., 5.])?.eq([true, false, true]));
    assert!(
        guard
            .candidate_mask(&[f64::MAX, -f64::MAX])?
            .eq([true, false])
    );
    assert!(matches!(guard.candidate_mask(&[]), Err(Error::NoDecision)));
    assert!(matches!(
        guard.candidate_mask(&[1., f64::NAN]),
        Err(Error::NonFinite)
    ));
    let mut small = SearchCalibration::new(0.01)?;
    small.observe(&[1.], [&[1.][..]])?;
    assert!(
        small
            .finish()?
            .candidate_mask(&[-f64::MAX, f64::MAX])?
            .all(|ok| ok)
    );
    Ok(())
}

#[test]
fn a_fading_lead_can_keep_the_action_and_the_historical_bound() -> Result {
    let mut calibration = SearchCalibration::new(0.1)?;
    for _ in 0..15 {
        let tie = &[0., 0.][..];
        calibration.observe(&[0., 1.], [tie, tie])?;
    }
    let guard = calibration.finish()?;
    let mut review = guard.start(0);
    let first = review.read(0, &[3., 0.])?;
    assert!(first.agreed);
    assert_eq!(first.potential, 0.);
    assert_eq!(first.confirmation, None);
    let weaker = [0.25, 0.];
    assert_eq!(review.read(2, &weaker), Err(Error::Dimensions));
    assert_eq!(review.read(0, &[f64::NAN, 0.]), Err(Error::NonFinite));
    let next = review.read(0, &weaker)?;
    assert_eq!(next.potential, 0.);
    assert_eq!(next.action, 0);
    let mut latest = guard.start(review.action());
    let fresh = latest.observe(&weaker)?;
    assert!(fresh >= 0.75);
    assert_eq!(next.confirmation, Some(fresh));
    assert_eq!(review.read(0, &weaker), Err(Error::Dimensions));
    Ok(())
}

#[test]
fn confirmation_requires_consecutive_agreement_on_one_action() -> Result {
    let mut calibration = SearchCalibration::new(0.1)?;
    for _ in 0..15 {
        calibration.observe(&[0., 1.], std::iter::repeat_n(&[0., 0.][..], 7))?;
    }
    let mut review = calibration.finish()?.start(0);
    let leading = &[3., 0.];
    let switched = &[0., 3.];
    let veto = review.read(1, leading)?;
    assert!(!veto.agreed);
    assert_eq!(veto.confirmation, None);
    assert_eq!(review.read(0, leading)?.confirmation, None);
    let change = review.read(1, switched)?;
    assert!(change.agreed);
    assert_eq!(change.action, 1);
    assert_eq!(change.confirmation, None);
    assert_eq!(review.read(1, switched)?.confirmation, Some(0.));
    assert_eq!(review.observe(switched)?, 0.);
    assert_eq!(review.read(1, switched)?.confirmation, None);
    // The incumbent survives a small opposing lead but has no current bound.
    let stale = review.read(1, &[0.5, 0.])?;
    assert!(stale.agreed);
    assert_eq!(stale.potential, 0.);
    assert_eq!(stale.confirmation, None);
    Ok(())
}

#[test]
fn reference_ties_use_the_highest_forecast_and_ignore_label_units() -> Result {
    for y in [[1., 1., 0.], [1e30, 1e30, -2e30]] {
        let mut fit = CandidateCalibration::new(0.25)?;
        for _ in 0..3 {
            fit.observe(&y, &[-100., 6., 8.])?;
        }
        let guard = fit.finish()?;
        assert_eq!(guard.radius(), 2.0_f64.next_up());
        assert!(guard.candidate_mask(&[8., 6., 5.])?.eq([true, true, false]));
    }
    Ok(())
}

#[test]
fn invalid_observations_do_not_change_rank_and_limited_data_keeps_every_slot() -> Result {
    let mut fit = CandidateCalibration::new(0.25)?;
    fit.observe(&[1.], &[0.])?;
    fit.observe(&[0., 0.], &[0., 2.])?;
    assert!(fit.observe(&[1.], &[]).is_err());
    assert!(fit.observe(&[f64::NAN], &[0.]).is_err());
    assert!(fit.observe(&[1.], &[f64::INFINITY]).is_err());
    assert!(fit.observe(&[], &[]).is_err());
    let guard = fit.finish()?;
    assert!(guard.radius().is_infinite());
    assert!(guard.candidate_mask(&[-f64::MAX, f64::MAX])?.all(|x| x));
    Ok(())
}

#[test]
fn menu_is_nested_for_every_ternary_three_action_root() -> Result {
    let rows = (0..27).map(|i| [i % 3, i / 3 % 3, i / 9].map(f64::from));
    for labels in rows.clone() {
        for q in rows.clone() {
            let mut fit = CandidateCalibration::new(0.5)?;
            let mut previous = SearchCalibration::new(0.5)?;
            fit.observe(&labels, &q)?;
            previous.observe(&labels, [q.as_slice()])?;
            let guard = fit.finish()?;
            let old = previous.finish()?;
            assert!(guard.radius() <= old.radius());
            let (_, y) = masked_argmax(&labels, None, None)?;
            let menu = guard.candidate_mask(&q)?;
            assert!(menu.clone().zip(labels).any(|(keep, v)| keep && v == y));
            assert!(menu.zip(old.candidate_mask(&q)?).all(|(x, z)| !x || z));
        }
    }
    Ok(())
}

#[test]
fn tied_reference_optima_retain_the_declared_held_out_ranks() -> Result {
    let labels = [0., 2., 2.];
    for misses in 1..16 {
        let mut failures = 0;
        for held in 0..16 {
            let mut fit = CandidateCalibration::new(f64::from(misses) / 16.)?;
            for i in 0..16 {
                if i != held {
                    fit.observe(&labels, &[f64::from(i), -1., 0.])?;
                }
            }
            let q = [f64::from(held), -1., 0.];
            let kept = fit.finish()?.candidate_mask(&q)?.skip(1).any(|keep| keep);
            failures += i32::from(!kept);
        }
        assert_eq!(failures, misses);
    }
    Ok(())
}

#[test]
fn a_zero_radius_keeps_only_maxima_and_a_finite_radius_rejects_overflow() -> Result {
    let mut fit = CandidateCalibration::new(0.5)?;
    fit.observe(&[1., 0.], &[1., 0.])?;
    let exact = fit.finish()?;
    assert_eq!(exact.radius(), 0.);
    assert!(
        exact
            .candidate_mask(&[f64::from_bits(1), 0.])?
            .eq([true, false])
    );

    for gap in [1., f64::MAX.next_down()] {
        let mut fit = CandidateCalibration::new(0.5)?;
        fit.observe(&[0., 1.], &[gap, 0.])?;
        let guard = fit.finish()?;
        let bound = guard.radius();
        assert!(guard.candidate_mask(&[bound, 0.])?.all(|on| on));
        let q = if bound == f64::MAX {
            [bound, -bound]
        } else {
            [bound.next_up(), 0.]
        };
        assert!(guard.candidate_mask(&q)?.eq([true, false]));
    }
    Ok(())
}
