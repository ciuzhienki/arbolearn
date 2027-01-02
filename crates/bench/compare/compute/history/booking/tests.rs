use super::*;

#[test]
fn deterministic_bids_have_the_same_continuation_for_all_paths() {
    let log = vec![[0.6; 56]; 4];
    for name in b"DFEW" {
        let (plan, _) = tables::fit(*name, false, &log);
        for t in 0..7 {
            for z in 1..=4 {
                let expected = 0.15 * (7 - t).min(z) as f64;
                for j in 0..2 {
                    for a in 0..=usize::from(z < 4) {
                        assert!((plan.get(t, z, j, a) - expected).abs() < 1e-13);
                    }
                }
            }
        }
    }
}

#[test]
fn terminal_is_observed_but_censoring_is_not_terminal() {
    let blank = Plan::empty(28);
    assert_eq!(blank.get(7, 2, 0, 0), 0.);
    assert_eq!(blank.get(2, 0, 0, 1), 0.);
    assert!(std::panic::catch_unwind(|| blank.get(6, 2, 1, 0)).is_err());
    let mut log = vec![[0.375; 56]; 4];
    log[3][55] = f64::NAN;
    for code in COMPLETE.as_bytes() {
        assert!(std::panic::catch_unwind(|| tables::fit(*code, false, &log)).is_err());
    }
}

#[test]
fn no_estimator_reads_a_removed_capacity() {
    let bank = vec![[0.625; 56]; 4];
    let rows = buffer(&bank, true);
    for (k, cell) in rows[0].iter().enumerate() {
        assert_eq!(cell.is_nan(), position(k).1 == 2);
    }
    for name in GAP.as_bytes() {
        assert_eq!(
            tables::fit(*name, true, &rows),
            tables::fit(*name, true, &bank)
        );
    }
    for name in b"DFWBT" {
        assert!(std::panic::catch_unwind(|| tables::fit(*name, true, &rows)).is_err());
    }
    for code in [0, 11] {
        let fit = |log: &[Frame]| {
            net::fit(log, 921, true, code, Some((128, b'M')))
                .pop()
                .unwrap()
                .plan
        };
        assert_eq!(fit(&rows), fit(&bank));
    }
}

#[test]
fn pooled_structural_law_is_exact_only_when_the_band_is_irrelevant() {
    for task in ["external", "feedback", "weak", "strong"] {
        let law = Law::name(task);
        let optimum = tables::known(law);
        let counts = |t| {
            std::array::from_fn(|z| {
                std::array::from_fn(|j| law.numerator(case::index(t, z + 1, j)) as i64)
            })
        };
        let (b, _) = tables::integrate(b'B', false, 64, counts);
        let (oracle, changes) = grade(law, &optimum, &optimum);
        let (pooled, disagreement) = grade(law, &b, &optimum);
        assert_eq!(changes, 0.);
        assert!(oracle >= pooled - 1e-13);
        assert_eq!(disagreement < 1e-13, law.1 == 0);
    }
}

#[test]
fn calibration_and_deployment_export_the_same_network() {
    let rows: Vec<_> = (0..4).map(|i| Law::name("weak").generate(201, i)).collect();
    let all = net::fit(&rows, 810, false, 9, None);
    for m in all {
        let (code, step, mode) = setting(&m.key);
        let picked = net::fit(&rows, 810, false, code, Some((step, mode)))
            .pop()
            .unwrap();
        assert_eq!(m.plan, picked.plan);
    }
}
