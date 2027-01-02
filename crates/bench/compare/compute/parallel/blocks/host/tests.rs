use super::*;

fn example() -> Packed {
    Packed {
        h: 1,
        b: 1,
        rows: vec![0., 0., 0.5, 0., 1., 0., 0.5, 0., 0., 0.625],
        tail: vec![1., 2., 0.75],
    }
}

fn fixture(h: usize, b: usize) -> Packed {
    let mut rows = vec![0.; h * b * 10];
    let mut tail = vec![0.; b * 3];
    for i in 0..b {
        tail[i] = i as f64 / 8.;
        tail[b + i] = 0.125;
        tail[2 * b + i] = 0.5;
        for t in 0..h {
            let r = (i + 2 * t) as f64 / 16.;
            for (k, v) in [r, 0.25, 0.125, 0.25, 1., 0.25, 0.25, -0.5, -0.25, 0.625]
                .into_iter()
                .enumerate()
            {
                rows[(t * 10 + k) * b + i] = v;
            }
        }
    }
    Packed { h, b, rows, tail }
}

fn cell<'a>(text: &'a str, index: usize, name: &str) -> &'a str {
    let mut lines = text.lines();
    let keys: Vec<_> = lines.next().unwrap().split('\t').collect();
    let fields: Vec<_> = lines.nth(index).unwrap().split('\t').collect();
    assert_eq!(keys.len(), fields.len());
    fields[keys.iter().position(|&x| x == name).unwrap()]
}

#[test]
fn exact_hand_table_and_ties() {
    let p = example();
    p.validate().unwrap();
    let result = solve(&p, Engine::Serial).unwrap();
    assert_eq!(result.wire, [1.75, 1.5, 1., 0., 0.75, 0.625]);
    let mut dst = Vec::new();
    quality::verify(&p, &[0.], &result.wire, &mut dst).unwrap();
    let row = std::str::from_utf8(&dst).unwrap();
    for name in [
        "changed",
        "strict_failed",
        "policy_failed",
        "bit_differences",
    ] {
        assert_eq!(cell(row, 0, name), "0");
    }
    assert_eq!(cell(row, 0, "ties"), "1");
}

#[test]
fn packing_alone_does_not_validate_the_absolute_error_scale() {
    let small = 2f64.powi(-24);
    let p = Packed {
        h: 128,
        b: 1,
        rows: [16_777_215., 0., 0., 0., small, 0., 0.75, small, 0., 0.75].repeat(128),
        tail: vec![0., 0., small],
    };
    p.validate().unwrap();
    let result = solve(&p, Engine::Serial).unwrap();
    let mut dst = Vec::new();
    let error = quality::verify(&p, &[0.5], &result.wire, &mut dst).unwrap_err();
    assert!(error.to_string().contains("scoring range"));
    assert!(dst.is_empty());
}

#[test]
fn lanes_tail_layers_and_retry_counts() {
    let mut p = fixture(17, 9);
    p.rows[(10 * 16 + 4) * 9 + 6] = 2.0_f64.powi(-60);
    p.rows[10 * 16 * 9 + 6] = 0.;
    p.rows[(10 * 16 + 5) * 9 + 6] = 0.;
    p.validate().unwrap();
    let mut raw = p.allocate();
    p.unpack(&mut raw);
    let pair = raw.rows[3 * 17 + 2];
    assert_eq!(pair[0].reward, [7. / 16., 23. / 16.]);
    assert_eq!(pair[1].reward, [9. / 16., 1. / 16.]);
    assert_eq!(pair[0].next, [0.25, 0.5]);
    assert_eq!(pair[1].next, [0.5, 0.25]);
    assert_eq!(raw.terminal[3], [0.375, 0.5]);
    let a = solve(&p, Engine::Serial).unwrap();
    let b = solve(&p, Engine::Four).unwrap();
    assert_eq!(b.work.groups, 2);
    assert_eq!(b.methods[6], Arithmetic::RepeatedScaled);
    assert_eq!(a.methods, b.methods);
    assert!(
        a.wire
            .iter()
            .zip(&b.wire)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    for t in 0..17 {
        for i in 0..9 {
            for s in 0..2 {
                let d = a.native[i * 17 + t][s];
                assert_eq!(b.wire[(t * 6 + s) * 9 + i], d.value);
                assert_eq!(b.wire[(t * 6 + s + 2) * 9 + i], d.gap);
                assert_eq!(b.wire[(t * 6 + s + 4) * 9 + i], d.probability);
            }
        }
    }
}

#[test]
fn near_zero_and_inconclusive_proofs_keep_actual_errors() {
    let p = example();
    let mut table = solve(&p, Engine::Four).unwrap().wire;
    table[3] = 1e-12;
    let mut dst = Vec::new();
    quality::verify(&p, &[0.], &table, &mut dst).unwrap();
    let row = std::str::from_utf8(&dst).unwrap();
    for key in ["changed", "near", "strict_failed", "uncertain"] {
        assert_eq!(cell(row, 0, key), "1");
    }
    assert_eq!(cell(row, 0, "policy"), "1");
    table[4] = 1.;
    dst.clear();
    quality::verify(&p, &[0.], &table, &mut dst).unwrap();
    let row = std::str::from_utf8(&dst).unwrap();
    assert_eq!(cell(row, 0, "status"), "unbounded");
    assert_eq!(cell(row, 0, "root"), "0.25");
    assert_eq!(cell(row, 0, "endpoints"), "1");
    assert_eq!(cell(row, 0, "strict_failed"), "1");
    assert_eq!(cell(row, 0, "policy_failed"), "1");
}

#[test]
fn reject_invalid_coefficients_and_deliveries() {
    for (i, v) in [(6, 0.), (0, f64::NAN), (3, 1.1), (1, f64::INFINITY)] {
        let mut p = example();
        p.rows[i] = v;
        assert!(p.validate().is_err());
    }
    let mut p = example();
    p.tail[1] = 2.0_f64.powi(-60);
    assert!(p.validate().is_err());
    let mut p = example();
    p.rows[0] = 1.;
    p.rows[4] = 2.0_f64.powi(-60);
    assert!(p.validate().is_err());
    let p = fixture(3, 3);
    let mut table = solve(&p, Engine::Four).unwrap().wire;
    table[1] = f64::NAN;
    table[4 * 3 + 1] = -0.25;
    let mut dst = Vec::new();
    assert!(quality::verify(&p, &[0.5; 3], &table, &mut dst).is_err());
    let rows = std::str::from_utf8(&dst).unwrap();
    assert_eq!(cell(rows, 1, "status"), "invalid");
    assert_eq!(cell(rows, 1, "invalid"), "2");
    assert_eq!(cell(rows, 2, "status"), "checked");
    assert!(quality::verify(&p, &[0., -1., 0.], &table, &mut Vec::new()).is_err());
    assert!(quality::verify(&p, &[0.5; 3], &table[1..], &mut Vec::new()).is_err());
}

#[test]
fn phase_accounting_with_an_integer_counter() {
    let p = fixture(3, 5);
    let expected = solve(&p, Engine::Serial).unwrap();
    for engine in ["serial", "four"] {
        for endpoint in ["native", "packed", "fresh"] {
            let spec = timing::Spec::parse(engine, endpoint, "1", "2", "3").unwrap();
            let mut counter = 0;
            let (result, log) = timing::measure(&p, spec, || {
                counter += 1;
                counter
            })
            .unwrap();
            assert_eq!(result.wire, expected.wire);
            assert_eq!(counter, 12);
            assert_eq!(cell(&log, 0, "phase"), "first");
            assert_eq!(cell(&log, 0, "elapsed_ns"), "5");
            assert_eq!(cell(&log, 1, "phase"), "warmup");
            assert_eq!(cell(&log, 3, "phase"), "sample");
            assert_eq!(cell(&log, 3, "repeat"), "1");
            assert_eq!(cell(&log, 3, "calls"), "3");
            assert_eq!(cell(&log, 3, "elapsed_ns"), "1");
            assert_eq!(cell(&log, 3, "pairs"), "15");
        }
    }
    assert!(timing::Spec::parse("four", "fresh", "0", "0", "0").is_err());
}
