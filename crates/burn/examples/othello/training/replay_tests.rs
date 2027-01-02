use super::*;

#[test]
fn new_splits_require_one_path_per_flag_in_either_order() -> Result<()> {
    for args in [
        "--calibrate a --positions b --readouts",
        "--positions b --calibrate a --readouts",
    ] {
        let args = args
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let (files, rest) = splits(&args)?;
        assert_eq!(
            files,
            Files {
                calibration: Some("a"),
                test: Some("b")
            }
        );
        assert_eq!(rest, ["--readouts"]);
    }
    for args in [
        "--positions",
        "--calibrate --readouts",
        "--positions a --positions b",
        "--calibrate a --calibrate b",
    ] {
        assert!(
            splits(
                &args
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn checkpoint_lists_end_at_the_next_option() -> Result<()> {
    for (args, expected) in [
        ("", &[][..]),
        ("a", &["a"]),
        ("--positions test", &[]),
        ("a --readouts", &["a"]),
        ("--checkpoints a b c --positions test", &["a", "b", "c"]),
        ("--checkpoints a b", &["a", "b"]),
    ] {
        let args: Vec<_> = args.split_whitespace().map(str::to_owned).collect();
        let (files, rest) = checkpoints(&args)?;
        assert_eq!(files, expected);
        assert_eq!(
            rest,
            args.iter()
                .skip_while(|s| !s.starts_with("--") || s.as_str() == "--checkpoints")
                .cloned()
                .collect::<Vec<_>>()
        );
    }
    for args in [
        vec!["--checkpoints".into()],
        vec!["--checkpoints".into(), "--positions".into()],
    ] {
        assert!(checkpoints(&args).is_err());
    }
    Ok(())
}

#[test]
fn record_preserves_holdout_order_and_checks_both_fits() -> Result<()> {
    assert!(run(&[]).is_err());
    let cases = dataset(34, 2718)?;
    let rows = cases
        .iter()
        .map(|case| json!({"moves":case.history, "values":case.outcomes}))
        .collect::<Vec<_>>();
    let weights = ResidualNet::new(config(4, 0), &default_device(), SEED)?.export()?;
    let row = json!({"width":4, "blocks":0, "holdout":2, "positions":rows, "final":weights});
    let parse = |row| -> Result<Record> {
        let mut archive: Archive = serde_json::from_value(row)?;
        Record::take(&mut archive)
    };
    let record = parse(row.clone())?;
    assert_eq!(record.test.len(), 2);
    assert!(
        record
            .test
            .iter()
            .map(|c| &c.history)
            .eq(cases.iter().skip(32).map(|c| &c.history))
    );
    let agent = record.learner(&weights)?;
    let model = decisions::frozen(&agent)?;
    let (views, _) = Views::parse(&[])?;
    errors::compare_roots(&model, views, &record.training, &record.test)?;
    assert!(errors::compare_roots(&model, views, &[], &record.test).is_err());
    let trace =
        |batch, packet, rows| decisions::trace(&agent, &record.test, batch, 16, packet, rows);
    assert!(trace(3, 1, 1).is_err());
    assert!(trace(1, 0, 1).is_err());
    assert!(trace(1, 1, 0).is_err());
    for packet in [1, 4] {
        assert_eq!(trace(1, packet, 1)?, trace(2, packet, 8)?);
    }
    assert!(record.predict(&[]).is_err());
    assert_eq!(record.predict(&weights)?, record.predict(&record.weights)?);
    for holdout in [0, 3, 35] {
        let mut invalid = row.clone();
        *invalid.get_mut("holdout").ok_or("missing holdout")? = json!(holdout);
        assert!(parse(invalid).is_err());
    }
    assert!(report(&record.test, "short", 8, &[], &[]).is_err());
    Ok(())
}

#[test]
fn independent_test_excludes_both_sides_of_the_record() -> Result<()> {
    let mut training = dataset(4, 2718)?;
    let test = training.split_off(2);
    let record = Record {
        config: config(4, 1),
        weights: vec![],
        auxiliary: None,
        training,
        test,
    };
    assert!(record.independent(&[]).is_err());
    let mut other = dataset(4, 2718)?;
    let test = other.split_off(2);
    assert!(record.independent(&other).is_err());
    assert!(record.independent(&test).is_err());
    record.independent(&dataset(3, 3141)?)?;
    Ok(())
}
