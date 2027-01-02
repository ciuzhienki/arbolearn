use super::*;

fn args(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_owned).collect()
}

#[test]
fn student_trace_is_one_untimed_fit() -> Result<()> {
    for text in ["archive 2 --trace", "archive 2 1 --trace"] {
        let cli = args(text);
        let request = Request::parse(&cli)?;
        assert_eq!(request.instrument, Instrument::Trace);
        assert_eq!((request.repeats, request.warmup_ms), (1, 0));
    }
    for text in [
        "archive 2 2 --trace",
        "archive 2 --warmup-ms 0 --trace",
        "archive 2 --trace --warmup-ms 1",
        "archive 2 --trace --profile",
        "archive 2 --observe --trace",
        "archive 2 --trace --trace",
    ] {
        assert!(Request::parse(&args(text)).is_err(), "{text}");
    }
    Ok(())
}

#[test]
fn student_trace_streams_complete_groups_with_archive_precision() -> Result<()> {
    let training = Training {
        trainer: "Student",
        width: 2,
        blocks: 1,
        batch: BATCH,
        steps: 4,
        group_steps: 2,
        groups: 2,
        separate_values: true,
        augmentation: Some("d4-balanced"),
        rate: RATE,
        epsilon: 1e-5,
    };
    let mut data = Vec::new();
    let weights = [0.1, 1.0f32.next_up(), -0.3];
    for step in [2, 4] {
        training.write_group(&mut data, step, &[0.5, 0.25], &weights, 3)?;
    }
    let length = data.len();
    assert!(
        training
            .write_group(&mut data, 2, &[0.5], &weights, 3)
            .is_err()
    );
    assert!(
        training
            .write_group(&mut data, 2, &[0.5, 0.25], &[f32::NAN], 1)
            .is_err()
    );
    assert_eq!(data.len(), length);
    let mut lines = std::str::from_utf8(&data)?.lines();
    for step in [2, 4] {
        let frame: Value = serde_json::from_str(lines.next().ok_or("missing frame")?)?;
        assert_eq!(
            frame,
            json!({
                "trainer":"Student", "width":2, "blocks":1, "batch":BATCH,
                "steps":4, "group_steps":2, "groups":2, "separate_values":true,
                "augmentation":"d4-balanced", "rate":RATE, "epsilon":1e-5, "step":step,
                "losses":[0.5,0.25], "weights":weights.map(f64::from),
            })
        );
    }
    assert!(lines.next().is_none());
    Ok(())
}

#[test]
fn student_checks_groups_and_excludes_objective_overrides() -> Result<()> {
    let cli = args("archive 3");
    let request = Request::parse(&cli)?;
    assert_eq!(request.groups(12)?, 4);
    assert_eq!((request.repeats, request.warmup_ms), (1, 0));
    assert!(request.groups(0).is_err() && request.groups(10).is_err());
    let cli = args("archive 2 --warmup-ms 100");
    assert_eq!(Request::parse(&cli)?.warmup_ms, 100);
    for (mode, flag) in [
        (Instrument::Observe, "--observe"),
        (Instrument::Profile, "--profile"),
    ] {
        let cli = args(&format!("archive 2 3 --warmup-ms 1 {flag}"));
        assert_eq!(Request::parse(&cli)?.instrument, mode);
    }
    for invalid in [
        "archive 2 --observe --profile",
        "archive",
        "archive 0",
        "archive 2 0",
        "archive 2 --teacher weights",
        "archive 2 --warmup-ms -1",
        "archive 2 3 --warmup-ms 0 --warmup-ms 1",
    ] {
        assert!(Request::parse(&args(invalid)).is_err(), "{invalid}");
    }
    solver_record(&json!({
        "source":"separate", "augmentation":"d4-balanced",
        "beta1":0.9, "beta2":0.999, "amsgrad":false, "weight_decay":0,
    }))?;
    for invalid in [
        json!({"amsgrad":true}),
        json!({"beta2":1}),
        json!({"policy_decay":1e-4}),
        json!({"trainer":"teacher"}),
    ] {
        assert!(solver_record(&invalid).is_err());
    }
    for field in [
        "teacher_policy",
        "policy_labels",
        "root_weight",
        "learning_rates",
    ] {
        assert!(solver_record(&json!({(field):[]})).is_err());
    }
    Ok(())
}

#[test]
fn student_keeps_cold_and_extra_fits_outside_the_timing_window() -> Result<()> {
    for ms in [0, 1] {
        let cli = args(&format!("archive 1 3 --warmup-ms {ms}"));
        let request = Request::parse(&cli)?;
        let mut calls = 0;
        let (times, losses) = measure(&request, 2, || {
            calls += 1;
            Ok(vec![1., calls as f32])
        })?;
        assert_eq!(times.times_ns.len(), 3);
        assert_eq!(calls, 1 + times.warmups + 3);
        assert_eq!(times.warmups == 0, ms == 0);
        assert!(times.warmup_ns >= u128::from(request.warmup_ms) * 1_000_000);
        assert_eq!(losses, [1., calls as f32]);
        assert_eq!(times.repeat_loss_max_spread, (calls - 1) as f32);
    }
    Ok(())
}

#[test]
fn student_rejects_malformed_losses_even_before_the_last_fit() -> Result<()> {
    let cli = args("archive 1 2");
    let request = Request::parse(&cli)?;
    for invalid in [vec![1.], vec![f32::INFINITY, 0.], vec![1., f32::NAN]] {
        for trial in 0..3 {
            let mut i = 0;
            let run = measure(&request, 2, || {
                let bad = i == trial;
                i += 1;
                Ok(if bad { invalid.clone() } else { vec![1., 2.] })
            });
            assert!(run.is_err());
            assert_eq!(i, trial + 1);
        }
    }
    Ok(())
}
