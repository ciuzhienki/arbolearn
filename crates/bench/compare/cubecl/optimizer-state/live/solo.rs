/// One live learner. Verify against the paired run only after its final ordinary step, keeping host comparisons outside every timed interval.
fn solo(
    name: &str,
    model: Mdp,
    seed: u64,
    rule: Rule,
    (width, batch, hidden, sync): (usize, usize, usize, u64),
) -> Result<()> {
    let reference = std::env::var("MCTS_LIVE_VALUES_PATH")?;
    let d = Device::cuda(0);
    assert!(crate::_cube::eager_cuda(&d));
    let cfg = DqnConfig {
        rule,
        gamma: 0.95,
        learning_rate: 0.004,
        sync_every: sync,
    };
    let weights = Mlp::new(model.states(), hidden, model.actions(), &d, seed)?.export()?;
    let stream = samples(&model, seed, 2 * width * batch, cfg.gamma)?;
    let mut live = Dqn::new(Mlp::from_weights(&weights, &d)?, &d, cfg)?;
    let prepare =
        |rows: &[Sample]| live.prepare_with_rule(&rows.iter().collect::<Vec<_>>(), Argmax);
    let chunks = stream.rows.chunks_exact(batch);
    let prefix = chunks
        .clone()
        .take(2)
        .map(&prepare)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let inputs = chunks
        .map(prepare)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut rolling = RollingReplay::record(&weights, &d, cfg, inputs, width)?;
    let end = 2 + (WARM + CALLS) * width + 1;
    let mut reports = Vec::with_capacity(end);
    for input in &prefix {
        reports.push(live.update_prepared(input)?);
    }
    let prefix_online = live.model().export()?.data;
    let prefix_target = live.target().export()?.data;
    let rates = (0..2 * width)
        .map(|i| if i % 3 == 0 { 0.002 } else { 0.004 })
        .collect::<Vec<_>>();
    let mut ns = Vec::with_capacity(WARM + CALLS);
    for i in 0..WARM + CALLS {
        let group = i % 2;
        let range = group * width..(group + 1) * width;
        let (duration, output) = timed(|| rolling.advance(&mut live, group, &rates[range]))?;
        assert_eq!(output.len(), width);
        ns.push(duration);
        reports.extend(output);
    }
    let online = live.model().export()?.data;
    let target = live.target().export()?.data;
    reports.push(live.update_prepared(&prefix[0])?);
    let next_online = live.model().export()?.data;
    let next_target = live.target().export()?.data;

    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(reference)?)?;
    let mut result = serde_json::json!({
        "task": name, "method": format!("{rule:?}").to_lowercase(), "seed": seed,
        "width": width, "batch": batch, "hidden": hidden, "sync": sync,
        "prefix": 2, "warmup_groups": WARM, "timed_groups": CALLS, "next_step": end,
    });
    for (k, value) in result.as_object().ok_or("case")? {
        assert_eq!(&v[k], value, "{k}");
    }
    for (k, actual) in [("gamma", cfg.gamma), ("learning_rate", cfg.learning_rate)] {
        assert_eq!(v[k].as_f64().ok_or("setting")? as f32, actual as f32);
    }
    let expected: Vec<f32> = serde_json::from_value(v["rates"].take())?;
    assert!(rates.iter().map(|&x| x as f32).eq(expected));
    let recorded: Vec<(usize, usize, usize, f32, f32)> =
        serde_json::from_value(v["samples"].take())?;
    assert_eq!(stream.samples, recorded);
    let features: Vec<Vec<f32>> = serde_json::from_value(v["features"].take())?;
    let legal: Vec<Vec<usize>> = serde_json::from_value(v["legal"].take())?;
    assert!(stream.states.iter().map(|s| &s.state).eq(&features));
    assert!(stream.states.iter().map(|s| &s.actions).eq(&legal));
    let losses: Vec<[f32; 2]> = serde_json::from_value(v["losses"].take())?;
    assert_eq!((reports.len(), losses.len()), (end, end));
    assert_eq!(live.updates(), end as u64);
    for (i, (report, [_, loss])) in reports.iter().zip(losses).enumerate() {
        let step = (i + 1) as u64;
        assert_eq!(report.step, step);
        assert_eq!(report.synced, step.is_multiple_of(sync));
        assert_eq!(report.loss.to_bits(), loss.to_bits(), "loss at step {step}");
    }
    for (key, data) in [
        ("initial", weights.data),
        ("prefix_online", prefix_online),
        ("prefix_target", prefix_target),
        ("online", online),
        ("target", target),
        ("next_online", next_online),
        ("next_target", next_target),
    ] {
        let row = if key == "initial" {
            &v[key]
        } else {
            &v[key][1]
        };
        let saved = row.as_array().ok_or("snapshot")?;
        assert_eq!(saved.len(), data.len());
        for (i, (x, y)) in data.iter().zip(saved).enumerate() {
            let expected = y.as_f64().ok_or("weight")? as f32;
            assert_eq!((*x as f32).to_bits(), expected.to_bits(), "{key}[{i}]");
        }
    }
    result["verified"] = true.into();
    result["warmup_ns"] = serde_json::json!(&ns[..WARM]);
    result["times_ns"] = serde_json::json!(&ns[WARM..]);
    println!("MCTS_LIVE_SOLO {result}");
    Ok(())
}

#[test]
#[ignore = "one isolated live learner and a paired reference file"]
fn live_solo_lake() -> Result<()> {
    solo(
        "lake",
        FrozenLake::default().model()?,
        41,
        Rule::Double,
        (35, 17, 31, 8),
    )
}

#[test]
#[ignore = "one isolated live learner and a paired reference file"]
fn live_solo_cliff() -> Result<()> {
    solo(
        "cliff",
        CliffWalking::default().model()?,
        9109,
        Rule::Dqn,
        (8, 128, 127, 7),
    )
}
