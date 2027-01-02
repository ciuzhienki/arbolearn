/// Outside timing, split the gradient arm into single steps to inspect every online model. Reject any change to the original grouped observations.
#[test]
#[ignore = "diagnostic replay of a verified CliffWalking run on eager CUDA"]
fn trace_gradient_cliff() -> Result<()> {
    use serde_json::Value;

    fn same(key: &str, saved: &Value, data: &[f64]) -> Result<()> {
        let row = saved.as_array().ok_or("missing reference weights")?;
        assert_eq!(row.len(), data.len(), "{key} count");
        for (i, (v, &x)) in row.iter().zip(data).enumerate() {
            let expected = v.as_f64().ok_or("invalid reference weight")? as f32;
            assert_eq!(expected.to_bits(), (x as f32).to_bits(), "{key}[{i}]");
        }
        Ok(())
    }

    let input = std::env::var("MCTS_LIVE_VALUES_PATH")?;
    let output = std::env::var("MCTS_LIVE_TRACE_PATH")?;
    assert_ne!(input, output);
    let mut v: Value = serde_json::from_slice(&std::fs::read(input)?)?;
    let expected = serde_json::json!({
        "task": "cliff", "method": "dqn", "width": 8, "batch": 128, "hidden": 127,
        "sync": 7, "seed": 9109, "prefix": 2, "warmup_groups": WARM,
        "timed_groups": CALLS, "next_step": 579,
    });
    for (k, value) in expected.as_object().ok_or("case")? {
        assert_eq!(&v[k], value, "{k}");
    }
    let cfg = DqnConfig {
        rule: Rule::Dqn,
        gamma: 0.95,
        learning_rate: 0.004,
        sync_every: 7,
    };
    let d = Device::cuda(0);
    assert!(crate::_cube::eager_cuda(&d));
    let model = CliffWalking::default().model()?;
    let weights = Mlp::new(model.states(), 127, model.actions(), &d, 9109)?.export()?;
    same("initial", &v["initial"], &weights.data)?;
    let stream = samples(&model, 9109, 16 * 128, cfg.gamma)?;
    let recorded: Vec<(usize, usize, usize, f32, f32)> =
        serde_json::from_value(v["samples"].take())?;
    assert_eq!(stream.samples, recorded);
    let features: Vec<Vec<f32>> = serde_json::from_value(v["features"].take())?;
    let legal: Vec<Vec<usize>> = serde_json::from_value(v["legal"].take())?;
    assert_eq!(stream.states.len(), features.len());
    assert_eq!(stream.states.len(), legal.len());
    for (i, view) in stream.states.iter().enumerate() {
        assert_eq!(view.state, features[i]);
        assert_eq!(view.actions, legal[i]);
    }
    let rates: Vec<f64> = serde_json::from_value(v["rates"].take())?;
    let losses: Vec<[f32; 2]> = serde_json::from_value(v["losses"].take())?;
    assert_eq!(rates.len(), 16);
    assert_eq!(losses.len(), 579);
    let mut agent = Dqn::new(Mlp::from_weights(&weights, &d)?, &d, cfg)?;
    let batches = stream
        .rows
        .chunks_exact(128)
        .map(|rows| agent.prepare_with_rule(&rows.iter().collect::<Vec<_>>(), Argmax))
        .collect::<std::result::Result<Vec<PreparedBatch>, Error>>()?;
    let mut gradient = agent.prepare_cuda_update(&batches[0])?;

    let mut bytes = Vec::with_capacity(580 * 6735 * 4);
    for step in 0..=losses.len() {
        if step > 0 {
            let update = match step {
                1 | 2 => agent.update_prepared(&batches[step - 1])?,
                579 => agent.update_prepared(&batches[0])?,
                _ => {
                    let i = (step - 3) % batches.len();
                    gradient.update(&mut agent, &batches[i], rates[i])?
                }
            };
            assert_eq!(update.step, step as u64);
            assert_eq!(update.synced, step.is_multiple_of(7));
            for value in losses[step - 1] {
                assert_eq!(
                    value.to_bits(),
                    update.loss.to_bits(),
                    "loss at step {step}"
                );
            }
        }
        let data = agent.model().export()?.data;
        assert_eq!(data.len(), 6735);
        assert!(data.iter().all(|x| x.is_finite()));
        match step {
            0 => same("initial", &v["initial"], &data)?,
            2 | 578 | 579 => {
                let (online, target) = match step {
                    2 => ("prefix_online", "prefix_target"),
                    578 => ("online", "target"),
                    _ => ("next_online", "next_target"),
                };
                let frozen = agent.target().export()?.data;
                for arm in 0..2 {
                    same(online, &v[online][arm], &data)?;
                    same(target, &v[target][arm], &frozen)?;
                }
            }
            _ => {}
        }
        bytes.extend(data.into_iter().flat_map(|x| (x as f32).to_le_bytes()));
    }
    assert_eq!(bytes.len(), 580 * 6735 * 4);
    std::fs::write(output, bytes)?;
    println!("MCTS_LIVE_TRACE cliff 580x6735 f32le, 579 losses and 6 snapshots match both arms");
    Ok(())
}
