use super::*;

pub(super) fn row(source: &str) -> Result<Value> {
    seeded_row(source, None)
}

pub(super) fn seeded_row(source: &str, shuffle_seed: Option<u64>) -> Result<Value> {
    let cases = dataset(39, 2718)?;
    let mut schedule = Schedule::shuffled(
        &cases[..37],
        &cases[37..],
        3,
        match source {
            "separate" => "roots",
            "tree_extra" => "tree",
            _ => source,
        },
        shuffle_seed,
    )?;
    if matches!(source, "separate" | "tree_extra") {
        let extra = dataset(37, 7071)?
            .into_iter()
            .map(|c| History {
                moves: c.history,
                values: c.outcomes.into_iter().map(|(a, _)| (a, -1)).collect(),
            })
            .collect();
        schedule.use_value_roots(ValueRoots::new(extra, &cases[..37], &cases[37..])?)?;
    }
    let config = config(2, 0);
    let weights = vec![0.; config.parameters()?];
    let positions = cases
        .iter()
        .map(|c| json!({"moves":c.history,"values":c.outcomes}))
        .collect::<Vec<_>>();
    let features = cases
        .iter()
        .map(|c| Planes.features(&c.root.state))
        .collect::<Vec<_>>();
    let examples = schedule
        .examples
        .iter()
        .map(|(s, _)| Planes.features(s))
        .collect::<Vec<_>>();
    let values = schedule
        .examples
        .iter()
        .map(|(s, v)| v.of(s.to_move()))
        .collect::<Vec<_>>();
    let mut expected = json!({
        "init_seed":SEED,"width":config.width,"blocks":config.blocks,"holdout":2,"positions":positions,
        "policy_batches":schedule.policy,"value_batches":schedule.value,"features":features,
        "source":source,"rate":RATE,"epsilon":1e-5,"value_labels":values,"value_features":examples,
        "weights":weights,"first":weights,"final":weights,"losses":vec![1.;schedule.policy.len()],
        "trainer":"Burn","math":null,"filter_gradient":null,"ms":[1.],
        "preparation_ms":0.,"repeat_weights_max_spread":null,
    });
    if let Some(extra) = &schedule.value_positions {
        expected["value_positions"] = json!(extra);
        expected["source"] = json!(schedule.source());
    }
    if matches!(source, "rounds" | "stratified" | "siblings") {
        expected["source"] = json!("children");
        expected["value_order"] = json!(source);
    }
    if let Some(seed) = shuffle_seed {
        expected["shuffle_seed"] = json!(seed);
    }
    let record = export::Record {
        init_seed: SEED,
        fit: fit::Fit {
            config,
            weights: &weights,
            schedule: &schedule,
            cases: &cases,
        },
        run: Measured {
            trainer: "Burn",
            first: weights.clone(),
            weights: weights.clone(),
            losses: vec![1.; schedule.policy.len()],
            times: vec![1.],
            preparation: 0.,
            spread: None,
            filter: None,
        },
        holdout: 2,
        math: "fma",
    };
    let actual = serde_json::to_value(&record)?;
    assert_eq!(actual, expected);
    Ok(actual)
}
