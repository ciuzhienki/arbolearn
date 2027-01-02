use super::*;

#[path = "refit_tests/fixture.rs"]
mod fixture;
use fixture::{row, seeded_row};
#[path = "refit_tests/targets.rs"]
mod targets;

#[test]
fn verify_game_labels_and_all_recorded_parameters_before_fitting() -> Result<()> {
    for source in [
        "roots",
        "children",
        "tree",
        "tree_extra",
        "rounds",
        "stratified",
        "siblings",
        "separate",
    ] {
        let data = row(source)?;
        let parse = |row| -> Result<Inputs> { Inputs::parse(serde_json::from_value(row)?) };
        let inputs = parse(data.clone())?;
        if matches!(source, "separate" | "tree_extra") {
            for (key, change) in [
                ("/value_positions", Value::Null),
                ("/source", json!("roots")),
                ("/value_positions/0/values/0/1", json!(1)),
            ] {
                let mut invalid = data.clone();
                *invalid
                    .pointer_mut(key)
                    .ok_or("missing alternate value row")? = change;
                assert!(parse(invalid).is_err(), "{key}");
            }
        }
        let mut output = Measured {
            trainer: "test",
            first: inputs.first.clone(),
            weights: inputs.record.weights.clone(),
            losses: inputs.losses.clone(),
            times: vec![1.],
            preparation: 0.,
            spread: None,
            filter: None,
        };
        output.check_finite()?;
        output.spread = Some(f32::INFINITY);
        assert!(output.check_finite().is_err());
        output.spread = None;
        inputs.compare(&output, Audit::Exact)?;
        *output.losses.first_mut().ok_or("no losses")? = 2.;
        inputs.compare(&output, Audit::Compare)?;
        inputs.compare(&output, Audit::ChangedObjective)?;
        let mut truncated = output.losses.clone();
        truncated.pop();
        std::mem::swap(&mut output.losses, &mut truncated);
        assert!(inputs.compare(&output, Audit::ChangedObjective).is_err());
        output.losses = truncated;
        assert!(
            inputs
                .compare(&output, Audit::Exact)
                .unwrap_err()
                .to_string()
                .contains("losses[0]")
        );
        output.losses.clone_from(&inputs.losses);
        *output.weights.first_mut().ok_or("no weights")? = -0.;
        assert!(inputs.compare(&output, Audit::Exact).is_err());
        for name in [
            "features",
            "value_features",
            "value_labels",
            "weights",
            "first",
            "losses",
            "final",
            "value_batches",
        ] {
            let mut invalid = data.clone();
            let field = invalid
                .get_mut(name)
                .and_then(Value::as_array_mut)
                .ok_or("missing field")?;
            field.pop();
            assert!(parse(invalid).is_err(), "{name}");
        }
        for key in ["/features/0/0", "/value_features/0/1"] {
            for change in [0., 1., 1. + f64::EPSILON, -f64::MIN_POSITIVE] {
                let mut invalid = data.clone();
                let field = invalid.pointer_mut(key).ok_or("missing value")?;
                let same = field.as_f64() == Some(change);
                *field = json!(change);
                assert_eq!(parse(invalid).is_ok(), same, "{key} = {change}");
            }
        }
        for key in [
            "/features/0/0",
            "/value_features/0/0",
            "/value_labels/0",
            "/policy_batches/0/0",
        ] {
            let mut invalid = data.clone();
            *invalid.pointer_mut(key).ok_or("missing value")? = json!(42);
            assert!(parse(invalid).is_err(), "{key}");
        }
    }
    Ok(())
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_owned).collect()
}

const SLOW: Build = Build {
    packed: false,
    cuda: false,
};
const CPU: Build = Build {
    packed: true,
    cuda: false,
};
const CUDA: Build = Build {
    packed: true,
    cuda: true,
};

#[test]
fn loss_curve_is_an_optional_report_for_every_trainer() -> Result<()> {
    for build in [SLOW, CPU, CUDA] {
        assert!(!Options::parse(&args("record"), build)?.curve);
        assert!(Options::parse(&args("record --loss-curve --require-exact"), build)?.curve);
        assert!(Options::parse(&args("record --loss-curve --loss-curve"), build).is_err());
    }
    Ok(())
}

#[test]
fn follow_the_recorded_trainer_unless_overridden() -> Result<()> {
    let burn = json!({"trainer":"Burn","math":null});
    let cpu = json!({"trainer":"Winograd","math":null});
    let tf32 = json!({"trainer":"cuDNN","math":"tf32"});
    for (options, row, build, fast, math) in [
        ("x", &burn, CUDA, false, None),
        ("x", &burn, CPU, false, None),
        ("x", &cpu, CPU, true, None),
        ("x", &cpu, CUDA, true, Some("fma")),
        ("x", &tf32, CUDA, true, Some("tf32")),
        ("x", &tf32, CPU, true, None),
        ("x", &tf32, SLOW, false, None),
        ("x --backend burn", &tf32, CUDA, false, None),
        ("x --tie-square", &burn, CPU, true, None),
        ("x --tie-square", &burn, CUDA, true, Some("fma")),
        ("x --backend packed", &tf32, CUDA, true, Some("tf32")),
        ("x --backend packed", &burn, CUDA, true, Some("fma")),
        ("x --math fma-auto", &tf32, CUDA, true, Some("fma-auto")),
        ("x --math fma-auto", &burn, CUDA, true, Some("fma-auto")),
    ] {
        let list = args(options);
        let opts = Options::parse(&list, build)?;
        let plan = opts.plan(row, build)?;
        assert_eq!((plan.fast, plan.math), (fast, math), "{options} {row}");
    }
    for &mode in fit::MATH {
        let row = json!({"trainer":"cuDNN","math":mode});
        let list = args("x");
        let opts = Options::parse(&list, CUDA)?;
        let plan = opts.plan(&row, CUDA)?;
        assert_eq!(plan.math, Some(mode));
    }
    Ok(())
}

#[test]
fn older_records_use_burn_and_bad_metadata_is_rejected() -> Result<()> {
    let list = args("x");
    let opts = Options::parse(&list, CUDA)?;
    let old = json!({});
    for build in [SLOW, CPU, CUDA] {
        let plan = opts.plan(&old, build)?;
        assert_eq!((plan.fast, plan.math), (false, None));
    }
    let old_cuda = json!({"trainer":"cuDNN"});
    assert_eq!(opts.plan(&old_cuda, CUDA)?.math, Some("fma"));
    let row = json!({"trainer":"cuDNN","math":"winograd-rows","filter_gradient":"rows"});
    assert_eq!(opts.plan(&row, CUDA)?.math, Some("winograd-rows"));
    let tiles = json!({"trainer":"cuDNN","math":"winograd-tiles","filter_gradient":"rows"});
    assert_eq!(opts.plan(&tiles, CUDA)?.math, Some("winograd-tiles"));
    let row = json!({"trainer":"cuDNN","math":"fma-board","filter_gradient":"tiled"});
    assert_eq!(opts.plan(&row, CUDA)?.math, Some("fma-board"));
    for invalid in [
        json!({"trainer":null}),
        json!({"trainer":"other","math":"tf32"}),
        json!({"trainer":3,"math":[]}),
        json!({"trainer":"Burn","math":"tf32"}),
        json!({"trainer":"cuDNN","math":"other"}),
        json!({"trainer":"cuDNN","math":"tf32","filter_gradient":"tiled"}),
        json!({"trainer":"cuDNN","math":"winograd","filter_gradient":"rows"}),
        json!({"trainer":"cuDNN","math":"winograd-rows","filter_gradient":"cuDNN"}),
        json!({"trainer":"cuDNN","math":"winograd-tiles","filter_gradient":"cuDNN"}),
        json!({"trainer":"cuDNN","math":"fma-board","filter_gradient":"cuDNN"}),
        json!({"trainer":"Winograd","filter_gradient":"cuDNN"}),
    ] {
        assert!(opts.plan(&invalid, CUDA).is_err());
    }
    Ok(())
}

#[test]
fn validate_backend_options_before_loading_the_corpus() -> Result<()> {
    for bad in [
        "",
        "a --backend bad",
        "a --tie-square --require-exact",
        "a --tie-square --tie-square",
        "a --backend burn --tie-square",
        "a --math typo",
        "a --repeat 0",
        "a --warmup 0",
        "a --warmup 1 --warmup 3",
        "a --warmup 2 --require-exact",
        "a --peak-rate 0.002 --peak-rate 0.002",
        "a --peak-rate 0.001 --backend burn",
        "a --peak-rate 1e40",
        "a --peak-rate NaN",
        "a --target-epsilon -0.1",
        "a --target-epsilon 1.1",
        "a --target-epsilon NaN",
        "a --root-value-target policy --require-exact",
        "a --root-value-weight 0.25 --root-value-target invalid",
        "a --root-value-weight 0.25 --root-value-target uniform --root-value-target policy",
        "a --root-value-weight 0",
        "a --root-value-weight -0.2",
        "a --root-value-weight 1",
        "a --root-value-weight NaN",
        "a --root-value-weight 0.4 --require-exact",
        "a --root-value-weight 0.4 --root-value-weight 0.5",
        "a --target-temperature 0",
        "a --target-temperature inf",
        "a --target-temperature 2 --target-epsilon 0.1",
        "a --target-epsilon 0.1 --require-exact",
        "a --peak-rate 1e-45 --warmup 4",
        "a --cosine 2 0.001 --peak-rate 0.0005",
        "a --cosine 4",
        "a --cosine 1 0.001",
        "a --cosine 0 0.0001",
        "a --cosine 2 0.002",
        "a --cosine 2 -0.1",
        "a --cosine 2 1e-80",
        "a --cosine 2 NaN",
        "a --cosine 2 0.001 --cosine 3 0.001",
        "a --cosine 2 0.001 --require-exact",
        "a --backend burn --cosine 2 0.001",
        "a --average 0 1",
        "a --average 4 0",
        "a --average 4",
        "a --average 2 1 --backend burn",
        "a --require-exact --average 2 1",
        "a --value-symmetry 0.5",
        "a --value-symmetry 1.1 1",
        "a --value-symmetry 0.5 -1",
        "a --value-symmetry NaN 1",
        "a --value-symmetry 0.5 1 --value-symmetry 0.5 1",
        "a --value-symmetry 0.5 1 --require-exact",
        "a --backend burn --value-symmetry 0.5 1",
        "a --policy-locality 1 2",
        "a --policy-locality -1 2 1",
        "a --policy-locality 1 -1 1",
        "a --policy-locality 1 2 NaN",
        "a --policy-locality 1 2 1 --policy-locality 1 2 1",
        "a --policy-locality 0 2 1 --require-exact",
        "a --backend burn --policy-locality 1 2 1",
        "a --policy-decay -1",
        "a --policy-decay NaN",
        "a --policy-decay inf",
        "a --policy-decay 1e-120",
        "a --policy-decay 2 --peak-rate 0.51",
        "a --policy-decay 0 --policy-decay 1",
        "a --policy-decay 1 --require-exact",
        "a --backend burn --policy-decay 1",
        "a --average 1 1 --average 2 2",
        "a --backend",
        "a --backend burn --math fma",
        "a --repeat 1 --repeat 2",
        "a --require-exact --require-exact",
        "a --extra 1",
    ] {
        for build in [SLOW, CPU, CUDA] {
            assert!(Options::parse(&args(bad), build).is_err(), "{bad}");
        }
    }
    for build in [SLOW, CPU] {
        assert!(Options::parse(&args("a --math fma"), build).is_err());
    }
    assert!(Options::parse(&args("x --backend packed"), SLOW).is_err());
    let averaged =
        args("a --average 3 5 --repeat 2 --policy-locality 1 2 0.9 --value-symmetry 0.25 0.875");
    assert!(Options::parse(&averaged, SLOW).is_err());
    for build in [CPU, CUDA] {
        let plan = Options::parse(&averaged, build)?.plan(&json!({}), build)?;
        assert!(plan.fast);
        assert_eq!(plan.adjustment.average, Some((3, 5)));
        assert_eq!(
            plan.adjustment.heads.symmetry,
            Some(arbolearn_burn::ValueSymmetry::new(0.25, 0.875)?)
        );
        assert_eq!(
            plan.adjustment.heads.locality,
            Some(arbolearn_burn::PolicyLocality::new(1, 2., 0.9)?)
        );
    }
    let combined =
        args("a --cosine 9 0.0012 --average 2 1 --warmup 15 --peak-rate 0.002 --policy-decay 1");
    let changes = Options::parse(&combined, CPU)?.adjustment;
    assert_eq!(changes.policy_decay, Some(1.));
    assert_eq!(changes.peak, Some(0.002));
    assert_eq!(changes.warmup, Some(15));
    assert_eq!(changes.cosine, Some((9, 0.0012)));
    let scheduled = args("a --cosine 12 0.0001 --average 2 1");
    assert!(Options::parse(&scheduled, SLOW).is_err());
    for build in [CPU, CUDA] {
        let plan = Options::parse(&scheduled, build)?.plan(&json!({}), build)?;
        assert!(plan.fast);
        assert_eq!(plan.adjustment.cosine, Some((12, 0.0001)));
        assert_eq!(plan.adjustment.average, Some((2, 1)));
    }
    let valid = args("x --require-exact --repeat 2 --backend burn");
    let options = Options::parse(&valid, BUILD)?;
    assert_eq!(options.repeats, 2);
    assert!(options.exact);
    assert_eq!(options.packed, Some(false));
    Ok(())
}

#[test]
fn symmetry_replays_the_schedule_and_the_current_policy_targets() -> Result<()> {
    for source in ["roots", "children", "tree", "separate"] {
        let mut data = row(source)?;
        let parse =
            |data: Value| -> Result<Inputs> { Inputs::parse(serde_json::from_value(data)?) };
        assert!(parse(data.clone())?.schedule.augment.name().is_none());
        for mode in ["d4", "d4-cycle", "d4-balanced", "d4-alternate"] {
            data["augmentation"] = json!(mode);
            let Inputs {
                schedule, record, ..
            } = parse(data.clone())?;
            assert_eq!(schedule.augment.name(), Some(mode));
            let view = |indices: &[[usize; BATCH]], i: usize, j: usize| {
                if mode == "d4" {
                    return symmetry::Symmetry::at(i, j);
                }
                if mode == "d4-balanced" {
                    let codes = arbolearn::rl::training::balanced_views(indices, 8).unwrap();
                    return symmetry::Symmetry::at(0, codes[i][j]);
                }
                // Include the occurrence being checked. After popping
                // the first encounter, the count gives its zero-based rank.
                let id = indices[i][j];
                let mut seen = indices
                    .iter()
                    .flatten()
                    .take(i * BATCH + j + 1)
                    .enumerate()
                    .filter_map(|(p, &other)| (other == id).then_some(p));
                let first = seen.next().unwrap();
                let rank = seen.count();
                if mode == "d4-alternate" {
                    return symmetry::Symmetry::at(
                        0,
                        if rank.is_multiple_of(2) {
                            0
                        } else {
                            1 + (first / BATCH + first % BATCH + 3 * (rank / 2)) % 7
                        },
                    );
                }
                symmetry::Symmetry::at(first / BATCH, first % BATCH + 3 * rank)
            };
            if mode != "d4" {
                assert!(schedule.augment.maps(schedule.policy.len()).is_err());
            }
            let cases = &record.training;
            for i in 0..schedule.policy.len() {
                let original = schedule.labels(cases, i)?;
                schedule.with_labels(cases, i, |batch| {
                    assert_eq!(batch.policy.len(), BATCH);
                    for (j, ((obs, y), (base, info))) in
                        batch.policy.iter().zip(&original.policy).enumerate()
                    {
                        let map = view(&schedule.policy, i, j);
                        assert_eq!(obs.state, map.apply(base.state));
                        assert_eq!(y.value, info.value);
                        assert_eq!(y.policy.len(), info.policy.len());
                        for (&(a, p), &(b, q)) in y.policy.iter().zip(&info.policy) {
                            assert!(obs.actions.contains(&a));
                            assert_eq!((a, p), (map.action(b), q));
                        }
                    }
                    assert_eq!(batch.values.is_none(), source == "roots");
                    if let (Some(actual), Some(original)) = (batch.values, &original.values) {
                        assert_eq!(actual.len(), BATCH);
                        for (j, ((state, value), &(base, expected))) in
                            actual.into_iter().zip(original).enumerate()
                        {
                            assert_eq!(*state, view(&schedule.value, i, j).apply(*base));
                            assert_eq!(value, expected);
                        }
                    }
                    Ok(())
                })?;
            }
        }
        for bad in [Value::Null, json!(""), json!(true), json!("d8")] {
            data["augmentation"] = bad;
            assert!(parse(data.clone()).is_err());
        }
    }
    Ok(())
}

#[test]
fn replay_regenerates_both_shuffles_before_accepting_the_record() -> Result<()> {
    let data = seeded_row("tree_extra", Some(u64::MAX))?;
    let parse = |row| -> Result<Inputs> { Inputs::parse(serde_json::from_value(row)?) };
    parse(data.clone())?;
    for seed in [json!(null), json!(1), json!(true), json!(1.5), json!(-1)] {
        let mut corrupt = data.clone();
        corrupt["shuffle_seed"] = seed;
        assert!(parse(corrupt).is_err());
    }
    let mut missing = data;
    missing
        .as_object_mut()
        .ok_or("expected a training record")?
        .remove("shuffle_seed");
    assert!(parse(missing).is_err());
    Ok(())
}

#[test]
fn report_the_last_complete_batches_in_double_precision() {
    let losses = [4., 3., 2., 1.];
    assert_eq!(loss_window(&[], BATCH), None);
    assert_eq!(loss_window(&losses, BATCH - 1), None);
    assert_eq!(loss_window(&losses, BATCH * 3 - 1), Some((2, 1.5)));
    assert_eq!(loss_window(&losses, BATCH * 8), Some((4, 2.5)));
    let big = f32::MAX;
    assert_eq!(
        loss_window(&[big, big], BATCH * 2),
        Some((2, f64::from(big)))
    );
}

#[test]
fn policy_training_can_smooth_without_relabelling_values_or_evaluation() -> Result<()> {
    let mut inputs = Inputs::parse(serde_json::from_value(row("children")?)?)?;
    let snapshot = |cases: &[Case]| {
        cases
            .iter()
            .map(|c| c.target.info.clone())
            .collect::<Vec<_>>()
    };
    let train = snapshot(&inputs.record.training);
    let entropy = inputs.policy_entropy(1)?;
    assert!(inputs.policy_entropy(0).is_err());
    let held = snapshot(&inputs.record.test);
    for (flag, rule) in [
        ("epsilon", Rule::EpsilonGreedy(0.3)),
        ("temperature", Rule::Boltzmann(0.3)),
    ] {
        assert_eq!(
            Options::parse(&args(&format!("a --target-{flag} 0.3")), SLOW)?
                .objective
                .policy,
            Some(rule.into())
        );
        inputs.policy_targets(rule.into())?;
        assert!(inputs.policy_entropy(1)? > entropy);
        for (c, hard) in inputs.record.training.iter().zip(&train) {
            let y = &c.target.info;
            assert_eq!(y.value, hard.value);
            assert_eq!(y.policy.len(), c.outcomes.len());
            assert_eq!(y.policy, Case::policy_for(&c.outcomes, rule)?);
            assert!(y.policy.len() > hard.policy.len());
        }
        assert_eq!(held, snapshot(&inputs.record.test));
    }
    inputs.policy_targets(Rule::GREEDY.into())?;
    assert_eq!(train, snapshot(&inputs.record.training));
    Ok(())
}
