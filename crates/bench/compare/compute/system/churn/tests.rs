//! Exercise overflow, input changes, and optimizer recovery without measurements.

use super::*;

#[test]
fn independent_restarts_and_guard_failures() -> Result<()> {
    let data = Case {
        task: Task::Lake,
        seed: 7691,
        steps: STEPS,
    }
    .data()?;
    for (slot, &name) in CASES.iter().enumerate() {
        let result = trial(&data, slot, 0, 0)?;
        let paths = result["timings"].as_array().ok_or("missing fits")?;
        assert_eq!(paths.len(), 7);
        let work = |arm: &str| -> Result<&Value> {
            Ok(&paths
                .iter()
                .find(|t| t["arm"] == arm)
                .ok_or("missing arm")?["work"])
        };
        assert_eq!(work("resume")?["restored"], 3);
        assert_eq!(work("cursor")?["probes"], 0);
        match name {
            "small" => assert_eq!(work("guard")?["skips"], STEPS),
            "unique" => {
                assert_eq!(work("guard")?["skips"], STEPS);
                assert_eq!(work("prefix")?["indexed"], STEPS);
            }
            "late" => {
                assert_eq!(work("block")?["last"], 12);
                assert_eq!(work("block")?["indexed"], 0);
                assert_eq!(work("short")?["indexed"], 288);
                assert_eq!(work("guard")?["indexed"], 372);
            }
            "burst" => {
                assert_eq!(work("guard")?["skips"], 0);
                assert_eq!(work("guard")?["misses"], 120);
            }
            "focus" => assert_eq!(work("prefix")?["indexed"], STEPS),
            "switch" => {
                assert!(work("guard")?["skips"].as_u64().is_some_and(|v| v > 0));
                assert!(work("guard")?["indexed"].as_u64().is_some_and(|v| v > 0));
            }
            _ => return Err("unexpected workload".into()),
        }
    }
    Ok(())
}

#[test]
fn invalid_requests_fail() -> Result<()> {
    let data = Case {
        task: Task::Lake,
        seed: 9199,
        steps: 36,
    }
    .data()?;
    let rows = data.rows()?;
    let selected = focus(&data, &rows)?;
    let replay = packed(&data, &selected, "focus")?;
    let plan = replay.decisions()?;
    let model = initial(&data, 0)?;
    for (arm, cuts) in [
        ("guard", &[0][..]),
        ("guard", &[12, 12][..]),
        ("block", &[37][..]),
        ("unknown", &[][..]),
    ] {
        let run = plan.start(&model, DecisionLoss::Huber)?;
        assert!(reuse::train(run, arm, cuts, &mut vec![]).is_err());
    }
    Ok(())
}
