//! Wire format and argument checks for both standalone and paired runs.
use super::{Result, problem::Task};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{self, Write};
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Method {
    Dqn,
    #[default]
    Double,
    Returns,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Engine {
    #[default]
    Burn,
    /// Submit the same Burn updates directly on the CubeCL device runner.
    #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
    Exclusive,
    #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
    Graph,
    #[cfg(all(feature = "profile-rolling", not(feature = "cpu")))]
    Rolling,
    #[cfg(all(
        feature = "profile-graph",
        feature = "cube-loss",
        feature = "cube-adam",
        not(feature = "cpu")
    ))]
    Gradient,
    Schedule,
}

/// Position of the host barrier, independent of optimizer sync.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Boundary {
    #[default]
    Fit,
    Step,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Inference {
    #[default]
    Resident,
    Upload,
    #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
    Reuse,
    #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
    Graph,
    #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
    #[serde(rename = "graph-upload")]
    GraphUpload,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Spec {
    pub(super) task: Task,
    pub(super) engine: Engine,
    pub(super) boundary: Boundary,
    pub(super) inference: Inference,
    pub(super) method: Method,
    pub(super) seed: u64,
    pub(super) batch: usize,
    pub(super) steps: usize,
    /// Keep the learner across groups, returning losses after each group.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) group_steps: Option<NonZeroUsize>,
    /// Replay at `group_steps` intervals but read every loss together at the end.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) defer_losses: bool,
    pub(super) hidden: usize,
    pub(super) gamma: f64,
    pub(super) rate: f64,
    pub(super) sync: u64,
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            task: Task::Lake,
            engine: Engine::Burn,
            boundary: Boundary::Fit,
            inference: Inference::Resident,
            method: Method::Double,
            seed: 41,
            batch: 17,
            steps: 64,
            group_steps: None,
            defer_losses: false,
            hidden: 31,
            gamma: 0.95,
            rate: 0.004,
            sync: 8,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Request {
    Train(usize),
    #[serde(rename = "profile_train")]
    ProfileTrain(usize),
    Verify,
    Infer(usize),
    #[serde(rename = "profile_infer")]
    ProfileInfer(usize),
    Memory,
    #[cfg(target_os = "linux")]
    #[serde(rename = "host_memory")]
    HostMemory,
    Score(Vec<Vec<f64>>),
    Compare(Vec<Vec<f64>>, Vec<Vec<f64>>),
}

pub(super) fn emit(data: &Value) -> Result<()> {
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, data)?;
    writeln!(stdout)?;
    stdout.flush()?;
    Ok(())
}

pub(super) fn arguments(mut args: impl Iterator<Item = String>) -> Result<(Spec, bool)> {
    let spec: Spec = args
        .next()
        .map(|arg| serde_json::from_str(&arg))
        .transpose()?
        .unwrap_or_default();
    let serve = match args.next().as_deref() {
        Some("--serve") => true,
        None => false,
        _ => return Err("expected optional JSON spec followed by --serve".into()),
    };
    if args.next().is_some()
        || spec.batch == 0
        || spec.steps == 0
        || !(0. ..1.).contains(&spec.gamma)
    {
        return Err("use positive steps and batch, with gamma in [0, 1)".into());
    }
    if spec.engine == Engine::Schedule && cfg!(all(feature = "cpu", not(feature = "cpu-fast"))) {
        return Err(
            "a CPU schedule needs cpu-fast. For CUDA disable the default CPU backend".into(),
        );
    }
    let can_pause = spec.engine == Engine::Burn
        || (spec.engine == Engine::Schedule
            && cfg!(all(feature = "mlp-plan", feature = "cpu-fast")));
    #[cfg(all(
        feature = "profile-graph",
        feature = "cube-loss",
        feature = "cube-adam",
        not(feature = "cpu")
    ))]
    let can_pause = can_pause || spec.engine == Engine::Gradient;
    if spec.boundary == Boundary::Step && !can_pause {
        return Err("this engine cannot pause between updates".into());
    }
    #[cfg(all(feature = "profile-rolling", not(feature = "cpu")))]
    let rolling = spec.engine == Engine::Rolling;
    #[cfg(not(all(feature = "profile-rolling", not(feature = "cpu"))))]
    let rolling = false;
    if spec.defer_losses && !rolling {
        return Err("defer_losses requires rolling".into());
    }
    let can_pause = if rolling {
        if spec.group_steps.is_none() {
            return Err("rolling requires an explicit group_steps".into());
        }
        true
    } else {
        can_pause
    };
    if let Some(width) = spec.group_steps
        && (!can_pause || spec.boundary != Boundary::Fit || !spec.steps.is_multiple_of(width.get()))
    {
        return Err("group_steps must divide steps in a fit that can pause".into());
    }
    Ok((spec, serve))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(args: &[&str]) -> Result<(Spec, bool)> {
        arguments(args.iter().copied().map(String::from))
    }

    #[test]
    fn paired_and_standalone_runs_agree_on_the_workload() -> Result<()> {
        let json = r#"{"steps":1,"hidden":5,"batch":3,"method":"dqn"}"#;
        let (pair, server) = options(&[json, "--serve"])?;
        let (single, once) = options(&[json])?;
        assert!(server && !once);
        assert_eq!(serde_json::to_value(pair)?, serde_json::to_value(single)?);
        assert_eq!((single.steps, single.hidden, single.batch), (1, 5, 3));
        assert_eq!(single.method, Method::Dqn);
        assert!(serde_json::to_value(single)?.get("group_steps").is_none());
        assert!(serde_json::to_value(single)?.get("defer_losses").is_none());
        let (groups, _) = options(&[r#"{"steps":35,"group_steps":7}"#])?;
        assert_eq!(groups.group_steps, NonZeroUsize::new(7));
        Ok(())
    }

    #[test]
    fn gradient_boundaries_require_the_replay_backend() -> Result<()> {
        let supported = cfg!(all(
            feature = "profile-graph",
            feature = "cube-loss",
            feature = "cube-adam",
            not(feature = "cpu")
        ));
        for (json, boundary) in [
            (r#"{"engine":"gradient"}"#, Boundary::Fit),
            (r#"{"engine":"gradient","boundary":"fit"}"#, Boundary::Fit),
            (r#"{"engine":"gradient","boundary":"step"}"#, Boundary::Step),
        ] {
            for request in [options(&[json]), options(&[json, "--serve"])] {
                if supported {
                    assert_eq!(request?.0.boundary, boundary);
                } else {
                    assert!(request.is_err(), "{json}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rolling_accepts_only_equal_groups_in_a_fit() {
        let enabled = cfg!(all(feature = "profile-rolling", not(feature = "cpu")));
        let valid = r#"{"engine":"rolling","steps":6,"group_steps":2}"#;
        assert_eq!(options(&[valid]).is_ok(), enabled);
        assert_eq!(options(&[valid, "--serve"]).is_ok(), enabled);
        for width in [2, 6] {
            let spec = serde_json::json!({
                "engine":"rolling","steps":6,"group_steps":width,"defer_losses":true
            });
            let result = options(&[&spec.to_string(), "--serve"]);
            assert_eq!(result.is_ok(), enabled);
            if let Ok((spec, _)) = result {
                assert!(spec.defer_losses);
            }
        }
        for json in [
            r#"{"engine":"rolling"}"#,
            r#"{"engine":"rolling","defer_losses":true}"#,
            r#"{"engine":"burn","defer_losses":true,"group_steps":2}"#,
            r#"{"engine":"rolling","defer_losses":true,"group_steps":1,"boundary":"step"}"#,
            r#"{"engine":"rolling","steps":5,"group_steps":2}"#,
            r#"{"engine":"rolling","group_steps":0}"#,
            r#"{"engine":"rolling","boundary":"step","group_steps":1}"#,
            r#"{"engine":"graph","steps":6,"group_steps":2}"#,
        ] {
            assert!(options(&[json]).is_err(), "{json}");
        }
    }

    #[test]
    fn only_cpu_plans_can_pause_between_updates() {
        let supported = cfg!(all(feature = "mlp-plan", feature = "cpu-fast"));
        for json in [
            r#"{"engine":"schedule","group_steps":2}"#,
            r#"{"engine":"schedule","boundary":"step"}"#,
        ] {
            assert_eq!(options(&[json]).is_ok(), supported);
            assert_eq!(options(&[json, "--serve"]).is_ok(), supported);
        }
    }

    #[test]
    fn reject_unknown_settings_and_mismatched_boundaries() {
        for json in [
            r#"{"batch":0}"#,
            r#"{"steps":0}"#,
            r#"{"group_steps":0}"#,
            r#"{"steps":5,"group_steps":2}"#,
            r#"{"boundary":"step","group_steps":1}"#,
            r#"{"typo":true}"#,
            r#"{"boundary":"invalid","engine":"gradient"}"#,
            r#"{"gamma":1}"#,
        ] {
            assert!(options(&[json]).is_err(), "{json}");
            assert!(options(&[json, "--serve"]).is_err(), "{json}");
        }
        assert!(options(&["{}", "--serve", "other"]).is_err());
    }
}
