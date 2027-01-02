use super::*;

#[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
#[path = "average.rs"]
mod average;

#[test]
fn measurements_reject_nonfinite_scores_and_losses_before_serialization() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(measurement(&[1], &[vec![1., f64::from(bad)]], &[]).is_err());
        assert!(measurement(&[1], &[vec![1.]], &[0., bad]).is_err());
    }
}

#[cfg(feature = "cpu")]
#[test]
fn worker_measurements_leave_scoring_to_the_caller() -> Result<()> {
    let data = Problem::new(Spec {
        steps: 2,
        batch: 3,
        hidden: 5,
        ..Spec::default()
    })?;
    let student = Student::new(&data)?;
    let mut run = student.session(&data)?;
    for (request, losses) in [(Request::Infer(2), 0), (Request::Train(2), 2)] {
        let mut row = run(request)?;
        assert!(row.get("quality").is_none());
        for (field, count) in [
            ("times_ns", 2),
            ("losses", losses),
            ("values", data.live.len()),
        ] {
            assert_eq!(
                row.get(field).and_then(Value::as_array).map(Vec::len),
                Some(count)
            );
        }
        let scores = add_quality(&data, &mut row)?;
        let quality = run(Request::Score(scores))?;
        assert_eq!(row.get("quality"), Some(&quality));
    }
    Ok(())
}

#[cfg(all(
    feature = "profile-graph",
    feature = "cube-loss",
    feature = "cube-adam",
    not(feature = "cpu")
))]
#[test]
fn gradient_session_reuses_the_recording_and_restarts_the_learner() -> Result<()> {
    compare_groups(Engine::Gradient)
}

#[cfg(all(
    feature = "profile-rolling",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
#[test]
fn rolling_restarts_and_matches_different_group_widths() -> Result<()> {
    compare_groups(Engine::Rolling)
}

#[cfg(all(
    feature = "profile-graph",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
#[test]
fn completed_graph_scores_match_reimport_without_changing_the_learner() -> Result<()> {
    for (engine, group_steps, defer_losses) in [
        (Engine::Graph, None, false),
        #[cfg(feature = "profile-rolling")]
        (Engine::Rolling, std::num::NonZeroUsize::new(2), false),
        #[cfg(feature = "profile-rolling")]
        (Engine::Rolling, std::num::NonZeroUsize::new(2), true),
    ] {
        let data = Problem::new(Spec {
            engine,
            group_steps,
            defer_losses,
            steps: 6,
            sync: 4,
            batch: 3,
            hidden: 5,
            ..Spec::default()
        })?;
        let student = Student::new(&data)?;
        let observations = data.observations()?;
        let refs = observations.iter().collect::<Vec<_>>();
        let Prepared::Graph(replay) = &student.prepared else {
            return Err("expected a training graph".into());
        };
        let mut graph = replay.borrow_mut();
        assert_eq!(graph.values(&refs), Err(arbolearn_burn::Error::Output));
        for _ in 0..2 {
            graph.fit()?;
            let weights = graph.weights()?;
            let target = graph.target_weights()?;
            let model = Mlp::from_weights(&weights, &student.device)?;
            let agent = Dqn::new(model, &student.device, data.config())?;
            let expected = agent.policy(Rule::Argmax).values(&refs)?;
            assert_eq!(graph.values(&refs)?, expected);
            assert_eq!(graph.weights()?, weights);
            assert_eq!(graph.target_weights()?, target);
        }
    }
    Ok(())
}

#[test]
fn grouped_fit_preserves_the_optimizer_and_target_clock() -> Result<()> {
    #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
    compare_groups(Engine::Schedule)?;
    compare_groups(Engine::Burn)
}

fn compare_groups(engine: Engine) -> Result<()> {
    use std::num::NonZeroUsize;

    let mut reference = None::<Vec<f64>>;
    // Step four copies the target. It ends one two-step group and
    // starts the second three-step group. Two more updates must follow.
    for (boundary, width) in [
        (Boundary::Step, None),
        (Boundary::Fit, None),
        (Boundary::Fit, NonZeroUsize::new(2)),
        (Boundary::Fit, NonZeroUsize::new(3)),
    ] {
        #[cfg(all(feature = "profile-rolling", not(feature = "cpu")))]
        if engine == Engine::Rolling && width.is_none() {
            continue;
        }
        let data = Problem::new(Spec {
            engine,
            boundary,
            group_steps: width,
            steps: 6,
            sync: 4,
            batch: 3,
            hidden: 5,
            ..Spec::default()
        })?;
        let student = Student::new(&data)?;
        #[cfg(all(
            feature = "profile-graph",
            feature = "cube-loss",
            feature = "cube-adam",
            not(feature = "cpu")
        ))]
        if engine == Engine::Gradient && !arbolearn_burn::profile::eager_cuda(&student.device) {
            assert!(student.session(&data).is_err());
            continue;
        }
        let mut run = student.session(&data)?;
        let before = run(Request::Verify)?;
        assert_ne!(before.get("online"), before.get("target"));
        let first = run(Request::Train(1))?;
        let repeated = run(Request::Train(2))?;
        for (row, count) in [(&first, 1), (&repeated, 2)] {
            let times = row
                .get("times_ns")
                .and_then(Value::as_array)
                .ok_or("times")?;
            assert_eq!(times.len(), count);
        }
        for (key, count) in [("losses", data.spec.steps), ("values", data.live.len())] {
            let first = first.get(key).and_then(Value::as_array).ok_or(key)?;
            assert_eq!(first.len(), count);
            assert_eq!(Some(first), repeated.get(key).and_then(Value::as_array));
        }
        assert_eq!(before, run(Request::Verify)?);

        // Compare the complete loss history and both networks across a target copy.
        let mut snapshot = Vec::new();
        for (row, key) in [(&first, "losses"), (&before, "online"), (&before, "target")] {
            snapshot.extend(serde_json::from_value::<Vec<f64>>(
                row.get(key).ok_or(key)?.clone(),
            )?);
        }
        if let Some(expected) = &reference {
            assert_eq!(snapshot.len(), expected.len());
            for (x, y) in snapshot.iter().zip(expected) {
                assert!((x - y).abs() <= 2e-5 * (1. + y.abs()), "{x} vs {y}");
            }
        } else {
            reference = Some(snapshot);
        }
    }
    Ok(())
}

#[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
#[test]
fn fusion_rejects_a_fit_that_would_wait_for_its_own_service() -> Result<()> {
    if !arbolearn_burn::profile::eager_cuda(&default_device()) {
        let data = Problem::new(Spec {
            engine: Engine::Exclusive,
            ..Spec::default()
        })?;
        assert!(matches!(Student::new(&data), Err(e) if e.to_string().contains("eager CUDA")));
    }
    Ok(())
}
