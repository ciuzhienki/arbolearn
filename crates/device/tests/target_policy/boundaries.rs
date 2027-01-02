//! Re-evaluate final observations as well as current decisions when changing the target policy.

use super::*;
use arbolearn::rl::{
    End, Step, Transition,
    returns::{TraceConfig, reanalyze_vtrace},
};
use arbolearn_device::{DecisionSteps, Root, VTraceSteps, VectorTargets};

#[test]
fn refresh_intermediate_and_final_observations_with_the_current_policy() {
    let roots = [0, 1].map(|id| {
        let mut root = Root::new(id);
        root.exclude = vec![2];
        root
    });
    let table = model();
    let config = Config {
        budget: 16,
        max_depth: Some(1),
        ..Default::default()
    };
    let mut forest = table.search_forest(&roots, config, 2).unwrap();
    let at = |id| Discrete::new(id, [0, 1]);
    let rows = [
        Transition {
            observation: at(0),
            action: 0,
            info: 0.5,
            next: Step {
                end: End::Truncated,
                ..Step::new(at(1), GeneralSum([1., 2.]))
            },
        },
        Transition {
            observation: at(1),
            action: 1,
            info: 0.5,
            next: Step::new(at(0), GeneralSum([2., -1.])),
        },
        Transition {
            observation: at(0),
            action: 0,
            info: 0.5,
            next: Step::new(at(0), GeneralSum([5., 6.])),
        },
    ];
    let mut queried = vec![];
    let path = DecisionSteps::from_indexed_transitions(
        &rows,
        1,
        |_, row| (row.observation.state, row.action, row.info),
        |row, obs| {
            queried.push(row);
            Some(obs.state)
        },
    )
    .unwrap();
    assert_eq!(queried, [0, 2]);
    let steps = path.as_steps();
    assert!(steps.bootstrap.is_none());
    assert_eq!(steps.bootstrap_roots.unwrap(), [1, u32::MAX, 0]);
    #[cfg(feature = "cuda")]
    let mut gpu = table.cuda(0).search_forest(&roots, config).unwrap();
    #[cfg(feature = "cuda")]
    let saved = gpu
        .decisions(Rule::Visits, Rule::GREEDY)
        .unwrap()
        .record(steps)
        .unwrap();
    let trace = TraceConfig {
        gamma: 0.5,
        lambda: 0.5,
        ..Default::default()
    };
    for (rule, first) in [
        (Rule::GREEDY, [0.5, 5.]),
        (Rule::EpsilonGreedy(1.), [1.5, 4.]),
    ] {
        let batch = forest.decisions(Rule::Visits, rule).unwrap();
        let mut policy = batch.labels().freeze::<GeneralSum<2>>().unwrap();
        let reference = reanalyze_vtrace(&rows, &mut policy, trace, |&p| p).unwrap();
        let expected: Vec<_> = reference.iter().flat_map(|r| r.target.0).collect();
        let centered: Vec<_> = reference.iter().flat_map(|r| r.advantage.0).collect();
        assert_eq!(expected[..2], first);
        assert_eq!(batch.returns(steps, 0.5, 0.5, 2).unwrap(), expected);
        assert_eq!(
            batch.advantage_returns(steps, 0.5, 0.5, 2).unwrap(),
            centered
        );
        assert_eq!(
            batch.vtrace(steps, 2).unwrap().run(0.5, 0.5).unwrap(),
            expected
        );
        assert_eq!(
            batch
                .advantages(steps, 0.5, 2)
                .unwrap()
                .run(1., 0.5)
                .unwrap(),
            centered
        );
        #[cfg(feature = "cuda")]
        {
            let labels = gpu.decisions(Rule::Visits, rule).unwrap();
            assert_eq!(
                saved.read_returns(&labels, 0.5, 0.5).unwrap().as_slice(),
                expected
            );
            assert_eq!(
                saved.read_advantages(&labels, 0.5, 0.5).unwrap().as_slice(),
                centered
            );
        }
    }
}

#[test]
fn frozen_and_packed_replay_distinguish_masked_actions_from_legal_zero_mass()
-> Result<(), Box<dyn std::error::Error>> {
    use arbolearn::rl::{control, returns::TraceError};
    use arbolearn::root::{PolicyCost, PriorValue};
    use arbolearn_device::DecisionBatch;

    let scores = [2., 1., f64::NAN, f64::NAN, 5., 7.];
    let mask = [true, true, false, false, true, true];
    let batch = DecisionBatch::from_owned_scores(
        3,
        scores.to_vec(),
        None,
        Some(mask.to_vec()),
        Rule::GREEDY,
        1,
    )?;
    let charge = |amount| PolicyCost::from_units(0, PriorValue::Soft, amount, false);
    let priced = batch
        .clone()
        .with_costs(vec![charge(0.5)?, charge(0.25)?])?;
    // The same physical slot is selected in one row and masked in the other.
    // Slot one is eligible in both rows but has no target mass.
    let rows = [(1, 2), (0, 1), (1, 1), (0, 0)].map(|(state, action)| Transition {
        observation: Discrete::new(state, [2, 1, 0]),
        action,
        info: (),
        next: Step::terminal(Discrete::new(2, []), 8.),
    });
    let mut invalid = rows.clone();
    invalid[1].action = 2;
    let pack = |rows: &[Transition<Discrete<usize, usize>, usize>]| {
        DecisionSteps::from_transitions(
            rows,
            1,
            |_, row| (row.observation.state, row.action, 1.),
            |_, _| None,
        )
    };
    let good = pack(&rows)?;
    let bad = pack(&invalid)?;
    for (snapshot, expected) in [(&batch, [8., 2., 7., 8.]), (&priced, [7.75, 2., 7., 7.5])] {
        let mut policy = snapshot.freeze::<f64>()?;
        let cfg = TraceConfig::default();
        let typed = reanalyze_vtrace(&rows, &mut policy, cfg, |()| 1.)?;
        assert!(typed.iter().map(|x| x.target).eq(expected));
        assert_eq!(good.returns(snapshot, 1., 1., 1)?, expected);
        assert_eq!(
            reanalyze_vtrace(&invalid, &mut policy, cfg, |()| 1.),
            Err(TraceError::Prediction(control::Error::IllegalAction))
        );
        assert_eq!(
            bad.returns(snapshot, 1., 1., 1),
            Err(Error::Transition { row: 1 })
        );
    }
    // A bare label matrix has no eligibility information.
    let mut labels = batch.labels().freeze::<f64>()?;
    let values = reanalyze_vtrace(&invalid, &mut labels, TraceConfig::default(), |()| 1.)?;
    assert_eq!(values[1].target, 2.);
    #[cfg(feature = "cuda")]
    {
        let mut roots =
            arbolearn_device::cuda::CudaRootBatch::from_scores(3, &scores, None, Some(&mask), 0)?;
        let resident = roots.prepare(Rule::GREEDY)?;
        assert_eq!(
            resident.vtrace(good.as_steps())?.run(1., 1.)?,
            [8., 2., 7., 8.]
        );
        assert!(matches!(
            resident.vtrace(bad.as_steps()),
            Err(Error::Transition { row: 1 })
        ));
    }
    Ok(())
}

#[test]
fn only_live_final_predictions_require_valid_indices() {
    let steps = VTraceSteps {
        lanes: 2,
        rewards: &[1., 2., 3., 4.],
        discounts: &[0., 1., 1., 1.],
        roots: Some(&[0; 4]),
        actions: &[0, 0, 1, 0],
        behavior: &[0.5; 4],
        cuts: None,
        bootstrap: None,
        bootstrap_roots: Some(&[99, 99, 99, 1]),
    };
    let scores = [2., 0., 8., 4.];
    let compute = |path: VTraceSteps<'_>, rule| {
        path.from_scores(2, &scores, None, None, rule, 2)?
            .run(1., 1.)
    };
    let expected = [1., 14., 2., 12.];
    assert_eq!(compute(steps, Rule::GREEDY).unwrap(), expected);
    let bad = Error::Transition { row: 2 };
    assert_eq!(compute(steps, Rule::Visits), Err(bad.clone()));
    let inactive = steps
        .advantages_from_scores(2, &scores, None, None, Rule::Visits, 0., 2)
        .unwrap()
        .run(1., 1.)
        .unwrap();
    assert_eq!(inactive, [0., 1., 2., 3.]);
    for malformed in [
        VTraceSteps {
            bootstrap_roots: Some(&[1]),
            ..steps
        },
        VTraceSteps {
            bootstrap: Some(&[1.; 4]),
            ..steps
        },
    ] {
        assert_eq!(compute(malformed, Rule::GREEDY), Err(Error::Dimensions));
    }
    #[cfg(feature = "cuda")]
    {
        use arbolearn_device::cuda::CudaRootBatch;
        let mut roots = CudaRootBatch::from_scores(2, &scores, None, None, 0).unwrap();
        let recording = roots.record(steps).unwrap();
        assert_eq!(
            recording
                .vtrace_from_scores(&mut roots, Rule::GREEDY)
                .unwrap()
                .run(1., 1.)
                .unwrap(),
            expected
        );
        assert!(matches!(
            recording.vtrace_from_scores(&mut roots, Rule::Visits),
            Err(Error::Transition { row: 2 })
        ));
        assert_eq!(
            recording
                .advantages_from_scores(&mut roots, Rule::Visits, 0.)
                .unwrap()
                .run(1., 1.)
                .unwrap(),
            inactive
        );
    }
}

#[test]
fn a_boundary_row_selects_all_three_coordinates_even_in_the_scalar_fallback() {
    let snapshot = VectorTargets {
        players: 3,
        actions: 1,
        policy: vec![1., 1.],
        value: vec![1., 2., 3., 6., 8., 10.],
    };
    let batch = snapshot.decisions().unwrap();
    let path = VTraceSteps {
        lanes: 1,
        rewards: &[3., 4., 5.],
        discounts: &[0.5],
        actions: &[0],
        behavior: &[1.],
        roots: Some(&[0]),
        cuts: None,
        bootstrap: None,
        bootstrap_roots: Some(&[1]),
    };
    assert_eq!(batch.returns(path, 1., 1., 1).unwrap(), [6., 8., 10.]);
    assert_eq!(
        batch.advantage_returns(path, 1., 1., 1).unwrap(),
        [5., 6., 7.]
    );
    let bad = VTraceSteps {
        bootstrap_roots: Some(&[2]),
        ..path
    };
    assert_eq!(
        batch.returns(bad, 1., 1., 2),
        Err(Error::Transition { row: 0 })
    );
}
