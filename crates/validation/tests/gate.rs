use arbolearn::rl::{Decision, PairError, Report, Simulator, Step, evaluate};
use arbolearn::rng::Rng;
use arbolearn_validation::{ConfigError, Error, PairedGate};
use std::convert::Infallible;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn score(reward: f64, seed: u64, n: usize, steps: usize) -> Result<Report, String> {
    let env = Simulator::new(
        |_| Ok::<_, Infallible>(()),
        move |_, _: &(), _| Ok(Step::terminal((), reward)),
    );
    let mut policy = |_: &(), _: &mut Rng| Ok::<_, Infallible>(Decision::new(()));
    evaluate(env, &mut policy, seed, n, steps).map_err(|e| e.to_string())
}

#[test]
fn promotion_requires_evidence_against_the_actual_incumbent() -> TestResult {
    let gate = PairedGate::new(-1.0..=1.0, 0.05)?;
    let mut calls = 0;
    let result = gate.select([-1., 0., -0.2, 0.001, 0.9, 0.9], |&r| {
        calls += 1;
        score(r, 2, 128, 3)
    })?;
    assert_eq!(calls, 6);
    assert_eq!(result.selection.choice, 0.9);
    assert_eq!(result.selection.index, 4);
    assert_eq!(result.selection.report.mean_reward(), 0.9);
    assert_eq!(result.selection.means.len(), 6);
    let path: Vec<_> = result
        .challenges
        .iter()
        .map(|c| (c.index, c.incumbent, c.accepted()))
        .collect();
    assert_eq!(
        path,
        [
            (1, 0, true),
            (2, 1, false),
            (3, 1, false),
            (4, 1, true),
            (5, 4, false)
        ]
    );
    for c in result.challenges {
        assert!((c.log_threshold - (15_f64 / 0.05).ln()).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn weak_gains_small_samples_and_ties_keep_the_cheaper_option() -> TestResult {
    let gate = PairedGate::new(0.0..=10., 0.05)?;
    let run = |g: PairedGate, n| g.select([0., 1., 1.], |&r| score(r, 0, n, 1));
    assert_eq!(run(gate, 1)?.selection.index, 0);
    assert_eq!(run(gate, 200)?.selection.index, 1);
    assert_eq!(run(gate.with_margin(1.)?, 200)?.selection.index, 0);
    let singleton = gate.select([String::from("only")], |_| score(1., 0, 2, 1))?;
    assert_eq!(singleton.selection.choice, "only");
    assert!(singleton.challenges.is_empty());
    Ok(())
}

#[test]
fn bad_data_rejects_the_whole_selection() -> TestResult {
    let gate = PairedGate::new(0.0..=1.0, 0.05)?;
    let run = |rows: Vec<(f64, u64, usize, usize)>| {
        gate.select(rows, |&(r, seed, n, t)| score(r, seed, n, t))
    };
    let a = (0., 1, 32, 2);
    for (row, error) in [
        ((0., 2, 32, 2), PairError::Seed),
        ((0., 1, 32, 3), PairError::TimeLimit),
        ((0., 1, 31, 2), PairError::EpisodeCount),
    ] {
        assert_eq!(
            run(vec![a, row]),
            Err(Error::Incompatible { index: 1, error })
        );
    }
    assert_eq!(run(vec![]), Err(Error::Empty));
    assert_eq!(
        run(vec![(-1., 1, 32, 2)]),
        Err(Error::OutOfRange {
            index: 0,
            episode: 0
        })
    );
    assert_eq!(
        run(vec![a, (1., 1, 32, 2), (2., 1, 32, 2)]),
        Err(Error::OutOfRange {
            index: 2,
            episode: 0
        })
    );
    assert!(matches!(
        run(vec![a, (1., 1, 0, 2)]),
        Err(Error::Evaluation { index: 1, .. })
    ));
    Ok(())
}

#[test]
fn invalid_protocols_fail_before_evaluation() -> TestResult {
    for range in [
        0.0..=0.,
        f64::NAN..=3.,
        -f64::MAX..=f64::MAX,
        1.0..=f64::INFINITY,
    ] {
        assert_eq!(PairedGate::new(range, 0.1), Err(ConfigError::Bounds));
    }
    let gate = PairedGate::new(0.0..=1., 0.05)?;
    for x in [0., 1., -1., f64::NAN, f64::INFINITY] {
        assert_eq!(PairedGate::new(0.0..=1., x), Err(ConfigError::Risk));
        if x != 0. {
            assert_eq!(gate.with_margin(x), Err(ConfigError::Margin));
        }
    }
    Ok(())
}
