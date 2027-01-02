//! Boundaries are those of the original transitions, before the collector resets a lane.

use super::*;
use arbolearn::rl::{End, Step, Transition};
use arbolearn_device::{DecisionSteps, VectorTargets};

#[test]
fn interleaved_boundaries_keep_final_observations_and_payoff_coordinates() {
    let mut rows = [0usize, 1, 2, 3, 4, 5].map(|i| {
        let r = (i + 1) as f64;
        Transition {
            observation: i % 2,
            action: i % 2,
            info: 0.5,
            next: Step::new(i + 10, GeneralSum([r, r * 2.])),
        }
    });
    rows[0].next.end = End::Truncated;
    rows[2].next.end = End::Terminated; // A stale nonzero discount must not leak into the next episode.
    rows[3].next.end = End::Truncated;
    rows[3].next.discount = 0.;
    rows[5].next.end = End::Terminated;
    let mut queried = vec![];
    let path = DecisionSteps::from_transitions(
        &rows,
        2,
        |_, row| (row.observation, row.action, row.info),
        |row, &obs| {
            queried.push((row, obs));
            Some(GeneralSum([obs as f64, -(obs as f64)]))
        },
    )
    .unwrap();
    assert_eq!(path.shape(), (3, 2, 2));
    assert_eq!(queried, [(0, 10), (4, 14)]);
    let steps = path.as_steps();
    assert_eq!(
        steps.cuts.unwrap(),
        &[true, false, false, false, false, false]
    );
    assert_eq!(steps.discounts, [1., 1., 0., 0., 1., 0.]);
    let labels = VectorTargets {
        actions: 2,
        players: 2,
        policy: vec![1., 0., 0., 1.],
        value: vec![3., 2., -1., 6.],
    };
    let snapshot = labels.decisions().unwrap();
    let expected = [6., -3., 4., 8., 3., 6., 4., 8., 12., 3., 6., 12.];
    assert_eq!(snapshot.returns(steps, 0.5, 1., 4).unwrap(), expected);
    assert_eq!(
        snapshot.vtrace(steps, 1).unwrap().run(0.5, 1.).unwrap(),
        expected
    );
    #[cfg(feature = "cuda")]
    {
        let roots = [0, 1].map(|i| {
            let mut root = arbolearn_device::Root::new(i);
            root.exclude = vec![2];
            root
        });
        let mut trees = model()
            .cuda(0)
            .search_forest(
                &roots,
                Config {
                    budget: 8,
                    max_depth: Some(1),
                    ..Default::default()
                },
            )
            .unwrap();
        let snapshot = trees.decisions(Rule::Visits, Rule::GREEDY).unwrap();
        let recorded = snapshot.record(steps).unwrap();
        assert_eq!(
            recorded
                .read_returns(&snapshot, 0.5, 1.)
                .unwrap()
                .as_slice(),
            expected
        );
    }
}

#[test]
fn missing_prediction_depends_on_the_new_policy() {
    let rows = [Transition {
        observation: (),
        action: (),
        info: (),
        next: Step::new((), 4.),
    }];
    let path = DecisionSteps::from_transitions(&rows, 1, |_, _| (0, 1, 0.5), |_, _| None).unwrap();
    let mut steps = path.as_steps();
    assert!(steps.cuts.is_none() && steps.bootstrap.is_none());
    let labels = |p| VectorTargets {
        actions: 2,
        players: 1,
        policy: vec![1. - p, p],
        value: vec![3.],
    };
    assert_eq!(
        labels(0.)
            .decisions()
            .unwrap()
            .returns(steps, 1., 1., 1)
            .unwrap(),
        [3.]
    );
    let active = labels(1.);
    let target = active.decisions().unwrap();
    assert_eq!(
        target.returns(steps, 1., 1., 1),
        Err(Error::Transition { row: 0 })
    );
    assert_eq!(target.advantage_returns(steps, 0., 1., 1).unwrap(), [1.]);
    steps.bootstrap = Some(&[8.]);
    assert_eq!(target.returns(steps, 0.5, 1., 1).unwrap(), [8.]);
}

#[test]
fn reject_malformed_input_at_the_original_decision() {
    let row = Transition {
        observation: 0,
        action: 0,
        info: 1.,
        next: Step::terminal(0, 0.),
    };
    let pack = |rows: &[Transition<usize, usize, f64, f64>], lanes| {
        DecisionSteps::from_transitions(
            rows,
            lanes,
            |_, r| (r.observation, r.action, r.info),
            |_, _| None,
        )
    };
    for lanes in [0, 2] {
        assert_eq!(
            pack(std::slice::from_ref(&row), lanes).unwrap_err(),
            Error::Dimensions
        );
    }
    assert_eq!(pack(&[], 1).unwrap_err(), Error::Dimensions);
    let reject = |bad| {
        assert_eq!(
            pack(&[row, bad], 1).unwrap_err(),
            Error::Transition { row: 1 }
        )
    };
    for info in [0., -0.5, 1.01, f64::NAN, f64::INFINITY] {
        reject(Transition { info, ..row });
    }
    for discount in [-1., 1.1, f64::NAN] {
        reject(Transition {
            next: Step {
                discount,
                ..row.next
            },
            ..row
        });
    }
    reject(Transition {
        next: Step::terminal(0, f64::INFINITY),
        ..row
    });
    if usize::BITS > 32 {
        reject(Transition {
            action: usize::MAX,
            ..row
        });
        reject(Transition {
            observation: usize::MAX,
            ..row
        });
    }
}
