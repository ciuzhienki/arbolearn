//! Compare policies from a distribution of starting states.
use super::*;

#[test]
fn start_values_divide_only_after_opposing_returns_cancel() {
    let offset = 2_f64.powi(-36);
    let unit = f64::EPSILON;
    for (starts, rewards, expected) in [
        ([0.625, 0.125, 0.25 + unit], [-1., 5.], 0.),
        // Dividing the smallest probability first leaves it unchanged
        // while the other weight shrinks, reversing the sign.
        (
            [f64::from_bits(1), 0.5, 0.5 + offset],
            [2_f64.powi(1022), -2. * unit * (1. + offset / 2.)],
            -unit * (offset / 2.) / (1. + offset),
        ),
    ] {
        let task = Mdp::new(
            0,
            vec![
                vec![vec![Branch::new(1., 2, rewards[0])]],
                vec![vec![Branch::new(1., 2, rewards[1])]],
                vec![vec![]],
            ],
        )
        .unwrap();
        let policy = [Some(0), Some(0), None];
        let report = task
            .compare_policies_from(&starts, &policy, &policy, 1., 1)
            .unwrap();
        assert_eq!(report.baseline, expected);
        assert_eq!(report.candidate, expected);
    }
}

#[test]
fn a_rare_start_keeps_its_normalization_in_the_state_contribution() {
    let offset = 2_f64.powi(-36);
    let task = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 1, 0.)],
                vec![Branch::new(1., 1, 2_f64.powi(1022))],
            ],
            vec![vec![], vec![]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let report = task
        .compare_policies_from(
            &[f64::from_bits(1), 0.5, 0.5 + offset],
            &[Some(0), None, None],
            &[Some(1), None, None],
            1.,
            1,
        )
        .unwrap();
    assert_eq!(report.change(), f64::EPSILON / (1. + offset));
    assert_eq!(report.states[0].contribution, report.change());
    assert_eq!(report.residual(), 0.);
}

#[test]
fn starting_distributions_average_whole_trajectories_once() {
    let task = task();
    let starts = [0.125, 0.625, 0.25];
    for gamma in [0., 0.875, 1.] {
        for steps in 0..=6 {
            let report = task
                .compare_mixtures_from(&starts, &BASE, &NEW, gamma, steps)
                .unwrap();
            let mean = |at, replace| {
                starts
                    .iter()
                    .enumerate()
                    .map(|(s, w)| w * hybrid(&task, s, steps, at, replace, gamma))
                    .sum::<f64>()
            };
            assert!((report.baseline - mean(steps, None)).abs() < 1e-13);
            assert!((report.candidate - mean(0, None)).abs() < 1e-13);
            for (s, row) in report.states.iter().enumerate() {
                let direct = (1..=steps)
                    .map(|at| mean(at, Some(s)) - mean(at, None))
                    .sum::<f64>();
                assert!((direct - row.contribution).abs() < 1e-13);
            }
            assert_eq!(report.states[2], StateContribution::default());
            assert!(report.residual().abs() < 1e-13);
        }
    }
}

#[test]
fn starts_include_zero_step_episodes_and_respect_the_original_single_start() {
    let task = task();
    let old = [Some(0), Some(0), None];
    let new = [Some(1), Some(1), None];
    let eval = |p: &[f64]| task.compare_policies_from(p, &old, &new, 0.875, 12);
    assert_eq!(
        eval(&[0., 1., 0.]).unwrap(),
        task.compare_policies(&old, &new, 0.875, 12).unwrap()
    );
    let ended = eval(&[0., 0., 1.]).unwrap();
    assert_eq!((ended.baseline, ended.candidate), (0., 0.));
    assert_eq!(ended.states, [StateContribution::default(); 3]);
    let live = eval(&[0.5, 0., 0.5]).unwrap();
    assert_eq!(live.candidate, 1.5);
    assert_eq!(live.states[0].discounted_visits, 0.5);
    assert_eq!(live.states[2].discounted_visits, 0.);
    assert_eq!(eval(&[0., 1.]).unwrap_err(), Error::Shape);
    for bad in [[0.; 3], [1., 0.5, 0.], [-1., 1., 1.], [0., f64::NAN, 0.]] {
        assert_eq!(eval(&bad).unwrap_err(), Error::Start);
    }
}
