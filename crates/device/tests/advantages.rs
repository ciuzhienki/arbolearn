//! Center root values on the sampled path before summing. Exercise all scan schedules.

use arbolearn::root::Rule;
use arbolearn_device::{Error, RootScores, VTraceSteps};

fn run_both(
    table: &RootScores,
    steps: VTraceSteps<'_>,
    gamma: f64,
    lambda: f64,
) -> Result<Vec<f64>, Error> {
    let cpu = steps
        .advantages_from_search(table, Rule::Visits, gamma, 4)
        .and_then(|x| x.run(1., lambda));
    #[cfg(feature = "cuda")]
    {
        let mut roots = arbolearn_device::cuda::CudaRootBatch::from_scores(
            table.actions,
            &table.scores,
            Some(&table.visits),
            Some(&table.eligible),
            0,
        )
        .unwrap();
        let gpu = roots
            .advantages(steps, Rule::Visits, gamma)
            .and_then(|mut x| x.run(1., lambda));
        assert_eq!(cpu, gpu);
    }
    cpu
}

fn scores(x: f64) -> RootScores {
    RootScores {
        actions: 3,
        scores: vec![x, x, f64::NAN],
        visits: vec![1, 1, 0],
        eligible: vec![true, true, false],
    }
}

#[test]
fn ordinary_and_segmented_paths_keep_small_rewards_and_stop_at_every_cut() {
    let value = 1e16;
    let table = scores(value);
    for (time, lanes, period) in [(3, 1, 0), (2049, 3, 0), (2057, 5, 47), (26215, 5, 0)] {
        let n = time * lanes;
        let cuts = (0..n)
            .map(|i| period > 0 && i % period == 1)
            .collect::<Vec<_>>();
        let ones = vec![1.; n];
        let zeros = vec![0; n];
        let steps = VTraceSteps {
            bootstrap_roots: None,
            lanes,
            rewards: &ones,
            discounts: &ones,
            roots: Some(&zeros),
            actions: &zeros,
            behavior: &vec![0.5; n],
            cuts: Some(&cuts),
            bootstrap: Some(&vec![value; n]),
        };
        for lambda in [0., 0.5, 1.] {
            let actual = run_both(&table, steps, 1., lambda).unwrap();
            let mut expected = vec![1.; n];
            for i in (0..n - lanes).rev() {
                if !cuts[i] {
                    expected[i] += lambda * expected[i + lanes];
                }
            }
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn gamma_and_support_decide_which_predictions_are_live() {
    let table = scores(4.);
    let steps = VTraceSteps {
        bootstrap_roots: None,
        lanes: 1,
        rewards: &[2., 2., 8.],
        discounts: &[0., 1., 1.],
        roots: Some(&[0; 3]),
        actions: &[0; 3],
        behavior: &[1.; 3],
        cuts: None,
        bootstrap: None,
    };
    let run = |path, gamma| run_both(&table, path, gamma, 1.);
    assert_eq!(run(steps, 0.), Ok(vec![-1., -1., 2.]));
    assert_eq!(run(steps, 1.), Err(Error::Transition { row: 2 }));
    for gamma in [-0.1, 1.1, f64::NAN] {
        assert_eq!(run(steps, gamma), Err(Error::Config));
    }
    let invalid = VTraceSteps {
        actions: &[2, 0, 1],
        behavior: &[0.5, 0., 0.5],
        ..steps
    };
    assert_eq!(run(invalid, 0.), Err(Error::Transition { row: 0 }));
    assert_eq!(run(steps, 0.), Ok(vec![-1., -1., 2.]));
}

#[test]
fn overflowing_differences_retry_after_clipping() {
    let table = scores(-f64::MAX);
    let steps = VTraceSteps {
        bootstrap_roots: None,
        lanes: 1,
        rewards: &[f64::MAX],
        discounts: &[0.],
        roots: None,
        actions: &[0],
        behavior: &[1.],
        cuts: None,
        bootstrap: None,
    };
    assert_eq!(run_both(&table, steps, 1., 1.), Ok(vec![f64::MAX]));
    let on_policy = VTraceSteps {
        behavior: &[0.5],
        ..steps
    };
    assert_eq!(
        run_both(&table, on_policy, 1., 1.),
        Err(Error::Transition { row: 0 })
    );

    // A unit ratio can still need the low word of the centered reward.
    let m = 2_f64.powi(1023);
    let table = scores(-0.49999999999999994 * m);
    let child = [0.9999999999999998 * m];
    let finite = VTraceSteps {
        rewards: &[m],
        discounts: &[0.5],
        bootstrap: Some(&child),
        ..on_policy
    };
    assert_eq!(run_both(&table, finite, 1., 1.), Ok(vec![f64::MAX]));
    let clipped = VTraceSteps {
        behavior: &[1.],
        ..finite
    };
    assert_eq!(run_both(&table, clipped, 1., 1.), Ok(vec![0.5 * f64::MAX]));
    let next = [m];
    let overflow = VTraceSteps {
        bootstrap: Some(&next),
        ..finite
    };
    assert_eq!(
        run_both(&table, overflow, 1., 1.),
        Err(Error::Transition { row: 0 })
    );
}

#[test]
fn a_large_bootstrap_cancels_the_baseline_before_rounding_the_reward() {
    // The reward is half an ulp at MAX. Adding it to MAX overflows,
    // while adding it to -MAX first rounds it up to a whole ulp.
    let r = 2f64.powi(970);
    let steps = VTraceSteps {
        lanes: 1,
        rewards: &[r; 2],
        discounts: &[1.; 2],
        roots: Some(&[0; 2]),
        actions: &[0; 2],
        behavior: &[0.5, 1.],
        cuts: Some(&[true, false]),
        bootstrap: Some(&[-f64::MAX; 2]),
        bootstrap_roots: None,
    };
    // A live cut and the final row use the same bootstrap, with
    // respective importance ratios of one and one half.
    assert_eq!(
        run_both(&scores(-f64::MAX), steps, 1., 1.),
        Ok(vec![r, 0.5 * r])
    );
}

#[test]
fn a_live_cut_clips_before_bootstrapping_and_isolates_the_reset() {
    let table = RootScores {
        actions: 2,
        scores: vec![2., 2., 4., 4., 6., 6.],
        visits: vec![1, 3, 1, 1, 1, 1],
        eligible: vec![true; 6],
    };
    let steps = VTraceSteps {
        bootstrap_roots: None,
        lanes: 1,
        rewards: &[3., 6., 14.],
        discounts: &[1., 1., 0.],
        roots: None,
        actions: &[0, 1, 0],
        behavior: &[0.5, 0.25, 1.],
        cuts: Some(&[false, true, false]),
        bootstrap: Some(&[f64::NAN, 8., f64::NAN]),
    };
    // The second ratio clips to one. The cut keeps its bootstrap of eight and excludes the third reward.
    assert_eq!(run_both(&table, steps, 0.75, 0.), Ok(vec![2., 8., 4.]));
    assert_eq!(run_both(&table, steps, 0.75, 0.5), Ok(vec![3.5, 8., 4.]));
}

#[test]
fn a_small_weight_can_recover_a_difference_beyond_the_finite_range() {
    let r = 2f64.powi(1023);
    let rule = Rule::EpsilonGreedy(2f64.powi(-59));
    let q = [-1.5 * r, -r];
    let steps = VTraceSteps {
        bootstrap_roots: None,
        lanes: 1,
        rewards: &[r],
        discounts: &[0.],
        roots: None,
        actions: &[0],
        behavior: &[1.],
        cuts: None,
        bootstrap: None,
    };
    // V rounds to -2^1023. The difference overflows, but the product 2^-60 * 2^1024 fits.
    let expected = vec![2f64.powi(964)];
    let cpu = steps
        .advantages_from_scores(2, &q, None, None, rule, 1., 1)
        .unwrap()
        .run(1., 1.)
        .unwrap();
    #[cfg(feature = "cuda")]
    {
        let mut input =
            arbolearn_device::cuda::CudaRootBatch::from_scores(2, &q, None, None, 0).unwrap();
        let gpu = input
            .advantages(steps, rule, 1.)
            .unwrap()
            .run(1., 1.)
            .unwrap();
        assert_eq!(gpu, expected);
    }
    assert_eq!(cpu, expected);
}

#[test]
fn the_contiguous_fast_path_retries_a_rare_action_without_erasing_its_contribution() {
    let r = 2f64.powi(1023);
    let paths = arbolearn_device::VTraceColumns {
        lanes: 8,
        rewards: &[r; 16],
        discounts: &[0.; 16],
        values: &[-r; 16],
        next_values: &[f64::NAN; 16],
        target: Some(&[2f64.powi(-60); 16]),
        behavior: Some(&[1.; 16]),
        cuts: None,
    };
    let expected = vec![2f64.powi(964); 16];
    assert_eq!(paths.advantages(1., 0.5).unwrap(), expected);
    assert_eq!(
        paths.advantage_edges(1.).unwrap().run(1., 0.5).unwrap(),
        expected
    );
}

#[test]
fn subnormal_probabilities_use_the_discount_of_the_frozen_root() {
    let small = f64::from_bits(1);
    let rule = Rule::EpsilonGreedy(2. * small);
    let scores = [-1., 0.];
    let path = VTraceSteps {
        bootstrap_roots: None,
        lanes: 1,
        rewards: &[0.],
        discounts: &[0.6],
        roots: None,
        actions: &[0],
        behavior: &[1.],
        cuts: None,
        bootstrap: Some(&[1e308]),
    };
    let expected = [small * 1e308];
    assert_eq!(
        path.advantages_from_scores(2, &scores, None, None, rule, 0.6, 1)
            .unwrap()
            .run(1., 1.)
            .unwrap(),
        expected
    );
    #[cfg(feature = "cuda")]
    {
        let mut roots =
            arbolearn_device::cuda::CudaRootBatch::from_scores(2, &scores, None, None, 0).unwrap();
        assert_eq!(
            roots
                .advantages(path, rule, 0.6)
                .unwrap()
                .run(1., 1.)
                .unwrap(),
            expected
        );
    }
}

#[test]
fn subnormal_bootstraps_cancel_against_the_sampled_baseline_in_one_rounding() {
    let e = f64::EPSILON;
    let d = f64::MIN_POSITIVE * (0.5 + e);
    let child = 2_f64.powi(1023) * (1. - 2. * e);
    // Both an already-subnormal task discount and clipping a normal one give d * child - 1 = (1 + 2e) * (1 - 2e) - 1.
    for rho in [1., 0.5] {
        const N: usize = 64;
        let children = [child; N];
        let steps = VTraceSteps {
            bootstrap_roots: None,
            lanes: N,
            rewards: &[0.; N],
            discounts: &[d / rho; N],
            roots: Some(&[0; N]),
            actions: &[0; N],
            behavior: &[0.5 / rho; N],
            cuts: None,
            bootstrap: Some(&children),
        };
        let cols = arbolearn_device::VTraceColumns {
            lanes: N,
            rewards: steps.rewards,
            discounts: steps.discounts,
            values: &[1. / rho; N],
            next_values: &children,
            target: Some(&[0.5; N]),
            behavior: Some(steps.behavior),
            cuts: None,
        };
        let expected = vec![-4. * e * e; N];
        assert_eq!(cols.advantages(1., 1.).unwrap(), expected);
        let frozen = cols.advantage_edges(1.).unwrap();
        assert_eq!(frozen.run(1., 1.).unwrap(), expected);
        assert_eq!(
            run_both(&scores(1. / rho), steps, 1., 1.).unwrap(),
            expected
        );
    }
}
