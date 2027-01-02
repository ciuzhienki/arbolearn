//! A policy comes from the selector. Every baseline and action correction comes from the critic, including when only a few slots are gathered.

use arbolearn::root::Rule;
use arbolearn_device::{
    DecisionBatch, Error, RootReadout, RootScores, TraceColumns, TraceSteps, VTraceColumns,
    VTraceSteps,
};
use std::sync::Arc;

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (x - y).abs() <= 2e-11 * y.abs().max(1.),
            "element {i}: {x} vs {y}"
        );
    }
}

#[test]
fn validate_even_a_zero_probability_critic_and_skip_masked_padding() {
    let selector = [1., 3., f64::NAN, 0., 0., 0.];
    let mask = [true, true, false, true, true, false];
    let mut roots = RootReadout::new(3, &selector, Rule::Argmax);
    roots.eligible = Some(&mask);
    assert_eq!(roots.with_critic(&[0.; 3]).values(), Err(Error::Dimensions));
    let bad = [1., 3., f64::NAN, 0., f64::INFINITY, 2.];
    assert_eq!(
        roots.with_critic(&bad).values(),
        Err(Error::Numerical { row: 1 })
    );
    let critic = [10., -4., f64::NAN, f64::MAX, f64::MAX, f64::INFINITY];
    let mut paired = roots.with_critic(&critic);
    assert_eq!(paired.values().unwrap(), [-4., f64::MAX]);
    paired.rule = Rule::GREEDY;
    let result = paired.targets().unwrap();
    assert_eq!(result.value, [-4., f64::MAX]);
    assert_eq!(result.policy, [0., 1., 0., 0.5, 0.5, 0.]);
    #[cfg(feature = "cuda")]
    {
        use arbolearn_device::cuda::CudaRootBatch;
        let upload = |q: &[f64]| {
            CudaRootBatch::from_owned_pair(3, selector.to_vec(), q.to_vec(), None, Some(&mask), 0)
        };
        assert!(matches!(upload(&bad), Err(Error::Numerical { row: 1 })));
        assert!(matches!(upload(&[0.; 3]), Err(Error::Dimensions)));
        let mut device = upload(&critic).unwrap();
        assert_eq!(device.values(Rule::GREEDY).unwrap(), result.value);
        let full = device.run(Rule::GREEDY).unwrap();
        assert_eq!(full.policy, result.policy);
        assert_eq!(full.value, result.value);
    }
}

#[test]
fn fixed_decisions_retain_only_critic_and_mask() -> Result<(), Error> {
    let critic = Arc::new(vec![5., 2., 1., -10.]);
    let mask = Arc::new(vec![true, true, true, false]);
    let fixed = DecisionBatch::from_shared_pair(
        2,
        &[2., 2., 0., 1.],
        critic.clone(),
        None,
        Some(mask.clone()),
        Rule::GREEDY,
        3,
    )?;
    assert_eq!(Arc::strong_count(&critic), 2);
    assert_eq!(Arc::strong_count(&mask), 2);
    assert_eq!(fixed.labels().value, [3.5, 1.]);
    let step = TraceSteps {
        lanes: 1,
        rewards: &[1., 4.],
        discounts: &[1., 0.],
        successors: None,
        next_actions: &[0],
        behavior: None,
    };
    assert_eq!(fixed.action_returns(step, 1., 1., 2)?, [4., 4.]);
    let step = TraceSteps {
        next_actions: &[1],
        ..step
    };
    assert_eq!(fixed.traces(step, 2)?.run(1., 1.)?, [5.5, 4.]);
    Ok(())
}

#[test]
fn sparse_readout_and_repeated_decisions_use_the_same_critic() -> Result<(), Error> {
    let (rows, actions) = (1040usize, 65usize);
    let count = rows * actions;
    let selector = RootScores {
        actions,
        scores: (0..count)
            .map(|i| ((i * 13 + i / actions) % 9) as f64)
            .collect(),
        eligible: (0..count).map(|i| i % actions < 5 || i % 4 != 0).collect(),
        visits: (0..count).map(|i| (i % 11) as u32).collect(),
    };
    let critic: Vec<_> = (0..count).map(|i| ((i * 31) % 23) as f64 - 8.).collect();
    #[cfg(feature = "cuda")]
    let mut device = arbolearn_device::cuda::CudaRootBatch::from_owned_pair(
        actions,
        selector.scores.clone(),
        critic.clone(),
        Some(selector.visits.clone()),
        Some(&selector.eligible),
        0,
    )?;
    for rule in [
        Rule::Argmax,
        Rule::GREEDY,
        Rule::Elite(6),
        Rule::Visits,
        Rule::Boltzmann(1.7),
        Rule::EpsilonGreedy(0.3),
    ] {
        let view = selector.readout(rule, 4).with_critic(&critic);
        let pi = selector.targets(rule, 1)?.policy;
        let expected: Vec<f64> = pi
            .chunks_exact(actions)
            .zip(critic.chunks_exact(actions))
            .map(|(p, q)| p.iter().zip(q).map(|(a, b)| a * b).sum())
            .collect();
        let mut output = vec![f64::NAN; count];
        close(&view.write_policy(&mut output)?, &expected);
        close(&output, &pi);
        close(&view.values()?, &expected);
        let prepared = view.prepare()?;
        close(&prepared.labels().value, &expected);
        #[cfg(feature = "cuda")]
        let gpu = {
            let full = device.run(rule)?;
            close(&full.value, &expected);
            close(&full.policy, &pi);
            close(&device.values(rule)?, &expected);
            device.prepare(rule)?
        };
        let ids: Vec<u32> = (0..rows * 2).map(|i| ((i * 71) % 927) as u32).collect();
        for indices in [None, Some(ids.as_slice())] {
            let n = indices.map_or(rows, <[_]>::len);
            let lanes = 8;
            let row = |i: usize| indices.map_or(i, |ids| ids[i] as usize);
            let taken: Vec<u32> = (0..n).map(|i| (i % 5) as u32).collect();
            let slot = |i: usize| row(i) * actions + taken[i] as usize;
            let next: Vec<i32> = taken[..n - lanes].iter().map(|&a| a as i32).collect();
            let values: Vec<_> = (0..n).map(|i| expected[row(i)]).collect();
            let target: Vec<_> = (0..n).map(|i| pi[slot(i)]).collect();
            let q: Vec<_> = (0..n - lanes).map(|i| critic[slot(i)]).collect();
            let rewards: Vec<_> = (0..n).map(|i| (i % 3) as f64 - 1.).collect();
            let mut discounts = vec![0.93; n];
            discounts[n - lanes..].fill(0.);
            let mu = vec![0.04; n];
            let steps = TraceSteps {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                next_actions: &next,
                successors: indices,
                behavior: Some(&mu[..n - lanes]),
            };
            let oracle = TraceColumns {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                values: &values,
                q: &q,
                target: &target[..n - lanes],
                behavior: steps.behavior,
            }
            .prepare()?
            .run(0.91, 0.81)?;
            close(&steps.from_roots(view)?.run(0.91, 0.81)?, &oracle);
            close(&prepared.action_returns(steps, 0.91, 0.81, 4)?, &oracle);
            #[cfg(feature = "cuda")]
            {
                close(&device.traces(steps, rule)?.run(0.91, 0.81)?, &oracle);
                close(&gpu.traces(steps)?.run(0.91, 0.81)?, &oracle);
            }
            let states = VTraceSteps {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                actions: &taken,
                roots: indices,
                behavior: &mu,
                cuts: None,
                bootstrap: None,
                bootstrap_roots: None,
            };
            let mut shifted = values.clone();
            shifted.rotate_left(lanes);
            let reference = VTraceColumns {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                values: &values,
                next_values: &shifted,
                target: Some(&target),
                behavior: Some(&mu),
                cuts: None,
            };
            let expected = reference.prepare()?.run(0.91, 0.81)?;
            let centered = reference.advantage_edges(0.91)?.run(1., 0.81)?;
            close(&states.from_roots(view)?.run(0.91, 0.81)?, &expected);
            close(
                &states.advantages_from_roots(view, 0.91)?.run(1., 0.81)?,
                &centered,
            );
            close(&prepared.vtrace(states, 4)?.run(0.91, 0.81)?, &expected);
            #[cfg(feature = "cuda")]
            {
                close(&device.vtrace(states, rule)?.run(0.91, 0.81)?, &expected);
                close(&gpu.advantages(states, 0.91)?.run(1., 0.81)?, &centered);
            }
        }
    }
    Ok(())
}

#[test]
fn cancellation_does_not_reverse_a_decision() -> Result<(), Error> {
    for n in [8, 16, 24, 32, 63, 64, 512] {
        let mut payoff = vec![0.; n];
        payoff[0] = 1e18;
        payoff[1] = 3.;
        payoff[n / 2] = -1e18;
        payoff[n / 2 + 1] = -2.;
        let scores = vec![0.; n];
        let counts = vec![1; n];
        for rule in [Rule::Boltzmann(1.), Rule::Visits, Rule::GREEDY] {
            let mut view = RootReadout::new(n, &scores, rule).with_critic(&payoff);
            view.visits = Some(&counts);
            let value = 1. / n as f64;
            assert_eq!(view.values()?, [value], "n={n} {rule:?}");
            assert_eq!(view.targets()?.value, [value], "n={n} {rule:?}");
        }
    }
    Ok(())
}
