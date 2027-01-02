//! Replaying regularized decisions on CPU and GPU.

use super::*;

#[test]
fn charged_replay_uses_one_price_per_accepted_decision() -> Result<(), Error> {
    let roots = [Root::new(1), Root::new(1), Root::new(1)];
    let priors = [[1., 2., 3., 4.], [4., 2., 1., 0.], [4., 5., 1., 2.]];
    let model = table(false);
    let steps = arbolearn_device::VTraceSteps {
        lanes: 1,
        rewards: &[3., -3., 1., 2., -4., 5., 0.5, 0.25],
        discounts: &[1., 0.5, 0., 1.],
        roots: Some(&[2, 1, 1, 0]),
        actions: &[1, 0, 3, 2],
        behavior: &[1., 1., 1., 0.1],
        cuts: Some(&[false, true, false, true]),
        bootstrap: None,
        bootstrap_roots: Some(&[0, 2, 0, 1]),
    };
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            max_depth,
            ..config()
        };
        let mut forest = model.search_forest(&roots, cfg, 2)?;
        #[cfg(feature = "cuda")]
        let mut gpu = model.cuda(0).search_forest(&roots, cfg)?;
        for objective in [PriorValue::Transfer, PriorValue::Soft] {
            let update = PriorUpdate::new(0.7).with_max_kl(0.3).with_value(objective);
            let state = forest.prior_decisions(Rule::Visits, priors.as_flattened(), update, 2)?;
            let costs = state.costs().unwrap();
            let labels = state.labels();
            let mut want = [0.; 8];
            let mut centered = [0.; 8];
            for i in (0..4).rev() {
                let id = steps.roots.unwrap()[i] as usize;
                let pi = &labels.policy[4 * id..4 * id + 4];
                let rho = (pi[steps.actions[i] as usize] / steps.behavior[i]).min(1.);
                let expected = RETURNS.iter().zip(pi).map(|(v, w)| v[1] * w).sum::<f64>();
                let cost = expected - labels.value[id * 2 + 1];
                assert!(cost > 0.);
                assert_eq!(costs[id].actor(), Some(1));
                close(&[costs[id].units().0], &[cost]);
                for p in 0..2 {
                    let j = 2 * i + p;
                    let v = labels.value[2 * id + p];
                    let adjusted = if p == 1 {
                        -cost
                    } else if objective == PriorValue::Transfer {
                        cost
                    } else {
                        0.
                    };
                    let child = if i == 0 {
                        0.6 * labels.value[2 + p] + 0.4 * want[2 + p]
                    } else {
                        labels.value[steps.bootstrap_roots.unwrap()[i] as usize * 2 + p]
                    };
                    centered[j] = rho
                        * (steps.rewards[j] + adjusted + 0.875 * steps.discounts[i] * child - v);
                    want[j] = v + centered[j];
                }
            }
            close(&state.returns(steps, 0.875, 0.4, 2)?, &want);
            close(&state.advantage_returns(steps, 0.875, 0.4, 2)?, &centered);
            let saved = state.record(steps)?;
            close(&state.vtrace(saved.as_steps(), 1)?.run(0.875, 0.4)?, &want);
            #[cfg(feature = "cuda")]
            {
                let d = gpu.prior_decisions(Rule::Visits, priors.as_flattened(), update)?;
                let copy = d.read_decisions()?;
                close(&copy.returns(steps, 0.875, 0.4, 1)?, &want);
                close(d.read_returns(steps, 0.875, 0.4)?.as_ref(), &want);
                close(d.read_advantages(steps, 0.875, 0.4)?.as_ref(), &centered);
                let recorded = d.record(steps)?;
                close(recorded.read_returns(&d, 0.875, 0.4)?.as_ref(), &want);
                close(
                    recorded.read_advantages(&d, 0.875, 0.4)?.as_ref(),
                    &centered,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn charges_follow_actor_coordinates_in_large_games() -> Result<(), Error> {
    use arbolearn::root::PolicyCost;
    let labels = arbolearn_device::VectorTargets {
        actions: 1,
        players: 3,
        policy: vec![1.],
        value: vec![1., 2., 3.],
    };
    let steps = arbolearn_device::VTraceSteps {
        lanes: 1,
        rewards: &[1., 3., 5.],
        discounts: &[0.],
        roots: None,
        actions: &[0],
        behavior: &[1.],
        cuts: None,
        bootstrap: None,
        bootstrap_roots: None,
    };
    let cost = |p, mode| PolicyCost::from_units(p, mode, 0.75, false).unwrap();
    let state = labels
        .decisions()?
        .with_costs(vec![cost(1, PriorValue::Soft)])?;
    let mut policy = state.freeze::<GeneralSum<3>>().unwrap();
    use arbolearn::rl::{ActionQuery, Discrete, PolicyEvaluator};
    let observation = Discrete::new(0, [0]);
    let queries = [Some(&0), None].map(|action| ActionQuery {
        observation: &observation,
        action,
        seed: 0,
    });
    let priced = policy
        .evaluate_policy_costs(&queries)
        .unwrap()
        .into_rows()
        .map(|(_, c)| c)
        .collect::<Vec<_>>();
    // Both queries describe the same state, including its charge.
    assert_eq!(priced, [cost(1, PriorValue::Soft); 2]);
    assert_eq!(state.returns(steps, 1., 1., 1)?, [1., 2.25, 5.]);
    assert_eq!(state.advantage_returns(steps, 1., 1., 1)?, [0., 0.25, 2.]);
    for invalid in [cost(3, PriorValue::Soft), cost(2, PriorValue::Transfer)] {
        assert_eq!(
            state.clone().with_costs(vec![invalid]).unwrap_err(),
            Error::Root { row: 0 }
        );
    }
    assert_eq!(state.with_costs(vec![]).unwrap_err(), Error::Dimensions);
    Ok(())
}

// Include inactive actions, reused roots, truncations with new
// observations, non-unit discounts, and a mixture of priced and free rows.
fn compare_scans(players: usize, repeats: usize) -> Result<(), Error> {
    use arbolearn::root::PolicyCost;
    use arbolearn_device::{VTraceSteps, VectorTargets};
    use std::time::Instant;
    const ROOTS: usize = 509;
    const LANES: usize = 128;
    const N: usize = LANES * 256;
    let columns = VectorTargets {
        players,
        actions: 4,
        policy: [0.25, 0., 0.625, 0.125].repeat(ROOTS),
        value: (0..ROOTS * players)
            .map(|i| (i % 31) as f64 - 11.)
            .collect::<Vec<_>>(),
    };
    let costs = (0..ROOTS)
        .map(|i| {
            if i % 11 == 0 {
                return PolicyCost::default();
            }
            let mode = if players == 2 && i % 3 == 0 {
                PriorValue::Transfer
            } else {
                PriorValue::Soft
            };
            PolicyCost::from_units(i % players, mode, (i % 103) as f64 / 47., false).unwrap()
        })
        .collect();
    let state = columns.decisions()?.with_costs(costs)?;
    let rewards = (0..N * players)
        .map(|i| (i % 13) as f64 / 5. - 0.76)
        .collect::<Vec<_>>();
    let discounts = (0..N)
        .map(|i| if i % 23 == 4 { 0. } else { 0.97 })
        .collect::<Vec<_>>();
    let roots = (0..N).map(|i| (i * 53 % ROOTS) as u32).collect::<Vec<_>>();
    let actions = (0..N).map(|i| (i * 7 % 4) as u32).collect::<Vec<_>>();
    let mu = (0..N)
        .map(|i| (i % 13 + 1) as f64 / 13.)
        .collect::<Vec<_>>();
    let cuts = (0..N).map(|i| i % 31 == 0).collect::<Vec<_>>();
    let path = VTraceSteps {
        lanes: LANES,
        rewards: &rewards,
        discounts: &discounts,
        roots: Some(&roots),
        actions: &actions,
        behavior: &mu,
        cuts: Some(&cuts),
        bootstrap_roots: Some(&roots),
        bootstrap: None,
    };
    for centered in [false, true] {
        let run = |direct| match (direct, centered) {
            (true, true) => state.advantage_returns(path, 0.99, 0.91, 4),
            (true, false) => state.returns(path, 0.99, 0.91, 4),
            (false, true) => state.advantages(path, 0.99, 4)?.run(1., 0.91),
            (false, false) => state.vtrace(path, 4)?.run(0.99, 0.91),
        };
        close(&run(true)?, &run(false)?);
        if repeats > 0 {
            let mut times = [Vec::new(), Vec::new()];
            for i in 0..repeats + 4 {
                for direct in [i % 2 == 0, i % 2 == 1] {
                    let start = Instant::now();
                    let y = run(direct)?;
                    let elapsed = start.elapsed().as_secs_f64() * 1e3;
                    std::hint::black_box(y);
                    if i >= 4 {
                        times[usize::from(direct)].push(elapsed);
                    }
                }
            }
            for (method, mut ms) in ["prepare_and_run", "direct"].into_iter().zip(times) {
                ms.sort_by(f64::total_cmp);
                println!(
                    "charged players={players} centered={centered} method={method} median={:.5} p95={:.5}",
                    ms[repeats / 2],
                    ms[(repeats * 95).div_ceil(100) - 1]
                );
            }
        }
    }
    let mut invalid = roots.clone();
    invalid[73] = u32::MAX;
    invalid[N - 1] = u32::MAX;
    let bad = VTraceSteps {
        roots: Some(&invalid),
        ..path
    };
    assert_eq!(
        state.returns(bad, 0.9, 0.9, 4),
        Err(Error::Transition { row: 73 })
    );
    assert_eq!(
        state.advantage_returns(bad, 0.9, 0.9, 4),
        Err(Error::Transition { row: 73 })
    );
    Ok(())
}

#[test]
fn direct_and_prepared_regularized_returns_match() -> Result<(), Error> {
    compare_scans(1, 0)?;
    compare_scans(2, 0)
}

#[test]
#[ignore = "alternate priced CPU replay with and without intermediate storage"]
fn time_regularized_returns() -> Result<(), Error> {
    compare_scans(1, 151)?;
    compare_scans(2, 151)
}

#[test]
fn unequal_blocks_keep_row_specific_priors_queries_and_cost_trailers() -> Result<(), Error> {
    let model = table(false);
    let roots = (0..35)
        .map(|i| {
            let mut row = Root::new(i % 2);
            row.budget = Some(if matches!(i, 3 | 16 | 27) { 24 } else { 1 });
            row
        })
        .collect::<Vec<_>>();
    let priors = (0..roots.len())
        .map(|i| [1., 1. + i as f64, 3., 4.])
        .collect::<Vec<_>>();
    let update = PriorUpdate::new(0.7).with_value(PriorValue::Transfer);
    let mut forest = model.search_forest(&roots, config(), 3)?;
    let requests = forest
        .columns()
        .visits
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .map(|(i, v)| {
            if i % 3 == 0 {
                None
            } else {
                v.iter().rposition(|&n| n > 0)
            }
        })
        .collect::<Vec<_>>();
    for workers in [1, 3] {
        let got = forest.prior_decisions(Rule::Visits, priors.as_flattened(), update, workers)?;
        let estimates = forest.prior_estimates::<GeneralSum<2>>(
            Rule::Visits,
            priors.as_flattened(),
            update,
            &requests,
            workers,
        )?;
        for (i, row) in roots.iter().enumerate() {
            let mut reference = model.search_forest(std::slice::from_ref(row), config(), 1)?;
            let want = reference.prior_decisions(Rule::Visits, &priors[i], update, 1)?;
            assert_eq!(got.labels().policy[4 * i..4 * i + 4], want.labels().policy);
            assert_eq!(got.labels().value[2 * i..2 * i + 2], want.labels().value);
            assert_eq!(
                got.costs().unwrap()[i],
                want.costs().map(|c| c[0]).unwrap_or_default()
            );
            assert_eq!(
                estimates[i],
                reference.prior_estimates::<GeneralSum<2>>(
                    Rule::Visits,
                    &priors[i],
                    update,
                    &[requests[i]],
                    1
                )?[0]
            );
        }
    }
    Ok(())
}
