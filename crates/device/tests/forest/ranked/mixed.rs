//! Each root leads to the same decision by player one. Even lanes switch players while odd lanes give the same player another turn.

use super::*;
use arbolearn::root::{Branch, TreeProfile};

const PRIOR: [f64; 4] = [1., 3., 1., 3.];

fn mixed(payoffs: [[f64; 2]; 4]) -> Result<Table, Error> {
    let edge = |child, prior| {
        Some(Edge {
            child,
            prior,
            reward: vec![0.; 2],
            discount: 1.,
        })
    };
    let mut states = (0..2)
        .map(|player| State {
            player,
            chance: false,
            value: vec![0.; 2],
            actions: vec![None, edge(2, 1.), None, None],
        })
        .collect::<Vec<_>>();
    states.push(State {
        player: 1,
        chance: false,
        value: vec![0.; 2],
        actions: PRIOR
            .iter()
            .enumerate()
            .map(|(a, &p)| edge(a + 3, p))
            .collect(),
    });
    states.extend(payoffs.map(|q| State {
        player: 0,
        chance: false,
        value: q.to_vec(),
        actions: vec![None; 4],
    }));
    Table::new(&states)
}

#[test]
fn rules_and_prior_limits_are_selected_per_row() -> Result<(), Error> {
    let table = mixed(RETURNS)?;
    let small = table.to_f32()?;
    let roots = (0..147).map(|i| Root::new(i % 2)).collect::<Vec<_>>();
    // UCT gives each of the four children exactly one visit.
    let config = Config {
        budget: 5,
        ..config()
    };
    let priors = [0., 1., 0., 0.].repeat(roots.len());
    let soft = Rule::Boltzmann(0.7);
    let top = Rule::Elite(3);
    let high = PriorUpdate::new(1.7)
        .with_max_kl(0.12)
        .with_value(PriorValue::Transfer);
    let low = PriorUpdate::reverse_kl(0.9).with_max_kl(0.015);
    let profiles = [
        TreeProfile::new(soft, top),
        TreeProfile::new(top, soft),
        TreeProfile::new(low, high),
        TreeProfile::new(high, low),
        TreeProfile::new(soft, top),
    ];
    let branches = RETURNS.map(|q| Branch::new((), GeneralSum(q)));
    let scores = RETURNS.map(|q| q[1]);
    let check = |results: Vec<arbolearn_device::RevaluedRoot<U, 5>>| {
        assert_eq!(results.len(), roots.len());
        for (i, r) in results.iter().enumerate() {
            assert_eq!(r.player, (i % 2) as u8);
            let [a] = r.branches.as_slice() else {
                unreachable!()
            };
            assert_eq!(a.visits, 5);
            for (profile, actual) in profiles.iter().zip(a.values) {
                let rule = if r.player == 1 {
                    profile.root_player
                } else {
                    profile.others
                };
                let (expected, _) = rule
                    .decision
                    .write_ranked(1, &branches, &scores, Some(&PRIOR), &mut [0.; 4])
                    .unwrap();
                for (x, y) in actual.0.into_iter().zip(expected.0) {
                    assert!((x - y).abs() < 1e-9, "row {i}, {rule:?}, {x} vs {y}");
                }
            }
        }
    };
    for mut forest in [
        table.search_forest(&roots, config, 3)?,
        small.search_forest(&roots, config, 2)?,
    ] {
        check(forest.revalue_profiles(profiles, &priors, 3)?);
    }
    #[cfg(feature = "cuda")]
    for mut forest in [
        table.cuda(0).search_forest(&roots, config)?,
        small.cuda(0).search_forest(&roots, config)?,
    ] {
        check(forest.revalue_profiles(profiles, &priors)?);
    }
    Ok(())
}

fn transfer_case() -> Result<(Table, Config, PriorUpdate), Error> {
    let rewards = std::array::from_fn(|i| [f64::MAX * 0.99, if i % 2 == 0 { 4e307 } else { 0. }]);
    let config = Config {
        budget: 5,
        ..config()
    };
    let charge = PriorUpdate::new(5e-308).with_value(PriorValue::Transfer);
    Ok((mixed(rewards)?, config, charge))
}

#[test]
fn empty_support_precedes_an_overflow_in_a_snapshot() -> Result<(), Error> {
    let (table, config, charge) = transfer_case()?;
    // State 3 is terminal. On state 0 the search succeeds, but the transfer overflows. Support is checked for the entire batch before revaluation.
    for (states, want) in [
        ([3, 0], Error::Root { row: 0 }),
        ([0, 3], Error::Root { row: 1 }),
        ([0, 1], Error::Numerical { row: 0 }),
    ] {
        let roots = states.map(Root::new);
        let mut cpu = table.search_forest(&roots, config, 1)?;
        assert_eq!(cpu.revalue(0, charge).err(), Some(want.clone()));
        assert_eq!(cpu.targets(charge, Rule::Visits).err(), Some(want.clone()));
        #[cfg(feature = "cuda")]
        {
            let mut gpu = table.cuda(0).search_forest(&roots, config)?;
            assert_eq!(gpu.revalue(0, charge).err(), Some(want.clone()));
            assert_eq!(gpu.targets(charge, Rule::Visits).err(), Some(want));
            assert_eq!(
                gpu.revalue(0, Rule::Visits).err(),
                cpu.revalue(0, Rule::Visits).err()
            );
        }
    }
    Ok(())
}

#[test]
fn report_first_failing_profile_before_first_row() -> Result<(), Error> {
    let (table, config, charge) = transfer_case()?;
    let roots = [Root::new(0), Root::new(1), Root::new(0)];
    let priors = [0., 1., 0., 0.].repeat(roots.len());
    // The first error is on row one (not enough actions). A later transfer to player zero overflows on rows zero and two.
    let invalid = TreeProfile::new(Rule::Elite(5), Rule::Visits);
    let overflow = TreeProfile::new(Rule::Visits, charge);
    let mut cpu = table.search_forest(&roots, config, 3)?;
    #[cfg(feature = "cuda")]
    let mut gpu = table.cuda(0).search_forest(&roots, config)?;
    for (rules, want) in [
        ([invalid, overflow], Error::Config),
        ([overflow, invalid], Error::Numerical { row: 0 }),
    ] {
        assert_eq!(
            cpu.revalue_profiles::<U, 2>(rules, &priors, 2).err(),
            Some(want.clone())
        );
        #[cfg(feature = "cuda")]
        assert_eq!(
            gpu.revalue_profiles::<U, 2>(rules, &priors).err(),
            Some(want)
        );
    }
    let valid = [TreeProfile::from(TreeRule::from(Rule::Visits))];
    let _reference = cpu.revalue_profiles::<U, 1>(valid, &priors, 1)?;
    #[cfg(feature = "cuda")]
    assert_eq!(gpu.revalue_profiles(valid, &priors)?, _reference);
    Ok(())
}
