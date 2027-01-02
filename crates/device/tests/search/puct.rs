//! The empirical mean sets PUCT's first-play value. The prior-weighted
//! mean completes the Q values of unvisited moves in the final report.

use arbolearn::{
    driver,
    search::{self, Interior, Noise, Search, Spec},
};
use arbolearn_device::{
    Config, Edge, Error, Outcome, Root, RootPolicy, Rule, State, Table, TableEvaluator,
};

fn bandit(initial: f64, first: f64, second: f64, prior: f64) -> Result<Table, Error> {
    let edge = |reward, prior| {
        Some(Edge {
            prior,
            child: 1,
            reward: vec![reward],
            discount: 0.,
        })
    };
    let terminal = State {
        player: 0,
        chance: false,
        value: vec![0.],
        actions: vec![None; 4],
    };
    let root = State {
        value: vec![initial],
        actions: vec![
            edge(first, 1.),
            edge(second, prior),
            edge(1., 1.),
            edge(8., 1.),
        ],
        ..terminal.clone()
    };
    Table::new(&[root, terminal])
}

fn compare(
    table: &Table,
    roots: &[Root],
    single: bool,
    check: impl Fn(&[Outcome]),
) -> Result<(), Error> {
    let config = Config {
        budget: 4,
        max_depth: Some(1),
        root: Some(RootPolicy::Interior),
        rule: Rule::Puct { c: 0., fpu: 0. },
        ..Config::default()
    };
    check(&table.search(roots, config)?);
    #[cfg(feature = "cuda")]
    check(&table.cuda(0).search(roots, config)?);
    if single {
        let narrow = table.to_f32()?;
        check(&narrow.search(roots, config)?);
        #[cfg(feature = "cuda")]
        check(&narrow.cuda(0).search(roots, config)?);
    }
    Ok(())
}

fn check(rows: &[Outcome], second: f64) {
    let [two, masked, full] = rows else {
        unreachable!()
    };
    assert_eq!(two.visits, [1, 1, 0, 0]);
    assert_eq!(two.value, [0.]);
    assert_eq!(two.qvalues, [vec![0.], vec![second], vec![0.], vec![0.]]);
    for row in [masked, full] {
        assert_eq!(row.action, Some(0));
        assert_eq!(row.visits, [3, 1, 0, 0]);
        assert_eq!(row.value, [0.]);
    }
}

#[test]
fn cancellation_preserves_the_first_play_tie() -> Result<(), Box<dyn std::error::Error>> {
    // After [0, -2], the prediction 2 leaves the mean exactly zero.
    // Rounding 2/3 before the blend makes it positive in f64 and
    // negative in f32. A third visit to slot 2 would win the fourth.
    let mut roots = [2, 4, 4].map(|budget| Root {
        budget: Some(budget),
        ..Root::new(0)
    });
    let [two, masked, _] = &mut roots;
    two.exclude.push(3);
    masked.exclude.push(3);
    let table = bandit(2., 0., -2., 1.)?;
    for root in &roots {
        let game = table.game::<f64>(0)?.with_proofs(false).with_sharing(false);
        let mut search = Search::new(
            game,
            search::Config {
                interior: Interior::Puct {
                    c: 0.,
                    fpu: 0.,
                    loss: None,
                },
                ..search::Config::default()
            },
        );
        search.begin(Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            exclude: root.exclude.clone(),
            budget: root.budget,
            ..Spec::halving(4)
        })?;
        driver::single(&mut search, &mut TableEvaluator, 1, || false)?;
        let out = search.outcome();
        assert_eq!(out.value(), 0.);
        assert_eq!(out.played_action(), Some(0));
        let first = if root.budget == Some(2) { 1 } else { 3 };
        assert_eq!(out.action_visits(0), Some((first, first)));
    }
    for peak in [2., f64::from(f32::MAX), f64::MAX] {
        let table = bandit(peak, 0., -peak, 1.)?;
        compare(&table, &roots, peak <= f64::from(f32::MAX), |rows| {
            check(rows, -peak)
        })?;
    }
    Ok(())
}

#[test]
fn opposing_extremes_preserve_a_small_payoff() -> Result<(), Error> {
    let roots = [Root {
        budget: Some(2),
        ..Root::new(0)
    }];
    for peak in [f64::from(f32::MAX), f64::MAX] {
        let table = bandit(peak, 1., -peak, 1.)?;
        compare(&table, &roots, peak <= f64::from(f32::MAX), |rows| {
            let [row] = rows else { unreachable!() };
            // The low word in (peak + 1 - peak) survives both reductions.
            let [value] = row.value.as_slice() else {
                unreachable!()
            };
            assert!((*value - 1. / 3.).abs() < 1e-7);
            assert_eq!(
                row.qvalues,
                [vec![1.], vec![-peak], vec![*value], vec![*value]]
            );
        })?;
    }
    Ok(())
}

#[test]
fn unequal_priors_complete_a_tie_without_changing_the_empirical_mean() -> Result<(), Error> {
    let table = bandit(2., 0., -1.5, 2.)?;
    let roots = [Root {
        budget: Some(2),
        ..Root::new(0)
    }];
    compare(&table, &roots, true, |rows| {
        let [row] = rows else { unreachable!() };
        assert_eq!(row.visits, [1, 1, 0, 0]);
        // The visited prior ratio is 1:2. Their weighted mean is -1.
        assert_eq!(row.qvalues, [vec![0.], vec![-1.5], vec![0.], vec![0.]]);
        assert!(row.value.iter().all(|&v| (v - 1. / 6.).abs() < 1e-6));
    })
}

#[test]
fn puct_uses_only_covered_prior_mass_at_the_first_unvisited_slot() -> Result<(), Error> {
    // Slot 1 has half of the prior and returns zero. The next visit
    // compares it with 1 - fpu * sqrt(0.5) at each unvisited slot.
    let table = bandit(2., 1., 0., 3.)?;
    let narrow = table.to_f32()?;
    for (fpu, expected) in [(1.25, [1, 1, 0, 0]), (1.5, [0, 2, 0, 0])] {
        let config = Config {
            budget: 2,
            max_depth: Some(1),
            root: Some(RootPolicy::Interior),
            rule: Rule::Puct { c: 0., fpu },
            ..Config::default()
        };
        let roots = [Root::new(0)];
        let check = |rows: Vec<Outcome>| {
            let [row] = rows.as_slice() else {
                unreachable!()
            };
            assert_eq!(row.visits, expected);
        };
        check(table.search(&roots, config)?);
        check(narrow.search(&roots, config)?);
        #[cfg(feature = "cuda")]
        {
            check(table.cuda(0).search(&roots, config)?);
            check(narrow.cuda(0).search(&roots, config)?);
        }
    }
    Ok(())
}
