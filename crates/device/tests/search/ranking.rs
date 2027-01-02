//! The graph and both table precisions must rank the same candidates,
//! even when two different values have identical policy labels.
use super::*;
use arbolearn::{
    driver,
    search::{self, Noise, Search, Spec},
};
use arbolearn_device::{Error, Outcome, TableEvaluator};

fn bandits() -> Result<Table, Error> {
    let terminal = State {
        player: 0,
        chance: false,
        value: vec![0.],
        actions: vec![None; 4],
    };
    let row = |choices: &[(f64, f64)]| {
        let mut state = terminal.clone();
        for (slot, &(prior, reward)) in state.actions.iter_mut().zip(choices) {
            *slot = Some(Edge {
                child: 0,
                prior,
                reward: vec![reward],
                discount: 1.,
            });
        }
        state
    };
    let huge = 2f64.powi(65);
    Table::new(&[
        terminal.clone(),
        row(&[(1., 1.), (1., 0.), (1., 2f64.powi(-55)), (1., 0.)]),
        row(&[(1., 0.), (1., 2f64.powi(-90))]),
        row(&[(2., 0.), (1., 6e-9)]),
        row(&[(1., huge), (2., huge)]),
        row(&[
            (2., f64::from(f32::MAX.next_down())),
            (1., f64::from(f32::MAX)),
        ]),
        row(&[(1., 1.), (1., 0.), (1., 2f64.powi(-26)), (1., 0.)]),
    ])
}

fn check_graph(
    table: &Table,
    cfg: Config,
    state: usize,
    visits: [u32; 4],
    winner: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let game = table
        .game::<f64>(state)?
        .with_proofs(false)
        .with_sharing(false);
    let mut search = Search::new(
        game,
        search::Config {
            reconsider: cfg.reconsider,
            transform: cfg.transform,
            root_scale_limit: cfg.root_scale_limit,
            stop_when_decided: false,
            ..search::Config::default()
        },
    );
    search.begin(Spec {
        noise: Noise::Zero,
        ..Spec::halving(cfg.budget)
    })?;
    driver::single(&mut search, &mut TableEvaluator, 1, || false)?;
    let out = search.outcome();
    assert_eq!(out.played_action(), Some(winner));
    for (a, n) in visits.into_iter().enumerate() {
        assert_eq!(out.action_visits(a).map_or(0, |v| v.0), u64::from(n));
    }
    Ok(())
}

#[test]
fn standard_ranking_preserves_small_differences_at_cuts_and_readout()
-> Result<(), Box<dyn std::error::Error>> {
    // Neither the distant leader nor the common log prior can erase
    // a difference. The cap applies only to the final recommendation.
    let cases = [
        (1, 12, [5u32, 1, 5, 1], 0),
        (2, 2, [1, 1, 0, 0], 1),
        (3, 4, [2, 2, 0, 0], 0),
        (3, 5, [2, 3, 0, 0], 1),
        (4, 2, [1, 1, 0, 0], 1),
        // Both affine scores overflow in the single-precision tree.
        (5, 2, [1, 1, 0, 0], 1),
    ];
    let roots = cases.map(|(state, budget, _, _)| Root {
        budget: Some(budget),
        ..Root::new(state)
    });
    let check = |rows: &[Outcome]| {
        assert_eq!(rows.len(), cases.len());
        for (row, (_, _, visits, winner)) in rows.iter().zip(cases) {
            assert_eq!(row.visits, visits);
            assert_eq!(row.action, Some(winner));
        }
        assert_eq!(rows[1].improved, [0.5, 0.5, 0., 0.]);
    };
    let table = bandits()?;
    let narrow = table.to_f32()?;
    for reconsider in [false, true] {
        let cfg = Config {
            budget: 12,
            reconsider,
            root_scale_limit: std::num::NonZeroU32::new(1),
            ..Config::default()
        };
        for (state, budget, visits, winner) in cases {
            check_graph(&table, Config { budget, ..cfg }, state, visits, winner)?;
        }
        for max_depth in [None, Some(1)] {
            let cfg = Config { max_depth, ..cfg };
            check(&table.search(&roots, cfg)?);
            check(&narrow.search(&roots, cfg)?);
            #[cfg(feature = "cuda")]
            {
                check(&table.cuda(0).search(&roots, cfg)?);
                check(&narrow.cuda(0).search(&roots, cfg)?);
            }
        }
    }
    Ok(())
}

#[test]
fn gumbel_ranks_round_the_bonus_on_the_minimum_based_range()
-> Result<(), Box<dyn std::error::Error>> {
    let table = bandits()?;
    let narrow = table.to_f32()?;
    for reconsider in [false, true] {
        let cfg = Config {
            budget: 12,
            transform: Transform::Gumbel,
            reconsider,
            ..Config::default()
        };
        let visits = [5, 1, 5, 1];
        // 2^-55 in f64 and 2^-26 in f32 both survive the rounded
        // addition to log(1/4). Subtracting 1 first erases both.
        check_graph(&table, cfg, 1, visits, 0)?;
        check_graph(&table, cfg, 6, visits, 0)?;
        let wide = [Root::new(1)];
        let small = [Root::new(6)];
        assert_eq!(table.search(&wide, cfg)?[0].visits, visits);
        assert_eq!(narrow.search(&small, cfg)?[0].visits, visits);
        #[cfg(feature = "cuda")]
        {
            assert_eq!(table.cuda(0).search(&wide, cfg)?[0].visits, visits);
            assert_eq!(narrow.cuda(0).search(&small, cfg)?[0].visits, visits);
        }
    }
    Ok(())
}

#[test]
fn an_equal_large_q_preserves_the_perturbed_prior_at_readout() -> Result<(), Error> {
    let roots = (0..32)
        .flat_map(|seed| {
            [0, 2].map(|budget| Root {
                budget: Some(budget),
                seed: Some(seed),
                ..Root::new(4)
            })
        })
        .collect::<Vec<_>>();
    let cfg = Config {
        budget: 2,
        gumbel_scale: 4.,
        ..Config::default()
    };
    let check = |rows: &[Outcome]| {
        let mut seen = [false; 2];
        assert_eq!(rows.len(), roots.len());
        for pair in rows.as_chunks::<2>().0 {
            // The common return rounds away both log priors and their
            // noise in an ordinary sum. The original order must survive.
            assert_eq!(pair[0].action, pair[1].action);
            assert_eq!(pair[1].visits, [1, 1, 0, 0]);
            assert_eq!(pair[0].improved, pair[1].improved);
            seen[pair[1].action.unwrap()] = true;
        }
        assert_eq!(seen, [true, true]);
    };
    let table = bandits()?;
    let narrow = table.to_f32()?;
    check(&table.search(&roots, cfg)?);
    check(&narrow.search(&roots, cfg)?);
    #[cfg(feature = "cuda")]
    {
        check(&table.cuda(0).search(&roots, cfg)?);
        check(&narrow.cuda(0).search(&roots, cfg)?);
    }
    Ok(())
}
