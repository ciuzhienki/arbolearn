//! Public planner decisions against searches with every omitted slot explicitly excluded.

use arbolearn::rl::planning::{Play, Target};
use arbolearn::rl::{
    ActionEvaluator, ActionQuery, BatchError, BatchInput, BatchPolicy, Decision, Discrete,
    reanalyze,
};
use arbolearn::rng::Rng;
use arbolearn::root::PriorUpdate;
use arbolearn_device::{Config, Edge, Error, Outcome, Planner, Root, RootPolicy, State, Table};

#[cfg(feature = "cuda")]
#[path = "menus/cuda.rs"]
mod cuda;

type Menu = Discrete<usize, usize>;

fn state() -> State {
    // The 32 ordinary weights sum to one in slot order. Slot 31 stands out only in f64, and slot 39 stays positive but subnormal in f32.
    State {
        player: 0,
        chance: false,
        value: vec![0.5],
        actions: (0..40)
            .map(|a| {
                (!matches!(a, 1 | 6)).then(|| Edge {
                    child: 0,
                    discount: 0.95,
                    reward: vec![f64::from(a) / 40.],
                    prior: match a {
                        2 => -0.,
                        4 | 5 | 7 | 8 => 0.,
                        31 => (1. + f64::EPSILON) / 32.,
                        39 => 2f64.powi(-135),
                        _ => 1. / 32.,
                    },
                })
            })
            .collect(),
    }
}

fn menu(omit: Option<usize>) -> Menu {
    let slots = (0..40)
        .rev()
        .filter(|&a| !matches!(a, 1 | 6) && Some(a) != omit);
    Menu::new(0, slots.collect::<Vec<_>>())
}

fn config(gumbel_scale: f64) -> Config {
    Config {
        budget: 37,
        gumbel_scale,
        seed: 19,
        ..Config::default()
    }
}

fn seeds(rows: &[Menu]) -> impl Iterator<Item = (u64, &Menu)> {
    rows.iter().enumerate().map(|(i, o)| (71 + i as u64, o))
}

fn explicit(rows: &[Menu], cfg: Config) -> Vec<Root> {
    seeds(rows)
        .map(|(seed, obs)| Root {
            exclude: (0..40).filter(|a| !obs.actions.contains(a)).collect(),
            seed: (cfg.gumbel_scale > 0.).then(|| Rng::new(seed).next_u64() ^ cfg.seed),
            ..Root::new(obs.state)
        })
        .collect()
}

// Observe each lane before reanalyze drops the batch, including on rejection.
struct Watch<'a> {
    planner: Planner<'a>,
    noisy: bool,
}

impl<'a> Watch<'a> {
    fn new(table: &'a Table, cfg: Config, play: Play) -> Self {
        let mut planner = table.planner(cfg);
        planner.play = play;
        Self {
            planner,
            noisy: cfg.gumbel_scale > 0.,
        }
    }
}

impl BatchPolicy<Menu> for Watch<'_> {
    type Action = usize;
    type Info = Outcome;
    type Error = Error;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Menu>],
    ) -> Result<Vec<Decision<usize, Outcome>>, Error> {
        let mut saved: Vec<_> = inputs.iter_mut().map(|r| r.parts().1.clone()).collect();
        let result = self.planner.act_batch(inputs);
        if let Ok(choices) = &result {
            for (rng, choice) in saved.iter_mut().zip(choices) {
                if self.noisy {
                    rng.next_u64();
                }
                let out = &choice.info;
                let draw = self.planner.play.draw_slot(out.action, &out.improved, rng);
                assert_eq!(draw.map(|(a, _)| a), Some(choice.action));
            }
        }
        for (input, expected) in inputs.iter_mut().zip(saved) {
            assert_eq!(*input.parts().1, expected);
        }
        result
    }
}

#[test]
fn repeated_sparse_states_keep_masks_visits_and_lane_streams() -> Result<(), Error> {
    let sparse = |slots: &[usize]| {
        let mut row = state();
        for (a, edge) in row.actions.iter_mut().enumerate() {
            if !slots.contains(&a) {
                *edge = None;
            }
        }
        row
    };
    let table = Table::new(&[sparse(&[]), sparse(&[2, 4, 31]), sparse(&[2, 5, 7, 8])])?;
    let cfg = Config {
        budget: 64,
        root: Some(RootPolicy::Halving { candidates: 40 }),
        ..config(0.)
    };
    // A table with three states lets nine full menus share two solves. Explicit exclusions force one solve per row.
    let pair = [Menu::new(2, [8, 2, 7, 5]), Menu::new(1, [4, 31, 2])];
    let mut rows: Vec<_> = pair.into_iter().cycle().take(9).collect();
    rows[2].actions.reverse();
    for restricted in [false, true] {
        if restricted {
            rows[3] = Menu::new(1, [2, 4]);
            rows[8] = Menu::new(2, [5, 7, 2]);
        }
        let expected = table.search(&explicit(&rows, cfg), cfg)?;
        for play in [Play::Recommended, Play::Improved] {
            let got = reanalyze(&mut Watch::new(&table, cfg, play), seeds(&rows)).unwrap();
            assert!(got.iter().map(|r| &r.info).eq(&expected));
        }
        for (obs, out) in rows.iter().zip(expected) {
            // Only 31 has positive mass in state 1. The other menus get uniform weights at table construction or after exclusion.
            let support: &[usize] = if obs.actions.contains(&31) {
                &[31]
            } else {
                &obs.actions
            };
            assert_eq!(out.visits.iter().sum::<u32>(), cfg.budget);
            for (a, &n) in out.visits.iter().enumerate() {
                assert_eq!(n > 0, support.contains(&a), "state {}, slot {a}", obs.state);
            }
        }
    }
    Ok(())
}

#[test]
fn prior_labels_sampling_and_rejections_keep_the_original_lanes() -> Result<(), Error> {
    let row = state();
    let mut chance = row.clone();
    chance.chance = true;
    let table = Table::new(&[row.clone(), chance])?;
    let cfg = config(0.875);
    let update = PriorUpdate::new(0.7);
    let mut watch = Watch::new(&table, cfg, Play::Improved);
    watch.planner.target = Target::Prior(update);
    let full = menu(None);
    let strict = menu(Some(4));
    let priors: Vec<_> = row
        .actions
        .iter()
        .map(|e| e.as_ref().map_or(-1., |e| e.prior))
        .collect();
    for rows in [
        vec![full.clone(); 4],
        vec![full.clone(), strict.clone(), menu(Some(31)), full.clone()],
    ] {
        let choices = reanalyze(&mut watch, seeds(&rows)).unwrap();
        let roots = explicit(&rows, cfg);
        let baseline = table.search(&roots, cfg)?;
        assert_eq!(choices.len(), baseline.len());
        for ((got, mut want), root) in choices.iter().zip(baseline).zip(roots) {
            let mut prior = priors.clone();
            for a in root.exclude {
                prior[a] = -1.;
            }
            update
                .write_visited_rows_with_cost(
                    0,
                    &want.qvalues,
                    &want.visits,
                    &prior,
                    &mut want.improved,
                    &mut want.policy_value,
                )
                .unwrap();
            assert_eq!(got.info, want);
        }
    }

    // A zero prior is legal until the caller removes that slot.
    let mut queries = [71, 72].map(|seed| ActionQuery {
        seed,
        observation: &full,
        action: Some(&4),
    });
    let planner = table.planner(cfg);
    let mut reader = planner.for_player(0);
    reader.evaluate_actions(&queries)?;
    queries[1].observation = &strict;
    assert_eq!(
        reader.evaluate_actions(&queries).err(),
        Some(Error::Root { row: 1 })
    );

    // A bad replacement can preserve the full menu's length.
    let replace = |slot| {
        let mut bad = full.clone();
        bad.actions[0] = slot;
        bad
    };
    for bad in [
        Menu::new(0, []),
        replace(0),
        replace(1),
        replace(40),
        Menu::new(1, [0]),
        Menu::new(2, [0]),
    ] {
        let batch = [full.clone(), strict.clone(), bad, full.clone()];
        assert_eq!(
            reanalyze(&mut watch, seeds(&batch)),
            Err(BatchError::Policy(Error::Root { row: 2 }))
        );
    }
    Ok(())
}
