use crate::sampled::{Error, RootSchedule, Scenarios, Tree, TreeConfig, Widening};
use crate::utility::Backup;
use std::num::NonZeroU32;

fn config(width: u32, budget: u32, initial: u32) -> TreeConfig {
    TreeConfig {
        simulations: budget,
        actions: Widening::Fixed(NonZeroU32::new(width).unwrap()),
        outcomes: Widening::Always,
        schedule: RootSchedule {
            initial_rounds: initial,
            scenarios: Scenarios::Shared,
        },
        ..TreeConfig::default()
    }
}

fn draw(tree: &mut Tree<(), usize>) -> Option<(usize, u64)> {
    tree.try_request::<Error>(|_, slot, _| Ok(slot))
        .unwrap()
        .map(|r| (r.action, r.seed))
}

fn score(tree: &mut Tree<(), usize>, reward: f64) {
    tree.resolve(
        Backup {
            reward,
            discount: 0.,
        },
        0.,
        None,
    )
    .unwrap();
}

#[test]
fn every_budget_keeps_counts_and_uses_only_survivors_for_selection() {
    for width in 1..=13 {
        for minimum in 1..=width {
            for budget in width..=width * 5 {
                let mut tree =
                    Tree::new_halving((), config(width, budget, 1), 445, minimum).unwrap();
                assert!(tree.finalists().is_none());
                let mut seen = vec![vec![]; width as usize];
                while let Some((slot, seed)) = draw(&mut tree) {
                    assert_eq!(draw(&mut tree), Some((slot, seed)));
                    seen[slot].push(seed);
                    score(&mut tree, slot as f64);
                }
                let result = tree.finalists().unwrap();
                assert_eq!(result.root(), &tree.outcome().unwrap());
                assert_eq!(result.root().policy.len(), width as usize);
                assert_eq!(tree.completed(), budget);
                assert_eq!(tree.samples(), budget);
                let survivors = result.retained();
                let keep = survivors.policy.len();
                assert!(keep >= minimum as usize);
                assert_eq!(
                    result.slots(),
                    &(width as usize - keep..width as usize).collect::<Vec<_>>()
                );
                let counts = survivors.policy.iter().map(|m| m.visits);
                let low = counts.clone().min().unwrap();
                let high = counts.max().unwrap();
                assert!(high - low <= 1);
                let mass = survivors.policy.iter().map(|m| m.probability).sum::<f64>();
                assert!((mass - 1.).abs() < 1e-14);
                let longest = seen.iter().max_by_key(|s| s.len()).unwrap();
                for (m, seeds) in result.root().policy.iter().zip(&seen) {
                    assert_eq!(seeds.len(), m.visits as usize);
                    assert!(longest.starts_with(seeds));
                    assert_eq!(m.mean, m.action as f64);
                }
            }
        }
    }
}

#[test]
fn a_short_last_round_cannot_reinstate_an_eliminated_candidate() {
    let mut tree = Tree::new_halving((), config(6, 13, 2), 17, 3).unwrap();
    for i in 0..12 {
        let (slot, _) = draw(&mut tree).unwrap();
        assert_eq!(slot, i % 6);
        score(&mut tree, slot as f64);
    }
    let (extra, _) = draw(&mut tree).unwrap();
    assert!(extra >= 3);
    score(&mut tree, -100.);
    assert_eq!(draw(&mut tree), None);
    let snapshot = tree.finalists().unwrap();
    assert_eq!(snapshot.slots(), [3, 4, 5]);
    assert!(snapshot.root().policy[extra].mean < snapshot.root().policy[2].mean);
    assert_eq!(
        snapshot
            .retained()
            .policy
            .iter()
            .map(|x| x.visits)
            .sum::<u32>(),
        7
    );
    tree.extend_to(18);
    while let Some((slot, _)) = draw(&mut tree) {
        assert!(slot >= 3);
        score(&mut tree, -100.);
    }
    let completed = tree.finalists().unwrap();
    assert_eq!(completed.slots(), snapshot.slots());
    assert!(completed.retained().policy.iter().all(|m| m.visits == 4));
}

#[test]
fn signed_zero_ties_use_the_seed_and_do_not_starve_later_slots() {
    let run = |seed| {
        let mut tree = Tree::new_halving((), config(4, 6, 1), seed, 2).unwrap();
        while let Some((i, _)) = draw(&mut tree) {
            score(&mut tree, if i % 2 == 0 { 0. } else { -0. });
        }
        tree.finalists().unwrap()
    };
    let mut count = [0; 4];
    for seed in 0..512 {
        let selected = run(seed);
        assert_eq!(selected, run(seed));
        for &i in selected.slots() {
            count[i] += 1;
        }
    }
    assert!(count.into_iter().all(|n| (195..315).contains(&n)));
}

#[test]
fn halving_requires_a_feasible_menu_and_full_initial_coverage() {
    let cfg = config(5, 10, 2);
    for (c, k) in [
        (cfg, 0),
        (cfg, 6),
        (config(5, 9, 2), 2),
        (TreeConfig::default(), 13),
        (
            TreeConfig {
                actions: Widening::Always,
                ..config(5, 5, 1)
            },
            1,
        ),
        (config(u32::MAX, u32::MAX, 2), 1),
    ] {
        assert_eq!(c.check_halving(k), Err(Error::InvalidConfig));
    }
    assert_eq!(cfg.check_halving(5), Ok(()));
    assert_eq!(config(u32::MAX, u32::MAX, 1).check_halving(2), Ok(()));
}

fn adaptive(budget: u32, initial: u32) -> TreeConfig {
    TreeConfig {
        actions: Widening::Sqrt,
        ..config(1, budget, initial)
    }
}

#[test]
fn sqrt_halving_respects_the_budget_and_rejects_unaffordable_floors() {
    for (budget, initial, width) in [
        (1, 1, 1),
        (2, 2, 1),
        (9, 1, 3),
        (10, 1, 4),
        (10, 4, 2),
        (65535_u32.pow(2), 1, 65535),
        (u32::MAX, 1, 65536),
        (u32::MAX, u32::MAX, 1),
    ] {
        let cfg = adaptive(budget, initial);
        for k in [1, width] {
            let mut rounds = cfg.halving_rounds(k).unwrap();
            let (m, n) = rounds.next().unwrap();
            assert_eq!(m, width);
            assert!(n >= m * initial);
            assert_eq!(n + rounds.map(|(_, n)| n).sum::<u32>(), budget);
        }
        assert_eq!(cfg.check_halving(width + 1), Err(Error::InvalidConfig));
    }
    for cfg in [
        adaptive(0, 1),
        adaptive(1, 0),
        adaptive(1, 2),
        TreeConfig {
            max_depth: 0,
            ..adaptive(9, 1)
        },
        TreeConfig {
            exploration: f64::NAN,
            ..adaptive(9, 1)
        },
    ] {
        assert_eq!(cfg.check_halving(1), Err(Error::InvalidConfig));
    }
    assert_eq!(adaptive(10, 2).check(), Err(Error::InvalidConfig));
}

#[test]
fn sqrt_halving_freezes_the_menu_even_when_extended_before_the_first_visit() {
    for (budget, initial, width) in [(2, 2, 1), (10, 4, 2), (16, 1, 4), (17, 2, 5)] {
        for minimum in 1..=width {
            let mut auto = Tree::new_halving((), adaptive(budget, initial), 42, minimum).unwrap();
            let fixed = config(width, budget, initial);
            let mut manual = Tree::new_halving((), fixed, 42, minimum).unwrap();
            for more in [budget + 15, budget + 41] {
                auto.extend_to(more);
                manual.extend_to(more);
                while let Some((slot, seed)) = draw(&mut manual) {
                    assert_eq!(draw(&mut auto), Some((slot, seed)));
                    let reward = (slot % 3) as f64;
                    score(&mut auto, reward);
                    score(&mut manual, reward);
                }
                assert!(draw(&mut auto).is_none());
                assert_eq!(auto.finalists(), manual.finalists());
                assert_eq!(auto.policy().count(), width as usize);
            }
        }
    }
}

#[test]
fn only_the_halving_root_freezes_its_sqrt_width() {
    let cfg = TreeConfig {
        outcomes: Widening::ONE,
        ..adaptive(16, 1)
    };
    let mut tree = Tree::new_halving(false, cfg, 0, 4).unwrap();
    while let Some(req) = tree.try_request::<Error>(|_, slot, _| Ok(slot)).unwrap() {
        let root = !*req.state;
        let edge = Backup {
            reward: 0.,
            discount: f64::from(root),
        };
        tree.resolve(edge, 0., root.then_some(true)).unwrap();
    }
    // Four root actions, each with three revisits. The child opens two
    // actions, then reuses one. Freezing all widths would open a third.
    assert_eq!(tree.completed(), 16);
    assert_eq!(tree.samples(), 4 + 4 * 2);
    assert_eq!(tree.outcome().unwrap().edges, 4 + 4 * 2);
}

#[test]
fn replays_of_cached_outcomes_count_toward_phase_quotas() {
    let cfg = TreeConfig {
        outcomes: Widening::ONE,
        ..config(8, 48, 2)
    };
    let mut tree = Tree::new_halving((), cfg, 400, 2).unwrap();
    while let Some((slot, _)) = draw(&mut tree) {
        score(&mut tree, slot as f64);
    }
    assert_eq!(tree.samples(), 8);
    assert_eq!(tree.completed(), 48);
    assert_eq!(tree.finalists().unwrap().slots(), [6, 7]);
}

#[test]
fn an_easy_extra_scenario_changes_raw_ranking_but_not_the_paired_choice() {
    let mut tree = Tree::new_halving((), config(4, 6, 1), 11, 4).unwrap();
    while let Some((slot, _)) = draw(&mut tree) {
        let weather = if tree.completed() >= 4 { 100. } else { 0. };
        score(&mut tree, slot as f64 + weather);
    }
    let results = tree.finalists().unwrap();
    assert_eq!(results.best_paired_slot(), Ok(3));
    let raw = results.retained();
    let paired = results.paired_estimates().unwrap();
    assert_eq!(
        raw.policy.iter().map(|m| m.mean).collect::<Vec<_>>(),
        [50., 51., 2., 3.]
    );
    assert_eq!(
        paired.policy.iter().map(|m| m.mean).collect::<Vec<_>>(),
        [0., 1., 2., 3.]
    );
    for (row, expected) in [(&raw, 1), (&paired, 3)] {
        let target = row.targets_with(crate::root::Rule::GREEDY).unwrap();
        assert_eq!(
            target.policy.iter().find(|x| x.1 == 1.).unwrap().0,
            expected
        );
    }
    assert_eq!(results.root(), &raw);
    // A later complete round must use all returns without a correction.
    tree.extend_to(8);
    while let Some((slot, _)) = draw(&mut tree) {
        score(&mut tree, slot as f64 + 100.);
    }
    let all = tree.finalists().unwrap();
    assert_eq!(all.paired_estimates().unwrap(), all.retained());
    assert_eq!(results.paired_estimates().unwrap(), paired);
}

#[test]
fn pairing_keeps_the_new_difference_and_handles_extreme_common_offsets() {
    for (extra, want) in [
        ([106., 98.], [2.5, -0.5, 2.]),
        ([f64::MAX, f64::MAX], [0.5, 1.5, 2.]),
    ] {
        let mut tree = Tree::new_halving((), config(3, 5, 1), 15, 3).unwrap();
        for x in [0., 2., 2., extra[0], extra[1]] {
            draw(&mut tree).unwrap();
            score(&mut tree, x);
            if tree.completed() == 4 {
                // A lone new observation has no contrast.
                assert_eq!(
                    tree.finalists().unwrap().paired_estimates().unwrap().policy[0].mean,
                    0.
                );
            }
        }
        let paired = tree.finalists().unwrap().paired_estimates().unwrap();
        assert_eq!(
            paired.policy.iter().map(|m| m.mean).collect::<Vec<_>>(),
            want
        );
    }
}

#[test]
fn unmatched_draws_and_overflowing_effects_are_explicit_errors() {
    for (scenarios, outcomes) in [
        (Scenarios::BySlot, Widening::Always),
        (Scenarios::Sequential, Widening::Always),
        (Scenarios::Shared, Widening::ONE),
    ] {
        let mut c = config(4, 6, 1);
        c.schedule.scenarios = scenarios;
        c.outcomes = outcomes;
        let mut tree = Tree::new_halving((), c, 21, 4).unwrap();
        while draw(&mut tree).is_some() {
            score(&mut tree, 1.);
        }
        let results = tree.finalists().unwrap();
        assert_eq!(results.paired_estimates(), Err(Error::InvalidConfig));
        assert_eq!(results.best_paired_slot(), Err(Error::InvalidConfig));
    }
    let mut tree = Tree::new_halving((), config(4, 6, 1), 21, 4).unwrap();
    for x in [1., 1., 0., 0., 1., -1.] {
        draw(&mut tree).unwrap();
        score(&mut tree, x * f64::MAX);
    }
    let results = tree.finalists().unwrap();
    assert_eq!(results.paired_estimates(), Err(Error::InvalidUtility));
    assert_eq!(results.best_paired_slot(), Err(Error::InvalidUtility));
}

#[test]
fn a_failed_stream_cannot_change_scores_or_the_last_paired_round() {
    use super::{HalvingBudget, HalvingRoot};
    let budget = HalvingBudget {
        episodes: 7,
        initial_rounds: 1,
        finalists: 3,
    };
    let search = || HalvingRoot::new(vec![0, 1, 2], 7, budget).unwrap();
    let run = |mut root: HalvingRoot<_>| {
        while let Some(req) = root.next_request() {
            root.submit(req, &vec![req.slot as f64; req.episodes])
                .unwrap();
        }
        root.finish().unwrap()
    };
    let mut root = search();
    let request = root.requests().find(|r| r.episodes == 3).unwrap();
    let observe = |root: &mut HalvingRoot<_>, input: Vec<_>| {
        // Do not convey the exact length in the size hint.
        root.try_submit(request, input.into_iter().filter(|_| true))
    };
    for n in [2, 4] {
        assert_eq!(
            observe(&mut root, vec![Ok(111.); n]),
            Err(Error::InvalidConfig)
        );
    }
    let mut input = [Ok(3.), Err(Error::NoActions), Ok(-7.)].into_iter();
    assert_eq!(root.try_submit(request, &mut input), Err(Error::NoActions));
    assert_eq!(input.next(), Some(Ok(-7.)));
    assert_eq!(root.completed(), 0);
    let replies = (0..3).map(|_| Ok(request.slot as f64));
    root.try_submit::<Error>(request, replies).unwrap();
    let stale =
        std::iter::from_fn(|| -> Option<Result<f64, Error>> { panic!("polled a stale request") });
    assert_eq!(root.try_submit(request, stale), Err(Error::NoRequest));
    let recovered = run(root);
    let fresh = run(search());
    assert_eq!(recovered, fresh);
    assert_eq!(recovered.best_paired_slot(), Ok(2));
}
