//! A full action report gives an independent reference for training targets.

mod _valued;
use _valued::compare_valued;

use crate::_testing::dice::{Dice, RISKY};
use crate::_testing::othello::Othello;
use crate::_testing::{Bounded, Hashed, Uniform, legal};
use crate::alloc::mixed_value_wide;
use crate::game::{Game, Utility, ZeroSum};
use crate::search::_store::Kind;
use crate::search::_tests::run;
use crate::search::{
    Config, Environment, Interior, Outcome, Pruning, Search, Spec, Statistics, Transform,
};

// Use the extrema of the full report as an independent check of constant coordinates. For every varying coordinate keep the original ordered dot product, including its rounding.
fn dense_mean<U: Utility>(rows: impl Iterator<Item = (f64, U)> + Clone) -> U {
    let ordered = rows
        .clone()
        .fold(U::zero(), |v, (p, q)| v.plus_scaled(q, p));
    U::from_coordinates(|p| {
        let (low, high) = rows
            .clone()
            .filter(|(w, _)| *w > 0.)
            .map(|(_, q)| q.of(p))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            });
        if low == high { low } else { ordered.of(p) }
    })
}

fn reference<G: Environment>(out: &Outcome<'_, G>) -> Option<G::Utility> {
    let s = out.search;
    let root = s.store.node(s.root)?;
    match root.kind {
        Kind::Terminal => return Some(root.eval),
        Kind::Awaiting => return None,
        Kind::Decision | Kind::Chance => {}
    }
    let actions = out.actions();
    if !actions.iter().any(|a| a.improved > 0.0) {
        return None;
    }
    if root.kind == Kind::Chance {
        let known = actions.iter().filter_map(|a| Some((a.improved, a.value?)));
        let mass: f64 = known.clone().map(|(p, _)| p).sum();
        if mass <= 0.0 {
            return out.evaluation();
        }
        return Some(dense_mean(known.map(|(p, q)| (p / mass, q))));
    }
    let mut pruning = Pruning::default();
    s.prune_into(s.root, true, &mut pruning);
    let missing = G::Utility::from_coordinates(|p| {
        let edges = (0..root.len).zip(&actions).filter_map(|(e, a)| {
            if s.excluded(e) || pruning.pruned.binary_search(&e).is_ok() {
                return None;
            }
            let (visits, _) = out.edge_visits(e);
            let prior = if s.spec.root == crate::search::RootPolicy::Interior
                && matches!(s.config.interior, Interior::Uct { .. })
            {
                1. / s.root_support_len() as f64
            } else {
                s.search_prior(s.root, e, true)
            };
            Some((prior, visits, a.value?.of(p)))
        });
        mixed_value_wide(root.eval.of(p), edges)
    });
    Some(dense_mean(
        actions
            .iter()
            .map(|a| (a.improved, a.value.unwrap_or(missing))),
    ))
}

fn compare<G: Environment>(s: &Search<G>) {
    let out = s.outcome();
    let targets = out.training_targets();
    assert_eq!(targets.policy, out.improved_policy());
    assert_eq!(targets.value, out.policy_value());
    assert_eq!(targets.value, reference(&out));
    compare_valued(&out);
}

#[test]
fn targets_match_full_reports_with_masks_reuse_and_multiple_rules() {
    let game = Othello::new();
    let moves = legal(&game);
    for transform in [Transform::Gumbel, Transform::Standardized] {
        for interior in [
            Interior::Tracking,
            Interior::Regularized,
            Interior::Uct { c: 1.0 },
        ] {
            let mut s = Search::new(
                game,
                Config {
                    variance: true,
                    transform,
                    interior,
                    ..Config::default()
                },
            );
            compare(&s);
            for budget in [0, 1, 32, 127] {
                s.begin(Spec {
                    statistics: Statistics::Keep,
                    exclude: if budget == 32 {
                        moves.to_vec()
                    } else {
                        vec![moves[1]]
                    },
                    ..Spec::halving(budget)
                })
                .unwrap();
                run(&mut s, 4, &mut Hashed);
                compare(&s);
            }
        }
    }
}

#[test]
fn targets_cover_chance_bounds_and_terminals() {
    let mut search = Search::new(Bounded(Dice::new(3)), Config::default());
    search.begin(Spec::halving(256)).unwrap();
    run(&mut search, 2, &mut Uniform);
    compare(&search);
    search.advance(RISKY).unwrap();
    assert_eq!(
        search.outcome().audit_action(RISKY, |_| Some(true)),
        Err(crate::root::Error::NoDecision)
    );
    for budget in [0, 1, 64] {
        search.begin(Spec::halving(budget)).unwrap();
        run(&mut search, 1, &mut Uniform);
        compare(&search);
    }
    let mut game = crate::_testing::tictactoe::TicTacToe::default();
    for cell in [0, 3, 1, 4, 2] {
        game.play(cell);
    }
    let terminal = Search::new(game, Config::default());
    compare(&terminal);
    let target = terminal.outcome().training_targets();
    assert_eq!(target.value, Some(ZeroSum(1.0)));
    assert!(target.policy.is_empty());
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn throughput_of_combined_training_targets() {
    use crate::root::{BranchRule, PriorUpdate, Rule, Target};
    use crate::search::_throughput::measure_targets;

    measure_targets("combined", |out, _| {
        std::hint::black_box(out.training_targets());
    });
    for (name, rule) in [
        ("visits", BranchRule::from(Rule::Visits)),
        ("prior", PriorUpdate::new(1.).into()),
    ] {
        measure_targets(name, |out, _| {
            std::hint::black_box(out.targets_with_cost(rule).unwrap());
        });
        measure_targets(&format!("report_{name}"), |out, _| {
            std::hint::black_box(out.evaluate_tree(Target::from(rule)).unwrap());
        });
    }
    measure_targets("audit", |out, chosen| {
        std::hint::black_box(out.audit_action(chosen, |&a| Some(a == 4095)).unwrap());
    });
}

#[test]
fn one_action_reuses_the_target_completion_even_before_its_first_visit() {
    let game = Othello::new();
    let moves = legal(&game);
    let mut tree = Search::new(game, Config::default());
    assert!(tree.outcome().action_estimate(moves[0]).is_none());
    assert!(tree.outcome().action_estimates().is_none());
    for budget in [0, 1, 16] {
        tree.begin(Spec {
            exclude: vec![moves[1]],
            ..Spec::halving(budget)
        })
        .unwrap();
        run(&mut tree, 1, &mut Hashed);
        let out = tree.outcome();
        let policy_value = out.policy_value().unwrap();
        let records = out.action_estimates().unwrap();
        assert_eq!(records.len(), moves.len() - 1);
        for &(action, estimate) in &records {
            assert_ne!(action, moves[1]);
            assert_eq!(Some(estimate), out.action_estimate(action));
        }
        let labels = out.training_targets();
        let mut mean = ZeroSum(0.);
        for report in out.actions() {
            let estimate = out.action_estimate(report.action).unwrap();
            assert_eq!(
                Some(estimate.probability),
                labels.probability_of(crate::root::Selection::Sample, |a| *a == report.action)
            );
            assert_eq!(estimate.value, policy_value);
            if let Some(known) = report.value {
                assert_eq!(estimate.q, known);
            }
            mean = mean.plus_scaled(estimate.q, report.improved);
        }
        assert_eq!(mean, policy_value);
        assert_eq!(out.action_estimate(moves[1]).unwrap().probability, 0.);
        assert!(out.action_estimate(u8::MAX).is_none());
    }
    let first = moves[0];
    tree.begin(Spec {
        exclude: moves,
        ..Spec::halving(5)
    })
    .unwrap();
    run(&mut tree, 1, &mut Hashed);
    assert!(tree.outcome().action_estimate(first).is_none());
    assert!(tree.outcome().action_estimates().is_none());
    let mut chance = Dice::new(3);
    chance.play(RISKY);
    let mut dice = Search::new(chance, Config::default());
    dice.begin(Spec::halving(8)).unwrap();
    run(&mut dice, 1, &mut Uniform);
    assert!(dice.outcome().action_estimate(0).is_none());
    assert!(dice.outcome().action_estimates().is_none());
}

#[test]
fn stored_root_reads_match_labels_and_replay_including_unvisited_actions() {
    use crate::root::{PriorUpdate, PriorValue, Rule, Target};
    let game = Othello::new();
    let moves = legal(&game);
    let mut tree = Search::new(game, Config::default());
    for budget in [0, 1, 8, 32] {
        tree.begin(Spec {
            exclude: vec![moves[1]],
            ..Spec::halving(budget)
        })
        .unwrap();
        run(&mut tree, 1, &mut Hashed);
        let out = tree.outcome();
        let row = out.evaluate_tree(Target::Improved).unwrap();
        assert_eq!(row.targets(), out.training_targets());
        for &a in &moves {
            assert_eq!(row.estimate(Some(a)).ok(), out.action_estimate(a));
        }
        if let Some(rec) = out.recommended_targets() {
            let fixed = out.evaluate_tree(Target::Recommended).unwrap();
            assert_eq!(fixed.targets(), rec);
            assert!(fixed.estimate(Some(moves[1])).is_err());
            for &(a, p) in &rec.policy {
                let estimate = fixed.estimate(Some(a)).unwrap();
                assert_eq!(estimate.probability, p);
                assert_eq!(Some(estimate.value), rec.value);
                assert_eq!(estimate.q, out.action_estimate(a).unwrap().q);
            }
        }
        for rule in [
            crate::root::BranchRule::from(Rule::Visits),
            Rule::Boltzmann(0.5).into(),
            PriorUpdate::new(2.).with_value(PriorValue::Transfer).into(),
        ] {
            assert_eq!(
                out.evaluate_tree(Target::from(rule))
                    .map(|r| (r.targets(), r.cost())),
                out.targets_with_cost(rule)
            );
        }
    }
}

#[test]
fn unsupported_charges_fail_even_on_a_single_edge_with_zero_cost() {
    use crate::root::{Error, PriorUpdate, PriorValue, Rule, Target, TreePolicy};
    use crate::search::{TreeReader, TreeSelector};
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(1)).unwrap();
    run(&mut search, 1, &mut Hashed);
    let out = search.outcome();
    let soft = PriorUpdate::new(0.).with_value(PriorValue::Soft);
    let paid = soft.with_value(PriorValue::Transfer);
    let reject = |reader: Target| {
        assert_eq!(reader.check_utility::<ZeroSum>(), Err(Error::InvalidRule));
        assert_eq!(reader.check_utility::<f64>(), Ok(()));
        assert_eq!(out.evaluate_tree(reader).unwrap_err(), Error::InvalidRule);
    };
    reject(soft.into());
    for tree in [
        TreePolicy::new(soft, Rule::Argmax).into(),
        crate::root::TreeReadout::prior(Rule::Argmax, soft),
    ] {
        assert_eq!(out.evaluate_tree(tree).unwrap_err(), Error::InvalidRule);
    }
    let rank = TreeSelector::new([soft.into()], Rule::Argmax, |_| panic!("ran scorer"));
    assert_eq!(out.evaluate_tree(rank).unwrap_err(), Error::InvalidRule);
    assert!(
        out.evaluate_tree(TreePolicy::new(paid, Rule::Argmax))
            .is_ok()
    );
    assert!(out.evaluate_tree(Target::Prior(paid)).is_ok());
}

#[test]
fn decision_audits_skip_masked_visits_on_reused_trees() {
    use crate::root::{DecisionGrade, Error};

    let game = Othello::new();
    let moves = legal(&game);
    let mut s = Search::new(game, Config::default());
    s.begin(Spec::halving(64)).unwrap();
    run(&mut s, 2, &mut Hashed);
    let label = |a: &_| Some(*a == moves[0]);
    assert_eq!(
        s.outcome().audit_action(moves[0], label).unwrap().grade,
        DecisionGrade::Hit
    );
    s.begin(Spec {
        statistics: Statistics::Keep,
        exclude: vec![moves[0]],
        ..Spec::halving(0)
    })
    .unwrap();
    run(&mut s, 2, &mut Hashed);
    let out = s.outcome();
    assert!(
        out.actions()
            .iter()
            .any(|a| a.action == moves[0] && a.visits > 0)
    );
    assert_eq!(out.audit_action(moves[0], label), Err(Error::NoVisits));
    let audit = out
        .audit_action(moves[1], |a| (*a != moves[0]).then_some(false))
        .unwrap();
    assert_eq!(audit.grade, DecisionGrade::Unseen);
    assert!(!audit.can_hit());
}
