use crate::_testing::{Tree, Uniform, dice::Dice, othello::Othello};
use crate::game::{Game, ZeroSum};
use crate::root::{
    ChanceBackup, Error, PriorUpdate, PriorValue, Rule, TreePolicy, TreeReadout, TreeRule,
};
use crate::search::{_tests::run, Config, Noise, Search, Spec};

mod ranking;

fn tree<G: Game<Utility = ZeroSum, Action = u8>>(game: G, n: u32) -> Search<G> {
    let mut search = Search::new(game, Config::default());
    start(&mut search, n, vec![]);
    search
}

fn start<G: Game<Action = u8, Utility = ZeroSum>>(
    search: &mut Search<G>,
    n: u32,
    exclude: Vec<u8>,
) {
    search
        .begin(Spec {
            noise: Noise::Zero,
            statistics: crate::search::Statistics::Keep,
            exclude,
            ..Spec::halving(n)
        })
        .unwrap();
    run(search, 1, &mut Uniform);
}

fn replay_rules() -> [TreeRule; 3] {
    let visits = TreeRule::from(Rule::Visits);
    [
        TreePolicy::PREDICTED.interior,
        visits.with_trace_decay(0.5),
        visits.with_trace_decay(0.),
    ]
}

fn compare<G: Game<Utility = ZeroSum, Action = u8>>(search: &Search<G>, missing_afterstate: bool) {
    let out = search.outcome();
    let original = out.training_targets();
    let [mut deep, mixed, shallow] = replay_rules();
    if out.revalue(deep) == Err(Error::NoDecision) {
        assert!(missing_afterstate);
        // Perfect-information dice supplies no afterstate prediction for an incompletely explored chance node.
        assert_eq!(out.revalue_many([mixed, deep]), Err(Error::NoDecision));
        deep.chance = ChanceBackup::Observed;
    }
    let regular = PriorUpdate::new(3.).with_value(PriorValue::Transfer);
    let reverse = PriorUpdate::reverse_kl(2.5).with_max_kl(0.02);
    let rules = [deep, regular.into(), mixed, reverse.into(), shallow, deep];
    let rows = out.revalue_many(rules).unwrap();
    assert_eq!(
        out.revalue_with_predictions(rules, |_, original| Ok(original))
            .unwrap(),
        rows
    );
    let edges = out
        .available_edges()
        .filter(|e| e.visits > 0)
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), edges.len());
    for (row, edge) in rows.iter().zip(edges) {
        assert_eq!(row.action, edge.action);
        assert_eq!(row.visits, edge.visits);
        assert_eq!(Some(row.estimate), edge.value());
    }
    let mut weights = Vec::new();
    for (i, rule) in rules.into_iter().enumerate() {
        let branches = out.revalue_with_priors(rule, &mut weights).unwrap();
        assert_eq!(rows.len(), branches.len());
        assert_eq!(rows.len(), weights.len());
        for ((row, b), &p) in rows.iter().zip(branches).zip(&weights) {
            assert_eq!(row.action, b.action);
            assert_eq!(row.visits, b.visits);
            assert_eq!(row.prior.to_bits(), p.to_bits());
            assert_eq!(row.values[i].0.to_bits(), b.value.0.to_bits());
        }
    }
    let policies = [
        TreePolicy::new(deep, Rule::Argmax).into(),
        TreeReadout::prior(deep, regular),
        TreeReadout::regularized(reverse),
        TreeReadout::prior(mixed, reverse),
        TreeReadout::prior(deep, regular),
        TreePolicy::new(mixed, Rule::Visits).into(),
    ];
    let expected = policies.map(|p| out.tree_targets(p).unwrap());
    assert_eq!(out.tree_targets_many(&policies).unwrap(), expected);
    for columns in [[0, 5, 0], [2, 3, 1]] {
        assert_eq!(
            out.tree_targets_many(&columns.map(|i| policies[i]))
                .unwrap(),
            columns.map(|i| expected[i].clone())
        );
    }
    // Supplying the actor's Q as the selector must recover each ordinary tree policy including the root charge and branch Q.
    let evidence = out.tree_evidence(rules).unwrap();
    let crate::search::NodeKind::Decision(actor) = out.root_node().kind() else {
        panic!("expected a decision root");
    };
    assert_eq!(evidence.len(), rows.len());
    for ((a, x), row) in evidence.iter().zip(&rows) {
        assert_eq!(*a, row.action);
        assert_eq!(*x, row.evidence(actor, out.played_action()).unwrap());
        assert_eq!(x.prior, row.prior);
        assert_eq!(x.visits, row.visits);
        assert_eq!(x.played, out.played_action() == Some(*a));
    }
    for p in policies {
        let reader =
            crate::search::TreeSelector::new([p.interior(), mixed], p.root(), |x| x.values[0]);
        let direct = out.evaluate_tree(p).unwrap();
        let learned = out.evaluate_tree(reader).unwrap();
        assert_eq!(learned, direct);
        assert_eq!(learned.targets(), out.tree_targets(reader).unwrap());
        assert_eq!(learned.cost(), out.tree_targets_with_cost(p).unwrap().1);
        for b in &rows {
            assert_eq!(
                direct.estimate(Some(b.action)),
                learned.estimate(Some(b.action))
            );
        }
    }
    assert_eq!(original, out.training_targets());
}

#[test]
fn chance_completion_masks_and_mixed_decisions_match_independent_traversals() {
    for n in [1, 3, 8, 64, 512] {
        compare(&tree(Tree(Dice::new(1)), n), true);
        compare(&tree(Tree(Othello::new()), n), false);
    }
    let mut s = tree(Tree(Othello::new()), 128);
    let blocked = s.outcome().played_action().unwrap();
    start(&mut s, 10, vec![blocked]);
    assert!(
        s.outcome()
            .actions()
            .iter()
            .any(|a| a.action == blocked && a.visits > 0)
    );
    compare(&s, false);
    assert!(
        s.outcome()
            .revalue_many(replay_rules())
            .unwrap()
            .iter()
            .all(|a| a.action != blocked)
    );
}

#[test]
fn invalid_column_rejects_the_read_even_at_a_leaf() {
    let s = tree(Tree(Othello::new()), 1);
    let out = s.outcome();
    use crate::search::TreeSelector;
    assert_eq!(out.tree_evidence([]), Err(Error::Dimensions));
    assert_eq!(
        out.tree_targets(TreeSelector::new([], Rule::GREEDY, |_| 0.)),
        Err(Error::Dimensions)
    );
    assert_eq!(
        out.tree_targets(TreeSelector::new(replay_rules(), Rule::GREEDY, |_| {
            f64::NAN
        })),
        Err(Error::NonFinite)
    );
    assert_eq!(out.revalue_many([]), Err(Error::Dimensions));
    assert_eq!(out.tree_targets_many(&[]), Err(Error::Dimensions));
    assert_eq!(
        out.tree_targets_many(&[
            TreePolicy::PREDICTED.into(),
            TreeReadout::prior(Rule::Visits, f64::NAN),
        ]),
        Err(Error::InvalidRule)
    );
    let ok = TreeRule::from(Rule::Visits);
    assert_eq!(
        out.revalue_many([ok, ok.with_trace_decay(f64::NAN)]),
        Err(Error::InvalidRule)
    );
    let empty = tree(Tree(Othello::new()), 0);
    assert_eq!(empty.outcome().revalue_many([ok]), Err(Error::NoVisits));
}

#[test]
#[ignore = "single-threaded release timing"]
fn profile_shared_traversal() {
    use std::{hint::black_box, time::Instant};
    for n in [8, 32, 128, 1024] {
        let s = tree(Tree(Othello::new()), n);
        compare(&s, false);
        let out = s.outcome();
        let rules = replay_rules();
        let repeat = 16384 / n;
        let mut times: [Vec<f64>; 3] = Default::default();
        for round in 0..34 {
            for i in 0..3 {
                let mode = (round + i) % 3;
                let start = Instant::now();
                for _ in 0..repeat {
                    if mode == 0 {
                        black_box(out.revalue_many(black_box(rules)).unwrap());
                    } else {
                        if mode == 2 {
                            black_box(out.actions());
                        }
                        for rule in black_box(rules) {
                            black_box(out.revalue(rule).unwrap());
                        }
                    }
                }
                if round > 2 {
                    times[mode].push(start.elapsed().as_secs_f64() * 1e6 / f64::from(repeat));
                }
            }
        }
        let medians = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        });
        eprintln!("visits={n} us_per_tree [shared, independent, independent+actions] {medians:?}");
    }
}

#[test]
fn profiles_follow_the_player_including_extra_turns() {
    use crate::{
        _testing::{Hashed, kalah::Kalah},
        root::TreeProfile,
        search::{NodeKind, TreeSelector},
    };
    let deep = TreeRule::from(Rule::GREEDY);
    let direct = deep.with_trace_decay(0.);
    let profiles = [
        TreeProfile::new(deep, direct),
        TreeProfile::new(direct, deep),
        TreeProfile::new(deep, deep),
    ];
    for root_player in [0, 1] {
        let mut game = Kalah::new(4, 2);
        game.to_move = root_player;
        let mut search = Search::new(Tree(game), Config::default());
        search
            .begin(Spec {
                noise: Noise::Zero,
                ..Spec::halving(128)
            })
            .unwrap();
        run(&mut search, 1, &mut Hashed);
        let out = search.outcome();
        let branches = out.revalue_profiles(profiles).unwrap();
        let evidence = out.tree_evidence_profiles(profiles).unwrap();
        assert_eq!(branches.len(), evidence.len());
        let mut repeated = false;
        let mut switched = false;
        for (branch, (action, row)) in branches.iter().zip(evidence) {
            assert_eq!(action, branch.action);
            assert_eq!(
                branch.evidence(root_player, out.played_action()).unwrap(),
                row
            );
            let node = out.root_node().edge(action).unwrap().child.unwrap();
            let NodeKind::Decision(actor) = node.kind() else {
                continue;
            };
            let saved = node.evaluation().unwrap();
            let first = node.value().unwrap();
            if first == saved {
                continue;
            }
            if actor == root_player {
                repeated = true;
                assert_eq!(branch.values[1], saved);
            } else {
                switched = true;
                assert_eq!(branch.values[0], saved);
            }
        }
        assert!(repeated && switched);
        let uniform = out.revalue_many([deep]).unwrap();
        for (x, y) in uniform.iter().zip(&branches) {
            assert_eq!(x.values[0], y.values[2]);
        }
        let read = TreeSelector::from_profiles(profiles, Rule::GREEDY, |x| x.values[0]);
        assert_eq!(read.profiles(), profiles);
        let got = out.tree_targets(read).unwrap();
        let [own, others, both] = profiles;
        let policies = [
            (own, Rule::GREEDY.into()),
            (others, Rule::Boltzmann(0.7).into()),
            (own, Rule::Visits.into()),
            (both, PriorUpdate::new(1.2).into()),
            (own, Rule::GREEDY.into()),
        ];
        let sweep = out.profile_targets_many(&policies).unwrap();
        assert_eq!(sweep.len(), policies.len());
        for ((profile, root), expected) in policies.into_iter().zip(sweep) {
            assert_eq!(out.tree_targets(profile.with_root(root)).unwrap(), expected);
        }
        assert_eq!(out.profile_targets_many(&[]), Err(Error::Dimensions));
        let want = Rule::GREEDY
            .targets(
                root_player,
                branches
                    .iter()
                    .map(|b| crate::root::Branch::new(b.action, b.values[0])),
            )
            .unwrap();
        assert_eq!(got, want);
    }
}

#[test]
fn a_profile_validates_both_roles_and_uses_one_chance_model() {
    use crate::{
        root::TreeProfile,
        search::{TreeReader, TreeSelector},
    };
    let search = tree(Tree(Dice::new(1)), 64);
    let out = search.outcome();
    let rule = TreeRule::from(Rule::Visits);
    assert_eq!(
        out.revalue_profiles([rule.into()]),
        out.revalue_many([rule])
    );
    let disagree = TreeProfile::new(
        rule,
        TreeRule {
            chance: ChanceBackup::Predicted,
            ..rule
        },
    );
    for invalid in [
        disagree,
        TreeProfile::new(rule, rule.with_trace_decay(f64::NAN)),
    ] {
        assert_eq!(
            out.profile_targets_many(&[(invalid, Rule::GREEDY.into())]),
            Err(Error::InvalidRule)
        );
        let reader = TreeSelector::from_profiles([invalid], Rule::GREEDY, |e| e.values[0]);
        assert_eq!(reader.check_reader(), Err(Error::InvalidRule));
        assert_eq!(
            out.tree_evidence_profiles([invalid]),
            Err(Error::InvalidRule)
        );
        assert_eq!(out.tree_targets(reader), Err(Error::InvalidRule));
    }
}
