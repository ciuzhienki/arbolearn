//! Invariants of the public graph inspection API.

use crate::_testing::Uniform;
use crate::_testing::dice::{Dice, RISKY, face};
use crate::game::ZeroSum;
use crate::search::_graph::Diamond;
use crate::search::_tests::run;
use crate::search::{Config, NodeKind, RootPolicy, Search, Spec};

#[test]
fn a_borrowed_graph_preserves_shared_nodes_and_distinct_incoming_counts() {
    let mut search = Search::new(Diamond(0), Config::default());
    let pending = search.outcome().root_node();
    assert_eq!(pending.kind(), NodeKind::Awaiting);
    assert!(!pending.pending());
    assert_eq!(pending.evaluation(), None);
    assert_eq!(pending.touched_edges().count(), 0);
    assert_eq!((pending.edge_count(), pending.touched_count()), (2, 0));
    assert_eq!(pending.edge_at(1).unwrap().action, 1);
    assert_eq!(pending.edge(0).unwrap().prior, 0.0);
    assert!(pending.edge(2).is_none());
    assert!(format!("{pending:?}").contains("NodeView"));
    assert_eq!(pending.value(), None);
    assert!(pending.edges().all(|e| e.child.is_none() && e.visits == 0));

    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(81)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    let out = search.outcome();
    let root = out.root_node();
    assert_eq!(root.kind(), NodeKind::Decision(0));
    assert_eq!(root.value(), Some(out.value()));
    assert_eq!(root.evaluation(), out.evaluation());
    assert_eq!(root.proof(), None);
    assert_eq!(root.bounds_for(0), None);
    assert_eq!(root.touched_edges().count(), 2);
    assert_eq!(root.visits(), 81);
    let actions = out.actions();
    let mut incoming = Vec::new();
    for (e, stats) in root.edges().zip(&actions) {
        assert_eq!(
            (e.action, e.prior, e.visits),
            (stats.action, stats.prior, u64::from(stats.visits))
        );
        assert_eq!(e.in_flight(), 0);
        assert_eq!(e.value(), stats.value);
        assert_eq!(e.proof(), stats.proof);
        assert_eq!(e.bounds_for(0), stats.bounds);
        let parent = e.child.unwrap();
        assert_eq!(parent.kind(), NodeKind::Decision(1));
        assert_eq!(parent.visits() + 1, e.visits);
        // A read past the end must never land in the next node's action slice.
        assert_eq!(parent.edge_count(), 1);
        assert!(parent.edge_at(1).is_none());
        assert!(parent.edge(1).is_none());
        incoming.push(parent.edges().next().unwrap());
    }
    assert_eq!(incoming.len(), 2);
    let shared = incoming[0].child.unwrap();
    assert_eq!(shared.id(), incoming[1].child.unwrap().id());
    assert_ne!(shared.id(), root.id());
    // With single visits, the other parent catches up without descending again.
    assert_eq!(
        shared.visits() + 1,
        incoming[0].visits.max(incoming[1].visits)
    );
    assert_eq!(
        shared.visits(),
        shared.edges().map(|e| e.visits).sum::<u64>()
    );
    assert_ne!(incoming[0].visits, incoming[1].visits);
    let leaf = shared
        .edges()
        .next()
        .unwrap()
        .child
        .unwrap()
        .edges()
        .next()
        .unwrap()
        .child
        .unwrap();
    assert_eq!(leaf.kind(), NodeKind::Terminal);
    assert_eq!(leaf.value(), Some(ZeroSum(0.0)));
    assert_eq!(leaf.visits(), 0);
    assert!(leaf.edges().next().is_none());
    assert_eq!((leaf.edge_count(), leaf.touched_count()), (0, 0));
    assert!(leaf.edge_at(0).is_none());
    assert!(leaf.edge(0).is_none());
}

#[test]
fn chance_nodes_report_full_precision_probabilities() {
    let mut search = Search::new(Dice::new(3), Config::default());
    search.begin(Spec::halving(256)).unwrap();
    run(&mut search, 1, &mut Uniform);
    let root = search.outcome().root_node();
    let chance = root
        .edges()
        .find(|e| e.action == RISKY)
        .unwrap()
        .child
        .unwrap();
    assert_eq!(chance.kind(), NodeKind::Chance);
    assert_eq!(chance.edge(face(3)).unwrap().prior, 0.3);
    assert!(chance.edge(face(1)).is_none());
    assert_eq!(
        chance.edges().find(|e| e.action == face(3)).unwrap().prior,
        0.3
    );
    assert_eq!(
        chance.visits(),
        chance.edges().map(|e| e.visits).sum::<u64>()
    );
}

#[test]
fn a_wide_root_keeps_only_touched_actions_in_touch_order() {
    use crate::search::_throughput::Wide;
    use crate::search::{Evaluation, Noise};
    let mut s = Search::new(Wide(None), Config::default());
    s.begin(Spec {
        noise: Noise::Drawn,
        ..Spec::halving(8)
    })
    .unwrap();
    let mut jobs = vec![];
    s.step(1, &mut jobs);
    let moves: Vec<u16> = (0..4096).collect();
    s.resolve(
        jobs.pop().unwrap().token,
        Evaluation {
            actions: &moves,
            priors: &[1.0; 4096],
            value: ZeroSum(0.),
        },
    )
    .unwrap();
    let mut seen = vec![];
    let mut previous = vec![0; moves.len()];
    for _ in 0..8 {
        s.step(1, &mut jobs);
        let view = s.outcome().root_node();
        let changed = view
            .edges()
            .find(|e| e.visits != previous[e.action as usize])
            .unwrap();
        if previous[changed.action as usize] == 0 {
            seen.push(changed.action);
        }
        previous[changed.action as usize] += 1;
        assert!(
            view.touched_edges()
                .map(|e| e.action)
                .eq(seen.iter().copied())
        );
        for e in view.touched_edges() {
            assert_eq!(e.visits, previous[e.action as usize]);
            assert_eq!(e.value(), e.child.unwrap().value());
            assert_eq!(e.proof(), None);
        }
    }
    assert!(seen.len() >= 2);
    // A reset keeps both the cached children and the slots, including those without completed samples.
    s.begin(Spec::halving(8)).unwrap();
    let view = s.outcome().root_node();
    assert_eq!(view.touched_edges().count(), seen.len());
    assert_eq!(view.edge_count(), 4096);
    assert_eq!(view.touched_count(), seen.len());
    assert!(view.edge_at(usize::MAX).is_none());
    assert!(view.edge_at(4096).is_none());
    assert!(view.edge(4096).is_none());
    for (i, e) in view.edges().enumerate() {
        let at = view.edge_at(i).unwrap();
        assert_eq!((at.action, at.prior), (e.action, e.prior));
        assert_eq!(at.child.map(|n| n.id()), e.child.map(|n| n.id()));
    }
    assert!(
        view.touched_edges()
            .all(|e| e.visits == 0 && e.value().is_none() && e.child.is_some())
    );
}

#[test]
fn alternatives_share_suffixes_and_obey_the_requested_length() {
    let mut search = Search::new(Diamond(0), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(81)
        })
        .unwrap();
    assert_eq!(search.outcome().variation(0, usize::MAX), Some(vec![0]));
    assert_eq!(search.outcome().variation(1, 0), Some(vec![]));
    assert!(search.outcome().variation(9, 0).is_none());
    run(&mut search, 3, &mut Uniform);

    let out = search.outcome();
    let chosen = out.principal_variation();
    assert_eq!(chosen.len(), 4);
    for first in [0, 1] {
        let mut full = chosen.clone();
        full[0] = first;
        for n in [0, 1, 2, 3, 4, 5, usize::MAX] {
            let mut prefix = full.clone();
            prefix.truncate(n);
            assert_eq!(out.variation(first, n), Some(prefix));
        }
    }
    search
        .begin(Spec {
            exclude: vec![1],
            statistics: crate::search::Statistics::Keep,
            ..Spec::halving(1)
        })
        .unwrap();
    assert!(search.outcome().variation(1, 3).is_none());
    assert_eq!(search.outcome().variation(0, 2), Some(vec![0, 0]));
    search.advance(1).unwrap();
    assert_eq!(search.outcome().variation(0, 1), Some(vec![0]));
}

#[test]
fn a_chance_root_can_show_a_line_for_each_outcome_without_choosing_one() {
    use crate::game::Game;
    let mut state = Dice::new(3);
    state.play(RISKY);
    let mut search = Search::new(state, Config::default());
    search.begin(Spec::halving(256)).unwrap();
    run(&mut search, 1, &mut Uniform);
    let out = search.outcome();
    assert!(out.principal_variation().is_empty());
    for roll in [face(0), face(3), face(5)] {
        let line = out.variation(roll, 3).unwrap();
        assert_eq!(line.len(), 3);
        assert_eq!(line[0], roll);
        let mut position = state;
        for action in line {
            let mut legal = Vec::new();
            position.legal_actions(&mut legal);
            assert!(legal.contains(&action));
            position.play(action);
        }
    }
    assert!(out.variation(face(1), 3).is_none());
}

/// Every opening reaches the same position. History can forbid some or all replies there.
#[derive(Clone)]
struct Shared {
    depth: u8,
    first: u8,
}

impl crate::game::Game for Shared {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        self.depth % 2
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self.depth {
            0 => out.extend(0..5),
            1 => out.extend(0..3),
            _ => {}
        }
    }
    fn play(&mut self, action: u8) {
        if self.depth == 0 {
            self.first = action;
        }
        self.depth += 1;
    }
    fn try_play(&mut self, action: u8) -> crate::game::Step<ZeroSum> {
        use crate::game::Step;
        if self.depth == 1 {
            match self.first {
                2 if action == 0 => return Step::Illegal,
                3 => return Step::Illegal,
                4 => return Step::Terminal(ZeroSum(0.5)),
                _ => {}
            }
        }
        self.play(action);
        Step::Legal
    }
    fn outcome(&self) -> Option<ZeroSum> {
        (self.depth == 2).then_some(ZeroSum(0.))
    }
    fn key(&self) -> Option<u128> {
        Some(u128::from(self.depth))
    }
}

#[test]
fn a_line_skips_the_leader_only_when_its_own_history_forbids_it() {
    use crate::search::{Evaluation, Statistics};
    let mut search = Search::new(Shared { depth: 0, first: 0 }, Config::default());
    let spec = Spec {
        root: RootPolicy::Interior,
        statistics: Statistics::Keep,
        ..Spec::halving(128)
    };
    search.begin(spec.clone()).unwrap();
    let mut requests = Vec::new();
    // Link every first move to the same child, then learn its policy on unrestricted histories.
    for size in [5, 3] {
        search.step(5, &mut requests);
        assert_eq!(requests.len(), 1);
        let r = requests.pop().unwrap();
        search
            .resolve(
                r.token,
                Evaluation {
                    actions: &(0..size).collect::<Vec<u8>>(),
                    priors: &vec![1.; size as usize],
                    value: ZeroSum(0.),
                },
            )
            .unwrap();
    }
    assert!(
        search
            .outcome()
            .root_node()
            .edges()
            .all(|e| e.child.is_some())
    );
    search
        .begin(Spec {
            exclude: vec![2, 3, 4],
            ..spec.clone()
        })
        .unwrap();
    run(&mut search, 4, &mut Uniform);
    search.begin(spec).unwrap();
    let out = search.outcome();
    assert_eq!(out.variation(0, 3), Some(vec![0, 0]));
    assert_eq!(out.variation(1, 3), Some(vec![1, 0]));
    assert_eq!(out.variation(2, 3), Some(vec![2, 1]));
    assert_eq!(out.variation(3, 3), Some(vec![3]));
    assert_eq!(out.variation(4, 3), Some(vec![4, 0]));
}

#[test]
fn action_lookup_tracks_reordered_priors_and_keeps_excluded_edges() {
    use crate::search::Evaluation;
    let mut search = Search::new(Diamond(0), Config::default());
    search
        .begin(Spec {
            exclude: vec![1],
            ..Spec::halving(4)
        })
        .unwrap();
    let mut jobs = vec![];
    search.step(1, &mut jobs);
    assert_eq!(search.outcome().root_node().edge_at(0).unwrap().action, 0);
    search
        .resolve(
            jobs[0].token,
            Evaluation {
                actions: &[0, 1],
                priors: &[1.0, 3.0],
                value: ZeroSum(0.0),
            },
        )
        .unwrap();
    let out = search.outcome();
    let root = out.root_node();
    assert_eq!(root.edge_at(0).unwrap().action, 1);
    assert_eq!(root.edge(1).unwrap().prior, 0.75);
    assert_eq!(root.edge(0).unwrap().prior, 0.25);
    assert_eq!(out.action_visits(1), Some((0, 0)));
    assert_eq!(out.action_visits(2), None);
    assert!(out.variation(1, 1).is_none());
    assert_eq!(root.touched_count(), 0);
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn cost_of_single_edge() {
    use crate::search::_throughput::Wide;
    use std::hint::black_box;
    use std::time::Instant;
    let mut search = Search::new(Wide(None), Config::default());
    search.begin(Spec::halving(64)).unwrap();
    run(&mut search, 8, &mut Uniform);
    let root = search.outcome().root_node();
    let repeats = 10_000;
    for action in [0, 2048, 4095, 4096] {
        let scan = |action| root.edges().find(|e| e.action == action);
        let lookup = |action| root.edge(action);
        let index = |action| root.edge_at(usize::from(action));
        assert_eq!(
            scan(action).map(|e| e.action),
            lookup(action).map(|e| e.action)
        );
        assert_eq!(
            scan(action).map(|e| e.visits),
            index(action).map(|e| e.visits)
        );
        let measure = |mode| {
            let start = Instant::now();
            for _ in 0..repeats {
                let a = black_box(action);
                black_box(match mode {
                    0 => scan(a),
                    1 => lookup(a),
                    _ => index(a),
                });
            }
            start.elapsed().as_nanos() / repeats
        };
        for order in [[0, 1, 2], [2, 1, 0]].into_iter().cycle().take(8) {
            let mut times = [0; 3];
            for mode in order {
                times[mode] = measure(mode);
            }
            println!("lookup {action} ns={times:?}");
        }
    }
}
