//! Compare single visits with the packet router, including fallback and retry.

use crate::_testing::dice::Dice;
use crate::_testing::dobutsu::Dobutsu;
use crate::_testing::othello::Othello;
use crate::_testing::paid::PaidZeroSum;
use crate::_testing::shuttle::{Repetition, Shuttle};
use crate::_testing::tictactoe::TicTacToe;
use crate::_testing::{Hashed, Uniform};
use crate::driver::{self, Evaluator};
use crate::game::{Game, Step, ZeroSum};
use crate::search::_experiments::Probe;
use crate::search::{Config, Evaluation, Interior, RootPolicy, Search, Spec, Statistics, Status};
use std::cell::Cell;
use std::fmt::Debug;
use std::hash::Hash;
use std::rc::Rc;

fn paired<G>(root: G, visits: u32)
where
    G: Game<Utility = ZeroSum> + Debug + Hash + Eq,
{
    let mut actions = Vec::new();
    root.legal_actions(&mut actions);
    let excluded: Vec<_> = actions.into_iter().skip(2).take(1).collect();
    let policies = [
        Interior::Tracking,
        Interior::Regularized,
        Interior::Uct { c: 1.0 },
        Interior::Puct {
            c: 1.25,
            fpu: 0.2,
            loss: None,
        },
    ];
    for (interior, (policy, widening)) in policies.into_iter().flat_map(|rule| {
        [
            (RootPolicy::Interior, false),
            (RootPolicy::Halving { candidates: 5 }, false),
            (RootPolicy::Halving { candidates: 4 }, true),
        ]
        .map(|case| (rule, case))
    }) {
        let mut direct = Search::new(
            root.clone(),
            Config {
                interior,
                variance: true,
                progressive_widening: widening,
                ..Config::default()
            },
        );
        let mut packet = direct.clone();
        packet.probe = Probe::Packet;
        for statistics in [Statistics::Reset, Statistics::Keep, Statistics::Reset] {
            let spec = Spec {
                statistics,
                root: policy,
                exclude: if statistics == Statistics::Keep {
                    excluded.clone()
                } else {
                    vec![]
                },
                ..Spec::halving(192)
            };
            direct.begin(spec.clone()).unwrap();
            packet.begin(spec).unwrap();
            let mut requests = Vec::new();
            let mut baseline = Vec::new();
            for round in 0..300 {
                let report = direct.step(visits, &mut requests);
                assert_eq!(report, packet.step(visits, &mut baseline));
                assert_eq!(direct.in_flight(), packet.in_flight());
                assert_eq!(requests.len(), baseline.len());
                if visits > 1 || round % 17 == 0 || matches!(report.status, Status::Finished(_)) {
                    assert_eq!(direct.outcome().value(), packet.outcome().value());
                    assert_eq!(direct.outcome().spread(0), packet.outcome().spread(0));
                    assert_eq!(direct.noise, packet.noise);
                    assert_eq!(direct.store.stats.visits, packet.store.stats.visits);
                    assert_eq!(direct.store.stats.q, packet.store.stats.q);
                    assert_eq!(direct.store.stats.flight, packet.store.stats.flight);
                }
                if matches!(report.status, Status::Finished(_)) {
                    break;
                }
                for (a, b) in requests.drain(..).zip(baseline.drain(..)) {
                    assert_eq!(a.state, b.state);
                    if round % 29 == 1 {
                        direct.cancel_request(a.token).unwrap();
                        packet.cancel_request(b.token).unwrap();
                        continue;
                    }
                    let mut values = Vec::new();
                    Hashed.evaluate(&[&a.state], &mut values);
                    let v = &values[0];
                    for (s, token) in [(&mut direct, a.token), (&mut packet, b.token)] {
                        s.resolve(token, v.as_evaluation()).unwrap();
                    }
                }
            }
            let a = direct.outcome();
            let b = packet.outcome();
            assert!(a.stop_reason().is_some());
            assert_eq!(a.stop_reason(), b.stop_reason());
            assert_eq!(a.node_count(), b.node_count());
            assert_eq!(a.actions(), b.actions());
            assert_eq!(a.principal_variation(), b.principal_variation());
            assert_eq!(a.value(), b.value());
        }
    }
}

#[test]
fn one_at_a_time_and_packet_routing_agree_on_every_request() {
    compare_games(1);
}

#[test]
fn grouped_and_individual_backups_agree_after_every_packet() {
    compare_games(16);
    for repetition in [Repetition::Draw, Repetition::Illegal, Repetition::Threefold] {
        paired(Shuttle::new(repetition), 16);
    }
}

fn compare_games(visits: u32) {
    paired(Othello::new(), visits);
    paired(Dice::new(4), visits);
    let mut roll = Dice::new(4);
    roll.play(crate::_testing::dice::RISKY);
    paired(roll, visits);
    paired(crate::search::_graph::Diamond(0), visits);
    paired(TicTacToe::default(), visits);
    paired(Dobutsu::new(), visits);
    // A deep binary tree repeatedly transitions from one touched edge
    // to two. Exercise cancellations and zero-count slots after reset.
    paired(Binary::<false>(1), visits);
    paired(Binary::<true>(1), visits);
    paired(PaidZeroSum::new(1087, 14, 2, false), visits);
    paired(PaidZeroSum::new(103, 5, 4, true), visits);
    paired(Blocked(0), visits);
    paired(Blocked(1), visits);
}

// Both variants can stay on the direct path throughout. The paid
// version has no bounds and the unpaid one shares its initial bounds.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Binary<const PAID: bool>(u64);

impl<const PAID: bool> Game for Binary<PAID> {
    const REWARDS: bool = PAID;
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        out.extend([0, 1]);
    }
    fn play(&mut self, a: u8) {
        self.0 = self.0.wrapping_mul(1907).wrapping_add(u64::from(a));
    }
    fn outcome(&self) -> Option<ZeroSum> {
        None
    }
    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        (!PAID).then_some((ZeroSum(-1.), ZeroSum(1.)))
    }
    fn reward(&self, action: u8) -> (ZeroSum, f64) {
        assert!(PAID);
        let n = (self.0 ^ u64::from(action)) % 13;
        (
            ZeroSum(n as f64 / 16. - 0.375),
            if n == 0 { 0. } else { 0.875 },
        )
    }
}

#[test]
fn one_visited_arm_uses_completion_unless_rounding_leaves_extra_mass() {
    for (tail, direct) in [(0., true), (0.25, true), (1., true), (1e-12, false)] {
        let mut search = Search::new(Binary::<false>(1), Config::default());
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                ..Spec::halving(8)
            })
            .unwrap();
        let mut requests = Vec::new();
        for value in [0.75, -0.5] {
            search.step(1, &mut requests);
            let req = requests.pop().unwrap();
            search
                .resolve(
                    req.token,
                    Evaluation {
                        actions: &[0, 1],
                        priors: &[1., tail],
                        value: ZeroSum(value),
                    },
                )
                .unwrap();
        }
        let root = search.root;
        let info = search.store.node(root).unwrap();
        assert!(search.can_follow());
        assert!(search.store.shared_bounds);
        assert_eq!(info.stats.len, 1);
        let choice = search.pair_one(root, info, search.noise.standardizer());
        assert_eq!(choice.is_some(), direct, "tail {tail}");
        let mut units = Vec::new();
        search.allocate_tracker(root, true, 1, &[], &[], &mut units);
        if let Some(edge) = choice {
            assert_eq!(units, [(edge, 1)]);
        }
        let mut packet = search.clone();
        packet.probe = Probe::Packet;
        let mut other = Vec::new();
        assert_eq!(search.step(1, &mut requests), packet.step(1, &mut other));
        assert_eq!(requests[0].state, other[0].state);
    }
}

/// Action zero leads to a dead end, either directly or through another decision.
/// An unused visit must find a sibling at the nearest decision that can take it.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Blocked(u8);

impl Game for Blocked {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.0 < 3 {
            out.extend([0, 1]);
        }
    }
    fn play(&mut self, action: u8) {
        self.0 = if action == 0 { self.0 + 1 } else { 3 };
    }
    fn outcome(&self) -> Option<ZeroSum> {
        (self.0 == 3).then_some(ZeroSum(-1.0))
    }
    fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
        if self.0 == 2 {
            Step::Illegal
        } else {
            self.play(action);
            Step::Legal
        }
    }
}

struct Counted(Rc<Cell<u32>>, u32);

impl Clone for Counted {
    fn clone(&self) -> Self {
        self.0.set(self.0.get() + 1);
        Self(self.0.clone(), self.1)
    }
}

impl Game for Counted {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        out.extend([0, 1]);
    }
    fn play(&mut self, _: u8) {
        self.1 += 1;
    }
    fn outcome(&self) -> Option<ZeroSum> {
        None
    }
}

#[test]
fn one_root_copy_per_visit_includes_frontier_expansion() {
    let copies = Rc::new(Cell::new(0));
    let mut search = Search::new(
        Counted(copies.clone(), 0),
        Config {
            interior: Interior::Puct {
                c: 0.0,
                fpu: 0.0,
                loss: None,
            },
            ..Config::default()
        },
    );
    let budget = 64;
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(budget)
        })
        .unwrap();
    copies.set(0);
    driver::single(&mut search, &mut Uniform, 1, || false).unwrap();
    assert_eq!(search.outcome().visits(), (64, 64));
    // Construction has already checked root legality. Count the root evaluation and each visit.
    assert_eq!(copies.get(), budget + 1);
    assert_eq!(
        search.outcome().principal_variation().len(),
        budget as usize
    );
}

#[test]
fn only_the_selected_child_needs_a_copy_under_each_root_rule() {
    let budget = 64;
    for interior in [
        Interior::Tracking,
        Interior::Regularized,
        Interior::Uct { c: 1. },
    ] {
        for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 2 }] {
            for progressive_widening in [false, true] {
                let copies = Rc::new(Cell::new(0));
                let mut search = Search::new(
                    Counted(copies.clone(), 0),
                    Config {
                        interior,
                        progressive_widening,
                        ..Config::default()
                    },
                );
                search
                    .begin(Spec {
                        root,
                        ..Spec::halving(budget)
                    })
                    .unwrap();
                copies.set(0);
                driver::single(&mut search, &mut Uniform, 1, || false).unwrap();
                assert_eq!(
                    search.outcome().visits(),
                    (u64::from(budget), u64::from(budget))
                );
                assert_eq!(
                    copies.get(),
                    budget + 1,
                    "{interior:?}, {root:?}, {progressive_widening}"
                );
            }
        }
    }
}

#[test]
fn a_packet_copies_the_root_only_for_its_actual_children() {
    let copies = Rc::new(Cell::new(0));
    let mut search = Search::new(Counted(copies.clone(), 0), Config::default());
    search.begin(Spec::halving(64)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let root = requests.pop().unwrap();
    search
        .resolve(
            root.token,
            Evaluation {
                actions: &[0, 1],
                priors: &[0.5, 0.5],
                value: ZeroSum(0.0),
            },
        )
        .unwrap();
    copies.set(0);
    assert_eq!(search.step(2, &mut requests).placed, 2);
    assert_eq!(requests.len(), 2);
    assert_eq!(copies.get(), 2);
}
