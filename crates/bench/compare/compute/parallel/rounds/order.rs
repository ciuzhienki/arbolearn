//! Witnesses for visit order and the shared scale in sequential halving.

use arbolearn::{
    game::Game,
    search::{Config, Evaluation, Noise, Request, Search, Spec},
};

const UNIT: f64 = 1024.;
const ACTIONS: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    Opening,
    Rank,
    Pair,
    Wide,
}

#[derive(Clone, Debug)]
struct Node(Case, Vec<u8>);

impl Game for Node {
    type Action = u8;
    type Utility = f64;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.outcome().is_none() {
            let n = match (self.0, self.1.is_empty()) {
                (Case::Opening | Case::Wide, true) => 16,
                (Case::Rank, true) => 3,
                _ => 2,
            };
            out.extend(0..n);
        }
    }

    fn play(&mut self, action: u8) {
        self.1.push(action);
    }

    fn outcome(&self) -> Option<f64> {
        match (self.0, self.1.as_slice()) {
            (Case::Wide, [1, 0, _]) => Some(24. / UNIT),
            (Case::Wide, [1, 1]) => Some(-1000. / UNIT),
            _ => None,
        }
    }
}

impl Node {
    fn predict(&self) -> Evaluation<'static, u8, f64> {
        const ROOT: [f32; 16] = {
            let mut p = [1. / 1024.; 16];
            p[0] = 1.;
            p[1] = 1.;
            p
        };
        let path = self.1.as_slice();
        let priors: &[f32] = match (self.0, path) {
            (Case::Rank, []) => &[16., 2., 1.],
            (Case::Opening, []) => &[1.; 16],
            (Case::Pair, []) => &[1.; 2],
            (Case::Wide, []) => &ROOT,
            _ => &[3., 2.],
        };
        let value = match (self.0, path) {
            (Case::Rank, [2]) => 1. / UNIT,
            (Case::Rank, [0, 0]) => 10. / UNIT,
            (Case::Opening, [0]) => 1.,
            (Case::Opening, [_]) => 2_f64.powi(-27),
            (_, [0, 0] | [1, 0]) | (Case::Pair, [1, 0, 0]) => 1. / UNIT,
            (_, [0, 0, 0]) => -9. / UNIT,
            (Case::Pair, [1, 1]) => -30. / UNIT,
            _ => 0.,
        };
        Evaluation {
            actions: &ACTIONS[..priors.len()],
            priors,
            value,
        }
    }
}

fn deliver(search: &mut Search<Node>, rows: &[Request<Node>]) {
    let replies: Vec<_> = rows.iter().map(|r| (r.token, r.state.predict())).collect();
    search.resolve_batch(&replies).unwrap();
    assert!(search.drained());
}

fn begin(case: Case, budget: u32, seed: u64, noise: Noise) -> Search<Node> {
    let mut s = Search::new(
        Node(case, vec![]),
        Config {
            seed,
            ..Config::default()
        },
    );
    s.begin(Spec {
        noise,
        ..Spec::halving(budget)
    })
    .unwrap();
    let mut rows = vec![];
    assert_eq!(s.step(1, &mut rows).placed, 0);
    assert_eq!(rows.len(), 1);
    deliver(&mut s, &rows);
    s
}

fn opening(packet: u32, batch: usize) -> (Vec<u8>, Search<Node>) {
    let mut s = begin(Case::Opening, 16, 0, Noise::Drawn);
    let mut order = vec![];
    while order.len() < 16 {
        let mut rows = vec![];
        while rows.len() < batch {
            assert_eq!(s.step(packet, &mut rows).placed, packet);
        }
        order.extend(rows.iter().map(|r| r.state.1[0]));
        deliver(&mut s, &rows);
    }
    (order, s)
}

#[test]
fn first_pass_can_batch_predictions_in_serial_order() {
    let (serial, a) = opening(1, 1);
    let (ordered, b) = opening(1, 16);
    let (packet, c) = opening(16, 16);
    assert_eq!(serial[6], 0);
    assert_eq!(serial, ordered);
    assert_eq!(packet, ACTIONS);
    assert_eq!(a.outcome().actions(), b.outcome().actions());
    let scale = |s: &Search<Node>| s.outcome().standardized_scale(1).to_bits();
    assert_eq!(scale(&a), scale(&b));
    assert_eq!(scale(&a) + 1, scale(&c));
    for action in ACTIONS {
        let edge = |s: &Search<Node>| {
            let e = s.outcome().root_node().edge(action).unwrap();
            (e.visits, e.value().unwrap().to_bits())
        };
        assert_eq!(edge(&a), edge(&c));
    }
    println!("first pass {:016x} {:016x}", scale(&a), scale(&c));
}

#[test]
fn even_the_second_pass_needs_live_root_order() {
    for delay in [false, true] {
        let mut s = begin(Case::Rank, 12, 0, Noise::Zero);
        let mut rows = vec![];
        let mut order = vec![];
        for visit in 1..=6 {
            assert_eq!(s.step(1, &mut rows).placed, 1);
            order.push(rows.last().unwrap().state.1[0]);
            if !delay || visit != 4 {
                deliver(&mut s, &rows);
                rows.clear();
            }
        }
        println!("delay {delay} first six {order:?}");
        assert_eq!(
            order,
            if delay {
                [0, 1, 2, 0, 2, 1]
            } else {
                [0, 1, 2, 0, 1, 2]
            }
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    Serial,
    Pending,
    Packet,
}

fn run(budget: u32, noise: Noise, route: Route) -> u8 {
    let (case, before) = match budget {
        6 => (Case::Pair, 4),
        32 => (Case::Wide, 24),
        128 => (Case::Wide, 32),
        _ => unreachable!(),
    };
    let mut s = begin(case, budget, 1, noise);
    assert_eq!(s.packet_limit(), if budget == 128 { 4 } else { 1 });
    let mut visits = 0;
    while visits < budget {
        let mut rows = vec![];
        let pair = visits == before && route != Route::Serial;
        let k = if pair && route == Route::Packet { 2 } else { 1 };
        assert_eq!(s.step(k, &mut rows).placed, k);
        if pair && route == Route::Pending {
            assert_eq!(s.step(1, &mut rows).placed, 1);
        }
        deliver(&mut s, &rows);
        visits += if pair { 2 } else { 1 };
        if visits == before || visits == before + 1 {
            let scale = s.outcome().standardized_scale(1) / UNIT;
            let prob = 3. / (3. + 2. * (-scale / 2.).exp());
            assert_eq!(prob > 0.75, visits == before);
        }
        if visits == before + 2 {
            let root = s.outcome().root_node();
            for a in [0, 1] {
                assert_eq!(root.edge(a).unwrap().visits, 3);
            }
            let b = root.edge(1).unwrap().child.unwrap();
            let counts = [0, 1].map(|i| b.edge(i).unwrap().visits);
            assert_eq!(
                counts,
                if route == Route::Serial {
                    [1, 1]
                } else {
                    [2, 0]
                }
            );
        }
    }
    let out = s.outcome();
    assert_eq!(out.visits(), (budget.into(), budget.into()));
    let q = [0, 1].map(|a| out.root_node().edge(a).unwrap().value().unwrap() * UNIT);
    let played = out.played_action().unwrap();
    println!("budget {budget} {noise:?} {route:?} Q in ticks {q:?} action {played}");
    played
}

#[test]
fn one_pair_changes_the_move() {
    for budget in [6, 32, 128] {
        for noise in [Noise::Zero, Noise::Drawn] {
            assert_eq!(run(budget, noise, Route::Serial), 0);
            assert_eq!(run(budget, noise, Route::Pending), 1);
            assert_eq!(run(budget, noise, Route::Packet), 1);
        }
    }
}
