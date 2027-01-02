//! Exact game fixtures and the same evaluator on both sides of the comparison.

use std::cell::Cell;
use std::collections::HashMap;

use arbolearn::search::{Evaluation, Search, Status, StopReason};
pub use arbolearn::{driver, game, rng};
use bargaining::Bargaining;
use game::{Game, GeneralSum};
use rolit::Rolit;

#[allow(dead_code, reason = "The fixture includes unrelated evaluators.")]
#[path = "../../../../../../src/_testing/bargaining.rs"]
mod bargaining;
#[path = "../defaults/method.rs"]
mod method;
#[allow(dead_code, reason = "The fixture includes unrelated evaluators.")]
#[path = "../../../../../../src/_testing/rolit.rs"]
mod rolit;

#[derive(Clone, Copy)]
struct Units {
    swap: bool,
    factor: f64,
    common: bool,
    range: Option<f64>,
}

impl Units {
    fn scale(self, player: usize) -> f64 {
        if player == 1 || self.common {
            self.factor
        } else {
            1.
        }
    }

    fn encode<const N: usize>(self, mut value: GeneralSum<N>) -> GeneralSum<N> {
        if self.swap {
            value.0.swap(0, 1);
        }
        for (p, x) in value.0.iter_mut().enumerate() {
            let u = self.scale(p);
            *x *= u;
            if let Some(width) = self.range {
                *x /= u * width;
            }
        }
        value
    }

    fn decode(self, x: f64) -> f64 {
        self.range
            .map_or_else(|| x / self.scale(usize::from(self.swap)), |w| x * w)
    }
}

#[derive(Clone, Copy)]
struct Unit<'a, G>(G, Units, &'a Cell<u64>);

impl<G: Game<Action = u8, Utility = GeneralSum<N>>, const N: usize> Game for Unit<'_, G> {
    type Action = u8;
    type Utility = GeneralSum<N>;
    const REWARDS: bool = G::REWARDS;

    fn legal_actions(&self, a: &mut Vec<u8>) {
        self.0.legal_actions(a)
    }

    fn play(&mut self, a: u8) {
        self.2.set(self.2.get() + 1);
        self.0.play(a);
    }

    fn to_move(&self) -> u8 {
        let p = self.0.to_move();
        if self.1.swap && p < 2 { 1 - p } else { p }
    }

    fn reward(&self, a: u8) -> (Self::Utility, f64) {
        let (y, d) = self.0.reward(a);
        (self.1.encode(y), d)
    }

    fn key(&self) -> Option<u128> {
        self.0.key()
    }

    fn utility_range(&self) -> Option<(Self::Utility, Self::Utility)> {
        self.0
            .utility_range()
            .map(|(x, y)| (self.1.encode(x), self.1.encode(y)))
    }

    fn outcome(&self) -> Option<Self::Utility> {
        self.0.outcome().map(|x| self.1.encode(x))
    }
}

trait Prior: Game<Action = u8> + Copy {
    fn weight(self, action: u8, probes: &mut u64) -> f32;
    fn value(self) -> Self::Utility;
}

impl Prior for Rolit<3> {
    fn weight(mut self, action: u8, probes: &mut u64) -> f32 {
        let p = usize::from(self.to_move());
        self.play(action);
        *probes += 1;
        1. + self.counts()[p] as f32
    }

    fn value(self) -> Self::Utility {
        GeneralSum(self.counts())
    }
}

impl Prior for Bargaining {
    fn weight(self, action: u8, _: &mut u64) -> f32 {
        let p = usize::from(self.to_move());
        1. + if self.offer.is_none() {
            if p == 0 {
                f32::from(action)
            } else {
                f32::from(self.pie - action)
            }
        } else if action == bargaining::ACCEPT {
            self.reward(action).0.0[p] as f32
        } else {
            self.discount() as f32 * f32::from(self.pie) * 0.5
        }
    }

    fn value(self) -> Self::Utility {
        GeneralSum([f64::from(self.pie) * 0.5; 2])
    }
}

type Edge = (u8, u64, Option<u64>);
pub type Answer = (u8, u64, u64, u64, u64, &'static str, Vec<Edge>);

fn play<const N: usize, G: Prior<Utility = GeneralSum<N>>>(
    s: G,
    u: Units,
    rule: &str,
    budget: u32,
    informed: bool,
) -> Answer {
    let mut probes = 0;
    let mut priors = |g: G, a: &[u8]| {
        a.iter()
            .map(|&x| {
                if informed {
                    g.weight(x, &mut probes)
                } else {
                    1.
                }
            })
            .collect::<Vec<_>>()
    };
    if rule == "Z" {
        let mut actions = vec![];
        s.legal_actions(&mut actions);
        let weights = priors(s, &actions);
        let best = (0..weights.len())
            .rev()
            .max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
            .unwrap();
        return (actions[best], 0, 1, 0, probes, "direct", vec![]);
    }

    let (config, spec) = method::plan(rule, budget, 0);
    let calls = Cell::new(0);
    let mut search = Search::new(Unit(s, u, &calls), config);
    search.begin(spec).unwrap();
    let mut batch = vec![];
    let mut rows = 0;
    while !matches!(search.step(1, &mut batch).status, Status::Finished(_)) {
        assert!(batch.len() <= 1);
        let Some(r) = batch.pop() else { continue };
        rows += 1;
        let mut actions = vec![];
        r.state.legal_actions(&mut actions);
        search
            .resolve(
                r.token,
                Evaluation {
                    value: u.encode(r.state.0.value()),
                    actions: &actions,
                    priors: &priors(r.state.0, &actions),
                },
            )
            .unwrap();
    }
    let out = search.outcome();
    let reason = match out.stop_reason().unwrap() {
        StopReason::Budget => "budget",
        StopReason::Solved => "solved",
        x => panic!("unexpected stop {x:?}"),
    };
    let edges = out
        .root_node()
        .edges()
        .map(|e| {
            let q = e
                .value()
                .map(|v| u.decode(v.0[usize::from(u.swap)]).to_bits());
            (e.action, e.visits, q)
        })
        .collect();
    (
        out.played_action().unwrap(),
        out.visits().1,
        rows,
        calls.get(),
        probes,
        reason,
        edges,
    )
}

type Pair<const N: usize> = [[f64; N]; 2];

fn labels<const N: usize, G: Prior<Utility = GeneralSum<N>>>(
    s: G,
    memo: &mut HashMap<u128, Pair<N>>,
) -> Vec<(u8, Pair<N>)> {
    let mut actions = vec![];
    s.legal_actions(&mut actions);
    actions
        .into_iter()
        .map(|a| {
            let mut child = s;
            child.play(a);
            let mut val = if let Some(v) = child.outcome() {
                [v.0; 2]
            } else {
                let key = child.key().unwrap();
                if let Some(v) = memo.get(&key) {
                    *v
                } else {
                    let next = labels(child, memo);
                    let p = usize::from(child.to_move());
                    let mut best = next[0].1;
                    for (_, x) in next {
                        if x[0][p] > best[0][p] {
                            best[0] = x[0];
                        }
                        if x[1][p] >= best[1][p] {
                            best[1] = x[1];
                        }
                    }
                    memo.insert(key, best);
                    best
                }
            };
            let (r, d) = s.reward(a);
            for row in &mut val {
                for (x, y) in row.iter_mut().zip(r.0) {
                    *x = d.mul_add(*x, y);
                }
            }
            (a, val)
        })
        .collect()
}

enum Fixture {
    R(Rolit<3>),
    B(Bargaining),
}
pub struct Case(Fixture);

impl Case {
    pub fn new(data: &str) -> Self {
        if data.contains(',') {
            let v: Vec<u8> = data.split(',').map(|x| x.parse().unwrap()).collect();
            return Self(Fixture::B(Bargaining::new(
                v[0],
                v[1],
                f64::from(v[2]) / 64.,
            )));
        }
        let mut s = Rolit::<3>::new(6);
        assert_eq!(data.len(), 48);
        for i in (0..48).step_by(2) {
            let a = u8::from_str_radix(&data[i..i + 2], 16).unwrap();
            let mut legal = vec![];
            s.legal_actions(&mut legal);
            assert!(legal.contains(&a));
            s.play(a);
        }
        assert_eq!(s.to_move(), 0);
        Self(Fixture::R(s))
    }

    pub fn labels(&self) -> Vec<(u8, [f64; 2])> {
        fn solve<const N: usize, G: Prior<Utility = GeneralSum<N>>>(s: G) -> Vec<(u8, [f64; 2])> {
            assert_eq!(s.to_move(), 0);
            labels(s, &mut HashMap::new())
                .into_iter()
                .map(|(a, x)| (a, [x[0][0], x[1][0]]))
                .collect()
        }
        match self.0 {
            Fixture::R(r) => solve(r),
            Fixture::B(b) => solve(b),
        }
    }

    pub fn evaluate(
        &self,
        swap: bool,
        rule: &str,
        mode: &str,
        budget: u32,
        informed: bool,
    ) -> Answer {
        let factor = match mode {
            "N" => 1.,
            "P+" | "C+" => 32.,
            "P-" | "C-" => 1. / 32.,
            _ => panic!(),
        };
        let range = (rule == "Range").then(|| match self.0 {
            Fixture::R(_) => 36.,
            Fixture::B(b) => f64::from(b.pie),
        });
        let u = Units {
            swap,
            factor,
            range,
            common: mode.starts_with('C'),
        };
        let rule = match rule {
            "Axis" | "Range" => "T16",
            x => x,
        };
        match self.0 {
            Fixture::R(r) => play(r, u, rule, budget, informed),
            Fixture::B(b) => play(b, u, rule, budget, informed),
        }
    }
}
