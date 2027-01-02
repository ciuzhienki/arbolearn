//! Measure two return transforms and read several backups from a shared search tree.

use arbolearn::{
    model::{Input, ModelSearch, Prediction, Transition},
    root::Rule,
    search::{Config, NodeKind, NodeView, Noise, Spec, Transform},
};
use std::io::{self, BufRead, Write};

const SITES: usize = 13;
const ACTIONS: [usize; 2] = [0, 1];
type Values = [f64; 2];
type Node<'a> = NodeView<'a, usize, f64>;

#[derive(Clone, Copy)]
enum State {
    Choice(usize),
    Weather(usize, usize),
}

struct Ring {
    fees: [u8; SITES],
    stride: usize,
    success: f64,
    old: [Values; SITES],
}

impl Ring {
    fn new(fees: [u8; SITES], stride: usize, wet: bool) -> Self {
        let mut game = Self {
            fees,
            stride: 1,
            success: if wet { 0.75 } else { 1. },
            old: [[0.; 2]; SITES],
        };
        // Two Bellman sweeps on the source model, then freeze both predictions.
        for _ in 0..2 {
            game.old = std::array::from_fn(|s| ACTIONS.map(|a| game.next(s, a)));
        }
        game.stride = stride;
        if wet && stride == 3 {
            game.success = 0.625;
        }
        game
    }

    fn destination(&self, s: usize, a: usize) -> usize {
        let left = a == usize::from(self.fees[s] >> 7);
        (s + if left {
            SITES - self.stride
        } else {
            self.stride
        }) % SITES
    }

    fn reward(&self, s: usize) -> f64 {
        f64::from(self.fees[s] & 127) / 256.
    }

    fn forecast(&self, s: usize) -> f64 {
        self.old[s][0].max(self.old[s][1])
    }

    fn next(&self, s: usize, a: usize) -> f64 {
        let q = |i| {
            let j = self.destination(s, i);
            self.reward(j) + 0.5 * self.forecast(j)
        };
        if self.success == 1. {
            q(a)
        } else {
            self.success * q(a) + (1. - self.success) * q(1 - a)
        }
    }

    fn decision(&self, s: usize, unit: Unit) -> Prediction<State, usize, f64> {
        let preferred = usize::from(self.old[s][1] > self.old[s][0]);
        let mut priors = vec![1., 1.];
        priors[preferred] = 3.;
        Prediction::Decision {
            handle: State::Choice(s),
            player: 0,
            value: unit.convert(self.forecast(s)),
            actions: ACTIONS.to_vec(),
            priors,
        }
    }

    fn step(&self, input: Input<State, usize>, unit: Unit) -> Transition<State, usize, f64> {
        let a = input.action;
        let j = match input.parent {
            State::Choice(s) if self.success == 1. => self.destination(s, a),
            State::Choice(s) => {
                return Transition {
                    reward: 0.,
                    discount: 1.,
                    child: Prediction::Chance {
                        handle: State::Weather(s, a),
                        value: unit.convert(self.old[s][a]),
                        outcomes: vec![(0, self.success), (1, 1. - self.success)],
                    },
                };
            }
            State::Weather(s, choice) => self.destination(s, choice ^ a),
        };
        Transition {
            reward: unit.convert(self.reward(j)),
            discount: 0.5,
            child: self.decision(j, unit),
        }
    }
}

#[derive(Clone, Copy)]
struct Unit {
    scale: f64,
    bound: f64,
}

impl Unit {
    fn new(exponent: i32, normalize: bool) -> Self {
        let scale = 2_f64.powi(exponent);
        Self {
            scale,
            bound: if normalize { scale } else { 1. },
        }
    }

    fn convert(self, x: f64) -> f64 {
        (x * self.scale) / self.bound
    }
}

// Replay the vote for the initial prediction. With complete local coverage, Covered removes the vote.
const WEIGHTS: [f64; 6] = [0., 0.5, 1., 2., 4., -1.];

fn replay(node: Node<'_>, w: f64) -> f64 {
    let value = node.evaluation().unwrap();
    if node.visits() == 0 {
        return value;
    }
    let mut total = 0.;
    let mut used = 0.;
    let mut all = true;
    for edge in node.edges() {
        if edge.visits == 0 {
            all = false;
            continue;
        }
        let weight = match node.kind() {
            NodeKind::Chance => edge.prior,
            _ => edge.visits as f64,
        };
        let q = edge.backup().unwrap().apply(replay(edge.child.unwrap(), w));
        total += weight * q;
        used += weight;
    }
    let n = node.visits() as f64;
    let votes = if w < 0. { f64::from(!all) } else { w };
    (votes * value + n * (total / used)) / (votes + n)
}

fn shape(node: Node<'_>, trace: &mut String) {
    let edges = ACTIONS.map(|a| node.edge(a).unwrap());
    let mask = edges.map(|e| u8::from(e.visits > 0));
    trace.push(char::from(b'0' + mask[0] + 2 * mask[1]));
    for e in edges {
        if let Some(child) = e.child {
            assert_eq!(child.visits() + 1, e.visits);
            shape(child, trace);
        }
    }
}

struct Record {
    played: usize,
    trace: String,
    q: Values,
    scale: f64,
    policy: f64,
    votes: [Values; WEIGHTS.len()],
}

fn search(game: &Ring, n: u32, transform: Transform, unit: Unit, mode: usize) -> Record {
    #[cfg(not(experimental))]
    assert_eq!(mode, 2);
    let root = game.decision(0, unit);
    let mut tree = ModelSearch::new(
        &root,
        Config {
            transform,
            #[cfg(experimental)]
            vote: Some(WEIGHTS[mode]),
            ..Config::default()
        },
    )
    .unwrap();
    tree.begin(Spec {
        noise: Noise::Zero,
        ..Spec::halving(n)
    })
    .unwrap();
    let mut pending = Vec::new();
    let mut calls = 0;
    while tree.outcome().stop_reason().is_none() {
        tree.step(1, &mut pending);
        if let Some(request) = pending.pop() {
            calls += 1;
            tree.resolve(request.token, &game.step(request.state, unit))
                .unwrap();
        }
        assert!(pending.is_empty() && calls <= n);
    }
    assert_eq!(calls, n);
    let out = tree.outcome();
    let mut trace = String::new();
    shape(out.root_node(), &mut trace);
    assert_eq!(trace.len(), 1 + n as usize);
    let edges = ACTIONS.map(|a| out.root_node().edge(a).unwrap());
    assert!(edges.iter().all(|e| e.visits * 2 == u64::from(n)));
    let q = edges.map(|e| e.value().unwrap());
    let votes =
        WEIGHTS.map(|w| edges.map(|e| e.backup().unwrap().apply(replay(e.child.unwrap(), w))));
    let zero = out.revalue(Rule::Visits).unwrap();
    for a in ACTIONS {
        let close = |x: f64| x.abs() <= 2e-14 * unit.convert(1.);
        assert!(close(votes[mode][a] - q[a]));
        assert!(close(
            votes[0][a] - zero.iter().find(|e| e.action == a).unwrap().value
        ));
    }
    let policy = out
        .actions()
        .iter()
        .find(|e| e.action == 0)
        .unwrap()
        .improved;
    Record {
        played: out.played_action().unwrap(),
        trace,
        q,
        scale: match transform {
            Transform::Standardized => out.standardized_scale(u64::from(n / 2)),
            Transform::Gumbel => {
                arbolearn::alloc::Sigma::DEFAULT.scale(n / 2)
                    / (q[0] - q[1]).abs().max(arbolearn::alloc::Sigma::MIN_SPAN)
            }
        },
        policy,
        votes,
    }
}

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for input in io::stdin().lock().lines() {
        let line = input?;
        let fields: [&str; 9] = line
            .split_whitespace()
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let [
            part,
            i,
            code,
            terrain,
            stride,
            visits,
            kind,
            power,
            normalize,
        ] = fields;
        assert_eq!(code.len(), SITES * 2);
        let fees =
            std::array::from_fn(|i| u8::from_str_radix(&code[2 * i..2 * i + 2], 16).unwrap());
        let terrain = match terrain {
            "dry" => false,
            "wet" => true,
            _ => panic!("terrain"),
        };
        let transform = match kind {
            "std" => Transform::Standardized,
            "range" => Transform::Gumbel,
            _ => panic!("transform"),
        };
        let game = Ring::new(fees, stride.parse().unwrap(), terrain);
        let (mode, bound) = match normalize {
            "bound" => (2, true),
            "raw" => (2, false),
            #[cfg(experimental)]
            "zero" => (0, false),
            #[cfg(experimental)]
            "half" => (1, false),
            #[cfg(experimental)]
            "two" => (3, false),
            #[cfg(experimental)]
            "four" => (4, false),
            #[cfg(experimental)]
            "covered" => (5, false),
            _ => panic!("invalid vote or unit"),
        };
        let unit = Unit::new(power.parse().unwrap(), bound);
        let row = search(&game, visits.parse().unwrap(), transform, unit, mode);
        let one = ACTIONS.map(|a| game.next(0, a));
        write!(
            out,
            "{part}\t{i}\t{}\t{stride}\t{visits}\t{kind}\t{power}\t{normalize}\t{}\t{}\t{}\t{}",
            fields[3], row.played, row.trace, row.scale, row.policy
        )?;
        for q in [one, row.q].into_iter().chain(row.votes) {
            write!(out, "\t{}\t{}", q[0], q[1])?;
        }
        writeln!(out)?;
    }
    out.flush()
}
