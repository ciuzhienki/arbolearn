//! Run one frozen schedule on a pinned CPU. See protocol.md for the decisions.
//! The Python reader also solves the three models independently of the Rust code.

use base::rl::mdp::{Branch, Error, Mdp, Solution};
use prior::rl::mdp as old;
use std::collections::BTreeSet;
use std::hint::black_box;
use std::io::{self, Read, Write};
use std::time::Instant;

const ORDERS: [&[u8; 5]; 5] = [b"ABECD", b"BCADE", b"CDBEA", b"DECAB", b"EADBC"];
const FAMILIES: [[&str; 3]; 6] = [
    ["radio", "route", "margin"],
    ["radio", "margin", "route"],
    ["route", "radio", "margin"],
    ["route", "margin", "radio"],
    ["margin", "radio", "route"],
    ["margin", "route", "radio"],
];
type Rows = Vec<Vec<Vec<Branch>>>;

struct Draw(u64);

impl Draw {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) % n as u64) as usize
    }
}

#[derive(Clone, Copy)]
struct Solve {
    gamma: f64,
    tolerance: f64,
    limit: usize,
}

fn radio(mut draw: Draw) -> (Rows, Solve) {
    let power = (draw.below(3) + 1) as f64 / 256.;
    let fee = (draw.below(4) + 1) as f64 / 32.;
    let mut rows = Vec::new();
    for grade in 0_usize..8 {
        let down = (draw.below(3) + 1) as f64 / 8.;
        let up = (draw.below(3) + 1) as f64 / 8.;
        for previous in 0..8 {
            let mut row = Vec::new();
            for mode in 0..8 {
                let rate = (mode + 1) as f64;
                let delivered = if mode <= grade { rate } else { rate / 16. };
                let cost = if mode == previous { 0. } else { fee };
                let reward = delivered - power * rate * rate - cost;
                let edge = |p, g| Branch::new(p, 8 * g + mode, reward);
                row.push(vec![
                    edge(down, grade.saturating_sub(1)),
                    edge(1. - down - up, grade),
                    edge(up, (grade + 1).min(7)),
                ]);
            }
            rows.push(row);
        }
    }
    (
        rows,
        Solve {
            gamma: 0.875,
            tolerance: 2_f64.powi(-26),
            limit: 192,
        },
    )
}

fn route(mut draw: Draw) -> (Rows, Solve) {
    let mut rows = Vec::new();
    for stop in 0..=48 {
        let mut row = Vec::new();
        for d in 1..=8 {
            if stop + d > 48 {
                row.push(Vec::new());
                continue;
            }
            let fare = draw.below(32);
            let hold = if fare < 16 { 0.25 } else { 0.5 };
            let reward = -((16 + 4 * d + d * d + fare % 16) as f64) / 64.;
            row.push(vec![
                Branch::new(hold, stop, reward),
                Branch::new(1. - hold, stop + d, reward),
            ]);
        }
        rows.push(row);
    }
    (
        rows,
        Solve {
            gamma: 1.,
            tolerance: 2_f64.powi(-28),
            limit: 192,
        },
    )
}

fn margin(mut draw: Draw) -> (Rows, Solve) {
    let offset = draw.below(91);
    let parity = draw.below(2);
    let mut rows = Vec::new();
    for i in 0..96 {
        let gap = (1 + draw.below(7)) as f64 / 8.;
        let interior = (256 + draw.below(256)) as f64;
        let last = (1024 + draw.below(1024)) as f64;
        let rival = if (i + parity) % 2 == 1 {
            -1. - gap
        } else {
            -interior
        };
        let mut row = Vec::new();
        for (j, r) in [-1., rival, rival, rival, -1., -last]
            .into_iter()
            .enumerate()
        {
            let mut edge = Branch::new(1., (offset + i) % 91 + j, r);
            if j == 5 {
                edge.discount = 0.;
            }
            row.push(vec![edge]);
        }
        rows.push(row);
    }
    (
        rows,
        Solve {
            gamma: 1.,
            tolerance: 0.,
            limit: 128,
        },
    )
}

struct Pair {
    model: Mdp,
    prior: old::Mdp,
    legal: usize,
    outcomes: usize,
    fingerprint: u64,
}

impl Pair {
    fn new(rows: Rows) -> Self {
        let previous = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|law| {
                        law.iter()
                            .map(|b| old::Branch {
                                probability: b.probability,
                                next: b.next,
                                reward: b.reward,
                                discount: b.discount,
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let prior = old::Mdp::new(0, previous).unwrap();
        let model = Mdp::new(0, rows).unwrap();
        assert_eq!(model.states(), prior.states());
        assert_eq!(model.actions(), prior.actions());
        let (mut legal, mut outcomes) = (0, 0);
        let mut fingerprint = 0xcbf29ce484222325_u64;
        // A word-wise check on the full legal model, including the empty slots.
        let mut add = |word: u64| {
            fingerprint = (fingerprint ^ word).wrapping_mul(0x100000001b3);
        };
        for i in 0..model.states() {
            assert_eq!(model.legal(i), prior.legal(i));
            for j in 0..model.actions() {
                let a = model.outcomes(i, j).unwrap_or_default();
                let b = prior.outcomes(i, j).unwrap_or_default();
                assert_eq!(a.len(), b.len());
                add(a.len() as u64);
                legal += usize::from(!a.is_empty());
                outcomes += a.len();
                for (x, y) in a.iter().zip(b) {
                    assert_eq!(x.next, y.next);
                    add(x.next as u64);
                    for (u, v) in [
                        (x.probability, y.probability),
                        (x.reward, y.reward),
                        (x.discount, y.discount),
                    ] {
                        assert_eq!(u.to_bits(), v.to_bits());
                        add(u.to_bits());
                    }
                }
            }
        }
        Self {
            model,
            prior,
            legal,
            outcomes,
            fingerprint,
        }
    }

    fn checked(&self, arm: u8, solve: Solve, answer: &Solution) {
        let Solve {
            gamma: g,
            tolerance: t,
            limit: n,
        } = solve;
        let check = |values: &[f64], actions: &[Option<usize>], sweeps: usize, residual: f64| {
            assert_eq!(sweeps, answer.sweeps);
            assert_eq!(residual.to_bits(), answer.residual.to_bits());
            assert_eq!(actions, answer.actions.as_slice());
            assert_eq!(values.len(), answer.values.len());
            assert!(
                values
                    .iter()
                    .zip(&answer.values)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        };
        if arm == b'D' {
            let r = black_box(&self.prior).value_iteration(g, t, n).unwrap();
            check(&r.values, &r.actions, r.sweeps, r.residual);
        } else {
            let model = black_box(&self.model);
            let r = match arm {
                b'A' | b'E' => model.dense_value_iteration(g, t, n),
                b'B' => model.value_iteration(g, t, n),
                b'C' => model.screened_value_iteration(g, t, n),
                _ => unreachable!(),
            }
            .unwrap();
            check(&r.values, &r.actions, r.sweeps, r.residual);
        }
    }

    fn reject(&self, g: f64, t: f64, n: usize, err: Error, prev: old::Error) {
        assert_eq!(self.model.value_iteration(g, t, n).unwrap_err(), err);
        assert_eq!(self.model.dense_value_iteration(g, t, n).unwrap_err(), err);
        assert_eq!(
            self.model.screened_value_iteration(g, t, n).unwrap_err(),
            err
        );
        assert_eq!(self.prior.value_iteration(g, t, n).unwrap_err(), prev);
    }
}

fn oracle(m: &Mdp, solve: Solve) -> Result<Solution, Error> {
    let mut values = vec![0.; m.states()];
    let mut next = values.clone();
    let mut actions = vec![None; m.states()];
    for sweeps in 0..=solve.limit {
        let mut residual = 0_f64;
        for i in 0..m.states() {
            let mut leader = None;
            let mut best = 0.;
            for &a in m.legal(i).unwrap() {
                let q = m.action_value(i, a, solve.gamma, &values)?;
                if leader.is_none() || q > best {
                    leader = Some(a);
                    best = q;
                }
            }
            actions[i] = leader;
            next[i] = best;
            residual = residual.max((best - values[i]).abs());
        }
        if residual <= solve.tolerance || sweeps == solve.limit {
            return Ok(Solution {
                values,
                actions,
                sweeps,
                residual,
            });
        }
        std::mem::swap(&mut next, &mut values);
    }
    unreachable!()
}

fn preflight() {
    assert_eq!(usize::BITS, 64);
    assert_eq!(size_of::<Branch>(), 32);
    assert_eq!(size_of::<Vec<Branch>>(), 24);
    let mut first = vec![vec![Branch::new(1., 1, -100.)]; 6];
    first[0][0] = Branch {
        discount: 0.,
        ..Branch::new(1., 1, -0.)
    };
    first[1][0].reward = 14.;
    let second = vec![vec![Branch::new(1., 1, -1.)]; 6];
    let pair = Pair::new(vec![first, second]);
    let solve = Solve {
        gamma: 1.,
        tolerance: 0.,
        limit: 16,
    };
    let answer = oracle(&pair.model, solve).unwrap();
    assert_eq!(answer.actions[0], Some(0));
    assert_eq!(answer.values[0].to_bits(), (-0_f64).to_bits());
    for arm in *b"ABCDE" {
        pair.checked(arm, solve, &answer);
    }
    for (g, t, n) in [(1., 0., 0), (1., -1., 10), (f64::NAN, 0., 20)] {
        pair.reject(g, t, n, Error::Iteration, old::Error::Iteration);
    }
    let mut row = vec![vec![Branch::new(1., 0, -f64::MAX / 16.)]; 6];
    row[1][0].reward = -f64::MAX / 256.;
    let bad = Pair::new(vec![row]);
    let check = Solve {
        limit: 241,
        ..solve
    };
    assert_eq!(oracle(&bad.model, check).unwrap_err(), Error::NonFinite);
    bad.reject(1., 0., check.limit, Error::NonFinite, old::Error::NonFinite);
}

fn main() {
    preflight();
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut out = io::stdout().lock();
    let mut seeds = BTreeSet::new();
    for (group, line) in input.lines().enumerate() {
        let (index, seed) = line.split_once('\t').unwrap();
        assert_eq!(index.parse::<usize>().unwrap(), group);
        let seed = seed.parse::<u64>().unwrap();
        assert!(group < 40 && seeds.insert(seed));
        for family in FAMILIES[(seed % 6) as usize] {
            let (rows, solve) = match family {
                "radio" => radio(Draw(seed)),
                "route" => route(Draw(seed)),
                "margin" => margin(Draw(seed)),
                _ => unreachable!(),
            };
            let pair = Pair::new(rows);
            let answer = oracle(&pair.model, solve).unwrap();
            let order = ORDERS[group % ORDERS.len()];
            for &arm in order {
                pair.checked(arm, solve, &answer);
            }
            let mut times = [0_u128; 10];
            for (slot, &arm) in times.iter_mut().zip(order.iter().chain(order.iter().rev())) {
                let start = Instant::now();
                pair.checked(arm, solve, &answer);
                *slot = start.elapsed().as_nanos();
                assert!(*slot > 0);
            }
            let value = answer
                .values
                .iter()
                .map(|x| format!("{:016x}", x.to_bits()))
                .collect::<Vec<_>>()
                .join(",");
            let actions = answer
                .actions
                .iter()
                .map(|x| x.map_or_else(|| "-".to_owned(), |a| a.to_string()))
                .collect::<Vec<_>>()
                .join(",");
            write!(out, "{group}\t{seed}\t{family}\t{}\t{}\t{}\t{}\t{}\t{:016x}\t{}\t{:016x}\t{value}\t{actions}",
                std::str::from_utf8(order).unwrap(), pair.model.states(), pair.model.actions(), pair.legal,
                pair.outcomes, pair.fingerprint, answer.sweeps, answer.residual.to_bits()).unwrap();
            for ns in times {
                write!(out, "\t{ns}").unwrap();
            }
            writeln!(out).unwrap();
            out.flush().unwrap();
        }
    }
    assert_eq!(seeds.len(), 40);
}
