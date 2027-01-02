//! A learner sees a fixed empirical model and random features. It never sees the task probabilities.
use std::array;

pub const LIVE: usize = 11;
pub const ACTIONS: usize = 4;
pub const WIDTH: usize = 32;
pub const FEATURES: usize = 16;
pub const HEAD: usize = 17 * WIDTH;
pub const BIAS: usize = HEAD + ACTIONS * WIDTH;
pub type Scores = [f64; LIVE * ACTIONS];
pub type Weights = [f64; BIAS + ACTIONS];
pub type Values = [f64; LIVE];
pub type Order = [[usize; ACTIONS]; LIVE];

pub struct Case<'a> {
    pub index: usize,
    pub n: usize,
    pub inputs: [[f64; FEATURES]; LIVE],
    pub initial: Weights,
    pub order: Order,
    events: &'a [u8],
}

impl<'a> Case<'a> {
    pub fn read(data: &mut &'a [u8]) -> Self {
        let index = data[0] as usize;
        let n = data[1] as usize;
        *data = &data[2..];
        assert!(matches!(n, 8 | 64));
        let mut next = || {
            let x = data[0] as usize;
            *data = &data[1..];
            x
        };
        let order: Order = array::from_fn(|_| array::from_fn(|_| next()));
        for mut rank in order {
            rank.sort_unstable();
            assert_eq!(rank, [0, 1, 2, 3]);
        }
        let mut number = || {
            let x = f64::from_le_bytes(data[..8].try_into().unwrap());
            assert!(x.is_finite());
            *data = &data[8..];
            x
        };
        let inputs = array::from_fn(|_| array::from_fn(|_| number()));
        let initial = array::from_fn(|_| number());
        let (events, after) = data.split_at(n * LIVE * ACTIONS);
        *data = after;
        Self {
            index,
            n,
            inputs,
            initial,
            order,
            events,
        }
    }
}

#[derive(Clone)]
pub struct Row {
    pub count: [u32; LIVE + 2],
    pub p: Values,
    pub leave: f64,
    pub success: f64,
}

pub type Bank = [Row; LIVE * ACTIONS];

impl Row {
    pub fn build(data: &Case<'_>) -> Bank {
        array::from_fn(|i| {
            let mut count = [0; LIVE + 2];
            for &x in &data.events[i * data.n..(i + 1) * data.n] {
                count[x as usize] += 1;
            }
            let n = data.n as u32;
            let numerator = n + 99 * (n - count[i / ACTIONS]);
            let leave = f64::from(numerator) / f64::from(100 * n);
            let p = array::from_fn(|j| 0.99 * (f64::from(count[j]) / data.n as f64));
            let success = f64::from(count[LIVE + 1]) / data.n as f64;
            Self {
                count,
                p,
                leave,
                success,
            }
        })
    }

    pub fn external(&self, s: usize, v: &Values) -> f64 {
        let mut x = self.success;
        for (i, p) in self.p.iter().enumerate() {
            if i != s && *p > 0. {
                x += p * v[i]
            }
        }
        x
    }
}

pub fn best(scores: &Scores, s: usize, ids: &Order) -> usize {
    let row = ids[s];
    let mut a = ACTIONS * s + row[0];
    for &id in &row[1..] {
        let k = ACTIONS * s + id;
        if scores[k] > scores[a] {
            a = k
        }
    }
    a
}

pub fn query(scores: &Scores, ids: &Order) -> usize {
    (0..LIVE).fold(0, |bits, i| {
        bits | ((best(scores, i, ids) % ACTIONS) << (2 * i))
    })
}

fn evaluate(bank: &Bank, policy: Option<[usize; LIVE]>) -> Values {
    let mut m = [[0.; LIVE + 1]; LIVE];
    for (s, row) in m.iter_mut().enumerate() {
        row[s] = 1.;
        let choices = &bank[s * 4..s * 4 + 4];
        for (a, choice) in choices.iter().enumerate() {
            let w = match policy {
                Some(pi) if pi[s] != a => continue,
                Some(_) => 1.,
                None => 0.25,
            };
            row[LIVE] += w * choice.success;
            for (entry, p) in row.iter_mut().zip(choice.p) {
                *entry -= p * w
            }
        }
    }
    for k in 0..LIVE {
        let pivot = m[k];
        assert!(pivot[k] > 1e-10);
        for row in &mut m[k + 1..] {
            let a = row[k] / pivot[k];
            for j in k..=LIVE {
                row[j] -= a * pivot[j]
            }
        }
    }
    let mut v = [0.; LIVE];
    for i in (0..LIVE).rev() {
        let mut rhs = m[i][LIVE];
        for (p, x) in m[i][i + 1..LIVE].iter().zip(&v[i + 1..]) {
            rhs -= p * x
        }
        v[i] = rhs / m[i][i];
    }
    v
}

pub fn direct(bank: &Bank, order: &Order) -> ([usize; LIVE], usize, f64, Values) {
    let mut pi = None;
    for round in 1..=128 {
        let v = evaluate(bank, pi);
        let mut residual = 0_f64;
        let improved = array::from_fn(|s| {
            let q: [f64; 4] = array::from_fn(|a| {
                let row = &bank[4 * s + a];
                row.external(s, &v) + row.p[s] * v[s]
            });
            let top = q.into_iter().fold(f64::NEG_INFINITY, f64::max);
            residual = residual.max((top - v[s]).abs());
            *order[s].iter().find(|&&a| q[a] >= top - 1e-12).unwrap()
        });
        if pi == Some(improved) {
            assert!(residual < 1e-10);
            return (improved, round, residual, v);
        }
        pi = Some(improved);
    }
    panic!("empirical solver did not converge")
}
