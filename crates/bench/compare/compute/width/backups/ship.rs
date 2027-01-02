//! Eight shipments. The search always pays the actual contract.
//! Only the prior and the rollout can use a different forecast.

use arbolearn::{
    driver::{Evaluated, Evaluator, Uniform},
    game::Game,
    rng::Rng,
    search::Search,
};
use std::sync::OnceLock;

use crate::{Play, monitor};

const SCALE: f64 = 1024.;

#[derive(Clone, Copy)]
struct Route {
    price: [u8; 8],
    contract: u8,
    day: u8,
    sent: u8,
}

impl Route {
    fn generate(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let i = rng.index(26).unwrap() as u8;
        Self {
            contract: if i < 13 { 8 + i } else { 23 + i },
            price: std::array::from_fn(|_| rng.index(12).unwrap() as u8),
            day: 0,
            sent: 0,
        }
    }

    fn forecast(self, correct: bool) -> u8 {
        if correct {
            self.contract
        } else {
            56 - self.contract
        }
    }

    fn quota(self, target: u8) -> u8 {
        target
            .saturating_sub(self.sent)
            .div_ceil(8 - self.day)
            .min(7)
    }

    fn payment(self, a: u8, target: u8) -> i32 {
        let cash = if self.day == 7 {
            28 * i32::from((self.sent + a).min(target))
        } else {
            0
        };
        cash - i32::from(a) * i32::from(self.price[self.day as usize] + a)
    }

    fn estimate(mut self, target: u8) -> i32 {
        let mut total = 0;
        while self.day < 8 {
            let a = self.quota(target);
            total += self.payment(a, target);
            self.play(a);
        }
        total
    }
}

impl Game for Route {
    type Action = u8;
    type Utility = f64;
    const REWARDS: bool = true;
    const ACYCLIC_KEYS: bool = true;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.day < 8 {
            out.extend(0..8);
        }
    }

    fn play(&mut self, a: u8) {
        self.day += 1;
        self.sent += a;
    }

    fn key(&self) -> Option<u128> {
        Some(u128::from(self.day) * 64 + u128::from(self.sent))
    }

    fn reward(&self, a: u8) -> (f64, f64) {
        (f64::from(self.payment(a, self.contract)) / SCALE, 1.)
    }

    fn outcome(&self) -> Option<f64> {
        (self.day == 8).then_some(0.)
    }
}

struct Leaves {
    prior: u8,
    target: u8,
    moves: u64,
}

impl Evaluator<Route> for Leaves {
    fn evaluate(&mut self, batch: &[&Route], out: &mut Vec<Evaluated<u8, f64>>) {
        let [state] = batch else { panic!("one row") };
        let q = state.quota(self.prior);
        let mut row = Uniform::predict(*state);
        for (&a, w) in row.actions.iter().zip(&mut row.priors) {
            let d = f32::from(1 + q.abs_diff(a));
            *w = 1. / (d * d);
        }
        row.value = f64::from(state.estimate(self.target)) / SCALE;
        self.moves += u64::from(8 - state.day);
        out.push(row);
    }
}

pub struct Panel {
    seed: u64,
    board: Route,
    values: OnceLock<[i32; 8]>,
}

impl Panel {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            board: Route::generate(seed),
            values: OnceLock::new(),
        }
    }

    pub fn play(&self, key: u64, prior: bool, value: bool, b: u32, root: &str) -> Play {
        let mut leaves = Leaves {
            prior: self.board.forecast(prior),
            target: self.board.forecast(value),
            moves: 0,
        };
        if root == "Z" {
            return Play {
                action: self.board.quota(leaves.prior),
                rows: 1,
                ..Play::default()
            };
        }
        let (cfg, spec) = crate::plan(root, b, key);
        let mut tree = Search::new(self.board, cfg);
        tree.begin(spec).unwrap();
        let rows = monitor::run(&mut tree, &mut leaves, b);
        let out = tree.outcome();
        let mut play = Play {
            action: out.played_action().unwrap(),
            rows,
            moves: leaves.moves,
            visits: out.visits().0,
            admitted: out
                .halving()
                .unwrap()
                .candidates()
                .fold(0, |m, a| m | (1 << a)),
            ..Play::default()
        };
        for (a, visits, new) in out.visit_counts() {
            assert_eq!(visits, new);
            if visits > 0 {
                play.tried |= 1 << a;
                play.peak = play.peak.max(visits);
            }
        }
        play
    }

    pub fn solve(&self) -> u64 {
        self.values.get_or_init(|| solve(self.board)).len() as u64
    }

    pub fn describe(&self) -> String {
        let scores = self.values.get().expect("score after play");
        let prices = self.board.price.map(|p| p.to_string()).join(",");
        let labels = scores
            .iter()
            .enumerate()
            .map(|(a, x)| format!("{a}:{x}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("R|{}|{}|{prices}|{labels}", self.seed, self.board.contract)
    }
}

// Work backwards over remaining decisions. Account for the contract on the final edge.
fn solve(mut state: Route) -> [i32; 8] {
    let mut values = [0_i32; 57];
    for day in (1..8).rev() {
        state.day = day;
        let next = values;
        for sent in 0..=7 * day {
            state.sent = sent;
            values[sent as usize] = (0..8)
                .map(|a| state.payment(a, state.contract) + next[(sent + a) as usize])
                .max()
                .unwrap();
        }
    }
    state.day = 0;
    state.sent = 0;
    std::array::from_fn(|a| state.payment(a as u8, state.contract) + values[a])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forecasts_diverge_then_true_payment_closes_the_contract() {
        let mut q = Route {
            contract: 8,
            price: [0; 8],
            day: 0,
            sent: 0,
        };
        assert_eq!(
            (q.quota(q.forecast(true)), q.quota(q.forecast(false))),
            (1, 6)
        );
        assert_eq!((q.estimate(8), q.estimate(48)), (216, 1056));
        assert_eq!(solve(q)[1], 216);
        assert_eq!(solve(q)[0], 214);
        q.day = 7;
        q.sent = 9;
        assert_eq!((q.quota(8), q.quota(48)), (0, 7));
        assert_eq!(q.reward(7).0 * SCALE, 175.);
        assert_eq!(q.estimate(48), 399);
        q.play(7);
        assert_eq!(q.outcome(), Some(0.));
    }

    #[test]
    fn equal_totals_merge_after_different_payments() {
        let mut a = Route::generate(9);
        a.price = [0, 9, 2, 3, 4, 5, 6, 7];
        let mut b = a;
        for k in [1, 2] {
            a.play(k);
            b.play(3 - k);
        }
        assert_eq!(a.key(), b.key());
        assert_eq!(a.estimate(30), b.estimate(30));
        assert_ne!(a.forecast(true), a.forecast(false));
    }
}
