//! Shared game and market problems. Only the separate scoring path receives solved values.

#[path = "../defaults/method.rs"]
mod method;
#[allow(
    dead_code,
    reason = "The comparison also exports other policies and adapters."
)]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}

use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, ZeroSum},
    model::{self, ModelSearch, Prediction},
    rl::{
        Discrete,
        mdp::{Branch, Mdp},
        planning::{FiniteModel, Measured, Model},
    },
    rng::Rng,
    search::{Environment, Outcome, Search, StopReason},
};
use shared::othello::{Move, Othello, solver::Solver};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Play {
    pub action: u8,
    pub visits: u64,
    pub rows: u64,
    pub moves: u64,
    pub admitted: u64,
    pub tried: u64,
    pub peak: u64,
}

fn bit(a: usize) -> u64 {
    assert!(a < 64);
    1 << a
}

fn result<G: Environment>(out: Outcome<'_, G>, b: u32, rows: u64, moves: u64) -> Play
where
    G::Action: Into<usize>,
{
    let (visits, new) = out.visits();
    assert_eq!(visits, new);
    assert!(
        matches!(out.stop_reason(), Some(StopReason::Budget) if visits == u64::from(b))
            || matches!(out.stop_reason(), Some(StopReason::Solved) if visits <= u64::from(b))
    );
    let admitted = out
        .halving()
        .unwrap()
        .candidates()
        .fold(0, |v, a| v | bit(a.into()));
    let (mut tried, mut peak) = (0, 0);
    for (a, n, added) in out.visit_counts() {
        assert_eq!(n, added);
        if n != 0 {
            tried |= bit(a.into());
            peak = peak.max(n);
        }
    }
    let action = u8::try_from(out.played_action().unwrap().into()).unwrap();
    Play {
        action,
        visits,
        rows,
        moves,
        admitted,
        tried,
        peak,
    }
}

// Order tied weights independently of the label. Keep the first one in that order.
fn best<A: Copy + Into<usize>>(actions: &[A], priors: &[f32], moves: u64) -> Play {
    let i = (1..actions.len()).fold(0, |i, j| if priors[j] > priors[i] { j } else { i });
    Play {
        action: u8::try_from(actions[i].into()).unwrap(),
        rows: 1,
        moves,
        ..Play::default()
    }
}

fn order<A: Copy>(actions: &mut [A], priors: &mut [f32], seed: u64) {
    let mut zipped: Vec<_> = actions
        .iter()
        .copied()
        .zip(priors.iter().copied())
        .collect();
    Rng::new(!seed).shuffle(&mut zipped);
    for (i, (a, w)) in zipped.into_iter().enumerate() {
        actions[i] = a;
        priors[i] = w;
    }
}

struct Leaves {
    seed: u64,
    informed: bool,
    copies: u64,
    rows: u64,
    moves: u64,
}

impl Leaves {
    fn menu(&mut self, state: &Othello) -> Evaluated<Move, ZeroSum> {
        const CORNERS: u64 = 0x8100_0000_0000_0081;
        let mut row = Uniform::predict(state);
        if self.informed {
            for (&a, p) in row.actions.iter().zip(&mut row.priors) {
                if a < 64 {
                    let mut child = *state;
                    child.play(a);
                    self.moves += 1;
                    let replies = child.move_mask();
                    let gain = if CORNERS & bit(a.into()) == 0 { 1. } else { 4. };
                    *p = gain
                        / (1 + replies.count_ones() + 3 * (replies & CORNERS).count_ones()) as f32;
                }
            }
        }
        self.rows += 1;
        row
    }

    fn rollout(&mut self, mut board: Othello, number: u64) -> i32 {
        let key = board.key().unwrap();
        let stream = self.seed ^ number.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let low = Rng::new(stream ^ key as u64).next_u64();
        let mut rng = Rng::new(low ^ (key >> 64) as u64);
        while !board.is_over() {
            board.play(board.pick(rng.next_u64()));
            self.moves += 1;
        }
        board.result_for(0)
    }

    fn play(mut self, board: Othello, b: u32, root: &str) -> Play {
        if root == "Z" {
            let mut row = self.menu(&board);
            order(&mut row.actions, &mut row.priors, self.seed);
            return best(&row.actions, &row.priors, self.moves);
        }
        let (config, spec) = method::plan(root, b, self.seed);
        let mut tree = Search::new(board, config);
        tree.begin(spec).unwrap();
        driver::single_until(&mut tree, &mut self, 1, |s| s.visits().1 >= b.into()).unwrap();
        assert_eq!(tree.in_flight(), 0);
        result(tree.outcome(), b, self.rows, self.moves)
    }
}

impl Evaluator<Othello> for Leaves {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        assert_eq!(batch.len(), 1);
        let mut row = self.menu(batch[0]);
        let sum: i32 = (0..self.copies).map(|i| self.rollout(*batch[0], i)).sum();
        row.value = ZeroSum(f64::from(sum) / self.copies as f64);
        out.push(row);
    }
}

const GAMMA: f64 = 7. / 8.;
const FEE: f64 = 1. / 32.;
type Row = Vec<(u8, f64)>;

fn graph([change, shift, shock, old, new]: [i32; 5], horizon: usize) -> Mdp {
    let mut states = vec![vec![vec![]; 3]; 8 * (horizon + 1)];
    let price = |t: usize, z: usize| {
        let base = if t >= change as usize { 8 + shift } else { 8 };
        f64::from(base + (2 * z as i32 - 1) * shock) / 16.
    };
    for (s, actions) in states.iter_mut().take(8 * horizon).enumerate() {
        let (t, e, z) = (s / 8, (s % 8) / 2, s % 2);
        let stay = f64::from(if t + 1 < change as usize { old } else { new }) / 16.;
        for (a, d) in [0, 1, -1].into_iter().enumerate() {
            let next = e as i32 + d;
            if !(0..=3).contains(&next) {
                continue;
            }
            for k in 0..2 {
                let mut reward = -f64::from(d) * price(t, z) - f64::from(d.abs()) * FEE;
                if t + 1 == horizon {
                    reward += GAMMA * f64::from(next) * (price(t + 1, k) - FEE);
                }
                let probability = if z == k { stay } else { 1. - stay };
                actions[a].push(Branch::new(
                    probability,
                    8 * (t + 1) + 2 * next as usize + k,
                    reward,
                ));
            }
        }
    }
    Mdp::new(0, states).unwrap()
}

fn maximum(row: &Row) -> f64 {
    row.iter().map(|&(_, q)| q).reduce(f64::max).unwrap_or(0.)
}

fn backward(mdp: &Mdp) -> Vec<Row> {
    let mut rows = vec![Vec::new(); mdp.states()];
    let mut values = vec![0.; mdp.states()];
    for s in (0..mdp.states()).rev() {
        for &a in mdp.legal(s).unwrap() {
            let q = mdp
                .outcomes(s, a)
                .unwrap()
                .iter()
                .map(|b| b.probability * (b.reward + GAMMA * values[b.next]))
                .sum();
            rows[s].push((a as u8, q));
        }
        values[s] = maximum(&rows[s]);
    }
    rows
}

struct Market {
    terms: [i32; 5],
    mdp: Mdp,
    models: Vec<FiniteModel>,
}

impl Market {
    fn new(rng: &mut Rng) -> Self {
        let mut pick = |n| (rng.next_u64() % n) as i32;
        let terms = [
            2 + pick(3),
            6 * pick(2) - 3,
            1 + pick(2),
            12 + pick(4),
            1 + pick(4),
        ];
        let mdp = graph(terms, 6);
        // The forecasts use the old flat tariff and persistence throughout.
        let [_, _, shock, old, _] = terms;
        let forecast = backward(&graph([3, 0, shock, old, old], 2));
        let mut prior = vec![vec![0.; 3]; mdp.states()];
        let mut values = vec![0.; mdp.states()];
        for s in 0..48 {
            let row = &forecast[s % 8 + 8 * usize::from(s >= 40)];
            for &(a, q) in row {
                prior[s][usize::from(a)] = (1 + row.iter().filter(|&&(_, r)| r < q).count()) as f64;
            }
            values[s] = maximum(row);
        }
        let models = vec![
            FiniteModel::new(&mdp, GAMMA, None).unwrap(),
            FiniteModel::new(&mdp, GAMMA, Some(&values)).unwrap(),
            FiniteModel::with_policy(&mdp, GAMMA, &vec![0.; mdp.states()], &prior).unwrap(),
            FiniteModel::with_policy(&mdp, GAMMA, &values, &prior).unwrap(),
        ];
        Self { terms, mdp, models }
    }

    fn play(&self, slot: u8, seed: u64, informed: bool, rich: bool, b: u32, root: &str) -> Play {
        let s = usize::from(slot);
        assert!(s < 8);
        let observation = Discrete::new(s, self.mdp.legal(s).unwrap().to_vec());
        let mut measured =
            Measured::new(&self.models[2 * usize::from(informed) + usize::from(rich)]);
        let mut rows = Vec::new();
        measured.initial(&[&observation], &mut rows);
        let mut start = rows.pop().unwrap();
        let Prediction::Decision {
            actions, priors, ..
        } = &mut start
        else {
            panic!("missing decision")
        };
        order(actions, priors, seed);
        if root == "Z" {
            return best(actions, priors, 0);
        }
        let (config, spec) = method::plan(root, b, seed);
        let mut tree = ModelSearch::new(&start, config).unwrap();
        tree.begin(spec).unwrap();
        model::single_until(&mut tree, &mut measured, 1, |s| s.visits().1 >= b.into()).unwrap();
        let c = measured.counts();
        assert_eq!((c.initial_batches, c.initial_rows), (1, 1));
        assert_eq!(c.recurrent_batches, c.recurrent_rows);
        assert_eq!(tree.in_flight(), 0);
        result(tree.outcome(), b, (1 + c.recurrent_rows) as u64, 0)
    }
}

enum Task {
    Board(Othello, Vec<Move>),
    Storage(Box<Market>),
}

pub struct Panel {
    seed: u64,
    task: Task,
    labels: OnceLock<Vec<Row>>,
}

impl Panel {
    pub fn new(market: bool, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let task = if market {
            Task::Storage(Box::new(Market::new(&mut rng)))
        } else {
            loop {
                let mut board = Othello::new();
                let mut path = Vec::new();
                while !board.is_over() && (board.own | board.opp).count_zeros() > 12 {
                    let a = board.pick(rng.next_u64());
                    board.play(a);
                    path.push(a);
                }
                if !board.is_over() && board.move_mask().count_ones() >= 2 {
                    break Task::Board(board, path);
                }
            }
        };
        Self {
            seed,
            task,
            labels: OnceLock::new(),
        }
    }

    pub fn play(
        &self,
        slot: u8,
        seed: u64,
        informed: bool,
        rich: bool,
        visits: u32,
        root: &str,
    ) -> Play {
        match &self.task {
            Task::Board(board, _) => {
                assert_eq!(slot, 0);
                Leaves {
                    seed,
                    informed,
                    copies: if rich { 4 } else { 1 },
                    rows: 0,
                    moves: 0,
                }
                .play(*board, visits, root)
            }
            Task::Storage(m) => m.play(slot, seed, informed, rich, visits, root),
        }
    }

    fn labels(&self) -> &[Row] {
        self.labels.get_or_init(|| match &self.task {
            Task::Board(board, _) => vec![
                Solver::default()
                    .values(board)
                    .into_iter()
                    .map(|(a, q)| (a, q.into()))
                    .collect(),
            ],
            Task::Storage(m) => backward(&m.mdp),
        })
    }

    pub fn solve(&self) -> u64 {
        self.labels().iter().map(|r| r.len() as u64).sum()
    }

    pub fn describe(&self, slot: u8) -> String {
        let seed = self.seed;
        let prefix = match &self.task {
            Task::Board(board, path) => {
                assert_eq!(slot, 0);
                let path = path
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                format!("G|{seed}|{path}|{:016x}|{:016x}", board.own, board.opp)
            }
            Task::Storage(m) => {
                assert!(slot < 8);
                let terms = m.terms.map(|x| x.to_string()).join(",");
                format!("S|{seed}|{slot}|{terms}")
            }
        };
        let row = self.labels()[usize::from(slot)]
            .iter()
            .map(|(a, q)| format!("{a}:{q}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("{prefix}|{row}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_support_and_late_scoring() {
        let p = Panel::new(true, 77);
        for slot in 0..8 {
            let mask = match slot / 2 {
                0 => 3,
                3 => 5,
                _ => 7,
            };
            let z = p.play(slot, 32, true, false, 64, "Z");
            assert_eq!(z, p.play(slot, 32, true, true, 256, "Z"));
            assert_ne!(mask & bit(z.action.into()), 0);
            assert_eq!(
                z,
                Play {
                    action: z.action,
                    rows: 1,
                    ..Play::default()
                }
            );
            let x = p.play(slot, 32, false, true, 64, "Q16");
            assert_eq!((x.admitted, x.tried), (mask, mask));
            assert_eq!(x.visits, 64);
            assert!(x.peak * u64::from(mask.count_ones()) >= 64);
        }
        assert!(p.labels.get().is_none());
        assert_eq!(p.solve(), 120);
        assert_eq!(
            p.describe(0),
            "S|77|0|2,-3,2,12,4|0:0.11715236236341298,1:0.06637111236341298"
        );
    }

    #[test]
    fn game_origin_and_prior_work() {
        let p = Panel::new(false, 77);
        let z = p.play(0, 32, true, true, 64, "Z");
        assert_eq!((z.rows, z.moves, z.peak), (1, 4, 0));
        let x = p.play(0, 32, true, false, 64, "T4");
        assert_eq!(x.admitted, (1 << 25) | (1 << 33) | (1 << 41) | (1 << 49));
        assert_eq!(x.tried, x.admitted);
        assert!(p.labels.get().is_none());
    }
}
