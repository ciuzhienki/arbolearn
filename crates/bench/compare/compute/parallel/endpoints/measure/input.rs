//! The root forecasts for Go are measured lookups. Only the Stations online path runs the trained CPU network during each action request.

#[path = "../../neural/model.rs"]
pub mod model;

use arbolearn::rl::Discrete;
use arbolearn::rng::Rng;
use std::{fs, path::Path};

pub const LOW: u64 = 6_171_993;
pub const HIGH: u64 = 45_605_201;

pub struct Row {
    pub root: Discrete<usize, usize>,
    pub prior: Vec<u64>,
    pub scores: Vec<f64>,
    pub multipliers: Vec<u64>,
    pub mean: f64,
}

fn multiplier(score: f64) -> u64 {
    assert!((-1.0..=1.0).contains(&score));
    ((1 << 24) as f64 * score.exp()).round_ties_even() as u64
}

impl Row {
    fn new(index: usize, prior: Vec<u64>, scores: Vec<f64>, multipliers: Vec<u64>) -> Self {
        let n = prior.len();
        assert_eq!(n, scores.len());
        assert_eq!(n, multipliers.len());
        assert!(n > 0 && !prior.contains(&0));
        assert!(scores.iter().all(|q| (-1.0..=1.0).contains(q)));
        assert!(multipliers.iter().all(|m| (LOW..=HIGH).contains(m)));
        let mut total = 0u128;
        let mut moment = 0.;
        for i in 0..n {
            let w = u128::from(prior[i]) * u128::from(multipliers[i]);
            total += w;
            moment += w as f64 * scores[i];
        }
        Self {
            root: Discrete::new(index, (0..n).collect::<Vec<_>>()),
            prior,
            scores,
            multipliers,
            mean: moment / total as f64,
        }
    }
}

struct Network {
    model: model::Model,
    features: Vec<f32>,
    board: model::Board,
    starts: Vec<usize>,
}

impl Network {
    fn value(&self, s: usize, a: usize) -> f64 {
        let gain = self.board.gain(0, s / 32, s % 32, a);
        let child = 1024 + (s % 32) * 32 + a;
        (f64::from(gain) / 32. + self.model.value(&self.features, child)) / 2.
    }
}

pub struct Inputs {
    pub rows: Vec<Row>,
    network: Option<Network>,
}

impl Inputs {
    pub fn score(&self, state: usize, action: usize) -> f64 {
        match &self.network {
            None => self.rows[state].scores[action],
            Some(net) => net.value(net.starts[state], action),
        }
    }

    pub fn multiplier(&self, state: usize, a: usize, q: f64) -> u64 {
        if self.network.is_some() {
            multiplier(q)
        } else {
            self.rows[state].multipliers[a]
        }
    }

    pub fn stations(weights: &Path, seed: u32, count: usize, online: bool) -> Self {
        let mut starts: Vec<usize> = (0..1024).collect();
        Rng::new(seed.into()).shuffle(&mut starts);
        assert!(count <= starts.len());
        starts.truncate(count);
        let net = Network {
            model: model::Model::read(weights).unwrap(),
            features: model::features(seed),
            board: model::Board::new(seed),
            starts,
        };
        let rows = net
            .starts
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let gains: [i32; 32] =
                    std::array::from_fn(|a| net.board.gain(0, s / 32, s % 32, a));
                let prior = gains
                    .iter()
                    .map(|g| {
                        let rank = gains.iter().filter(|&x| x > g).count();
                        32 >> rank.min(5)
                    })
                    .collect();
                let scores: Vec<_> = (0..32).map(|a| net.value(s, a)).collect();
                let multipliers = scores.iter().copied().map(multiplier).collect();
                Row::new(i, prior, scores, multipliers)
            })
            .collect();
        Self {
            rows,
            network: online.then_some(net),
        }
    }

    pub fn boards(path: &Path) -> Self {
        let rows = fs::read_to_string(path)
            .unwrap()
            .lines()
            .enumerate()
            .map(|(r, line)| {
                let mut fields = line.split_ascii_whitespace();
                let n: usize = fields.next().unwrap().parse().unwrap();
                let prior = fields
                    .by_ref()
                    .take(n)
                    .map(|f| f.parse().unwrap())
                    .collect();
                let scores = fields
                    .by_ref()
                    .take(n)
                    .map(|f| f.parse::<f64>().unwrap() / 1e9)
                    .collect();
                let m = fields
                    .by_ref()
                    .take(n)
                    .map(|f| f.parse().unwrap())
                    .collect();
                assert_eq!(fields.next(), None);
                Row::new(r, prior, scores, m)
            })
            .collect::<Vec<_>>();
        assert!(!rows.is_empty());
        Self {
            rows,
            network: None,
        }
    }
}
