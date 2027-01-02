//! One sparse fitting pass. Model evaluation reads the full held-out menu.
mod model;
mod score;
mod signal;
mod training;
use arbolearn::rng::Rng;
use std::path::Path;

pub use score::{Model, evaluate};
pub use training::fit;

pub const K: usize = 4;
const D: usize = 24;
type Feature = [f64; D];

#[derive(Clone)]
pub struct Row {
    pub id: usize,
    pub count: u64,
    pub q: f64,
    pub target: [u64; 2],
    pub features: Feature,
}

pub struct Menu {
    pub group: usize,
    pub game: usize,
    pub phase: usize,
    pub rows: Vec<Row>,
}

pub fn bounds(beta: usize) -> (u64, u64) {
    match beta {
        1 => (6171993, 45605201),
        2 => (2270549, 123967790),
        _ => unreachable!(),
    }
}

pub fn load(path: &Path) -> Vec<Menu> {
    let bytes = std::fs::read(path).unwrap();
    let mut remaining = &bytes[..];
    let mut menus = Vec::new();
    while !remaining.is_empty() {
        let mut read = || {
            let v = u64::from_le_bytes(remaining[..8].try_into().unwrap());
            remaining = &remaining[8..];
            v
        };
        let group = read() as usize;
        let game = read() as usize;
        let phase = read() as usize;
        let n = read() as usize;
        assert_eq!(game, menus.len() % 16);
        assert_eq!(phase, menus.len() / 16);
        assert!((1..=362).contains(&n));
        let rows: Vec<_> = (0..n)
            .map(|_| {
                let id = read() as usize;
                let count = read();
                let q = read() as i64 as f64 / 1e9;
                let target = [read(), read()];
                let features = std::array::from_fn(|_| f64::from_bits(read()));
                assert!(id <= 361 && count > 0 && q.abs() <= 1.);
                assert_eq!(features[D - 1], 1.);
                for beta in 1..=2 {
                    let (lo, hi) = bounds(beta);
                    assert!((lo..=hi).contains(&target[beta - 1]));
                    let raw = 16777216. * (beta as f64 * q).exp();
                    assert!((raw - target[beta - 1] as f64).abs() <= 0.5000001);
                }
                Row {
                    id,
                    count,
                    q,
                    target,
                    features,
                }
            })
            .collect();
        assert!(rows.windows(2).all(|ab| ab[0].id < ab[1].id));
        assert_eq!(rows.last().unwrap().id, 361);
        assert!(
            rows.iter()
                .map(|r| r.count)
                .sum::<u64>()
                .abs_diff(1_000_000_000_000)
                < 100_000_000
        );
        menus.push(Menu {
            group,
            game,
            phase,
            rows,
        });
    }
    assert_eq!(menus.len(), 48);
    menus
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Match,
    Cross4,
    Cross3,
    Mean,
    Mean4,
    Mean3,
    Ordered,
    Plain4,
    Direct4,
    Subset,
    Hajek,
    Hajek4,
    Jack4,
    Log,
    Log4,
    Top,
    Top4,
    Quota,
    Ridge,
    TopRidge,
    QuotaRidge,
    DenseRidge,
    Dense,
    Dense4,
    Stratified,
    Prior,
    Power,
    Context4,
}

use Method::*;

pub const METHODS: [Method; 28] = [
    Match, Cross4, Cross3, Mean, Mean4, Mean3, Ordered, Plain4, Direct4, Subset, Hajek, Hajek4,
    Jack4, Log, Log4, Top, Top4, Quota, Ridge, TopRidge, QuotaRidge, DenseRidge, Dense, Dense4,
    Stratified, Prior, Power, Context4,
];

impl Method {
    pub fn parse(name: &str) -> Self {
        METHODS
            .into_iter()
            .find(|m| format!("{m:?}") == name)
            .unwrap()
    }
    fn top(self) -> bool {
        matches!(self, Top | Top4 | TopRidge)
    }
    fn quota(self) -> bool {
        matches!(self, Quota | QuotaRidge)
    }
    fn dense(self) -> bool {
        matches!(self, Dense | Dense4 | DenseRidge | Stratified)
    }
    fn ridge(self) -> bool {
        matches!(self, Ridge | TopRidge | QuotaRidge | DenseRidge)
    }
}

pub struct Job {
    pub method: Method,
    pub beta: usize,
    pub rate: f64,
    pub seed: u64,
}

fn streams(rng: &mut Rng) -> [u64; 4] {
    std::array::from_fn(|_| rng.next_u64())
}
