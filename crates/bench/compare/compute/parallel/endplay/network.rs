//! Bounded model calls. Preserve order and never send terminal states to the model.

use crate::{
    Othello,
    interface::{Leaf, Predict, terminal, value},
};
#[cfg(feature = "cuda")]
use arbolearn_burn::CudaResidual;
#[cfg(feature = "network")]
use arbolearn_burn::{CpuResidual, ResidualConfig};
use std::{collections::HashSet, time::Instant};

pub const LIMIT: usize = 256;

pub enum Model {
    Fixture,
    #[cfg(feature = "network")]
    Cpu(Box<CpuResidual>),
    #[cfg(feature = "cuda")]
    Cuda(Box<CudaResidual>),
}

impl Model {
    pub fn load(name: &str, path: &str) -> Self {
        if name == "fixture" {
            assert_eq!(path, "-");
            return Self::Fixture;
        }
        #[cfg(feature = "network")]
        {
            let config = ResidualConfig {
                image: [8, 8, 2],
                width: 64,
                blocks: 2,
                actions: 65,
                values: 1,
            };
            let bytes = std::fs::read(path).unwrap();
            assert_eq!(bytes.len(), 1_675_776);
            let w: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            match name {
                "cpu" => {
                    return Self::Cpu(Box::new(CpuResidual::from_weights(config, &w).unwrap()));
                }
                #[cfg(feature = "cuda")]
                "cuda" | "winograd" => {
                    let load = if name == "winograd" {
                        CudaResidual::from_weights_winograd
                    } else {
                        CudaResidual::from_weights
                    };
                    return Self::Cuda(Box::new(load(config, &w, 0).unwrap()));
                }
                _ => {}
            }
        }
        panic!("backend not available: {name}")
    }

    pub fn scores(&self, x: &[f32]) -> Vec<f32> {
        assert!(!x.is_empty() && x.len().is_multiple_of(128));
        assert!(x.len() <= LIMIT * 128);
        let out = match self {
            Self::Fixture => {
                let mut scores = Vec::with_capacity(66 * x.len() / 128);
                for board in x.as_chunks::<128>().0 {
                    let sign = board
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|a| a[0] - a[1])
                        .sum::<f32>();
                    scores.extend((0..65).map(|a| (a % 7) as f32 * 0.1));
                    scores.push(sign / 64.);
                }
                scores
            }
            #[cfg(feature = "network")]
            Self::Cpu(net) => net.predict(x).unwrap(),
            #[cfg(feature = "cuda")]
            Self::Cuda(net) => net.predict(x).unwrap(),
        };
        assert_eq!(out.len(), 66 * (x.len() / 128));
        out
    }
}

pub fn encode(board: Othello, x: &mut Vec<f32>) {
    for i in 0..64 {
        let bit = 1_u64 << i;
        x.push(f32::from(board.own & bit != 0));
        x.push(f32::from(board.opp & bit != 0));
    }
}

fn decode(board: Othello, row: &[f32]) -> Leaf {
    let mut moves = Vec::new();
    board.legal_moves(&mut moves);
    assert!(!moves.is_empty() && moves.windows(2).all(|p| p[0] < p[1]));
    let mut scores: Vec<_> = moves.iter().map(|&a| row[a as usize]).collect();
    arbolearn::root::softmax_priors(&mut scores).unwrap();
    assert!(scores.iter().all(|p| p.is_finite() && *p > 0.));
    let sign = if board.to_move == 0 { 1. } else { -1. };
    let value = f64::from(row[65]) * sign;
    assert!((-1. ..=1.).contains(&value));
    Leaf {
        board,
        value,
        legal: moves.into_iter().zip(scores).collect(),
    }
}

#[derive(Default)]
pub struct Work {
    pub waves: usize,
    pub terminal: usize,
    pub calls: Vec<usize>,
    pub model_ns: u128,
    pub seen: Option<HashSet<Othello>>,
}

pub struct Provider<'a> {
    pub model: &'a Model,
    pub work: Work,
}

impl Predict for Provider<'_> {
    fn batch(&mut self, boards: &[Othello]) -> Vec<Leaf> {
        assert!(!boards.is_empty());
        self.work.waves += 1;
        let mut out = Vec::with_capacity(boards.len());
        let mut x = Vec::with_capacity(boards.len().min(LIMIT) * 128);
        let mut next = 0;
        while next < boards.len() {
            let start = next;
            x.clear();
            while next < boards.len() && x.len() < LIMIT * 128 {
                let board = boards[next];
                if !terminal(board) {
                    if let Some(seen) = &mut self.work.seen {
                        seen.insert(board);
                    }
                    encode(board, &mut x);
                }
                next += 1;
            }
            let scores = if x.is_empty() {
                Vec::new()
            } else {
                let begin = Instant::now();
                let scores = self.model.scores(&x);
                self.work.model_ns += begin.elapsed().as_nanos();
                self.work.calls.push(x.len() / 128);
                scores
            };
            let mut rows = scores.as_chunks::<66>().0.iter();
            for &board in &boards[start..next] {
                let leaf = if terminal(board) {
                    self.work.terminal += 1;
                    Leaf {
                        board,
                        value: value(board),
                        legal: Vec::new(),
                    }
                } else {
                    decode(board, rows.next().unwrap())
                };
                out.push(leaf);
            }
            assert!(rows.next().is_none());
        }
        out
    }
}
