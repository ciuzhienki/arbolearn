//! Run the same host requests through first-use and resident decisions.

#[cfg(feature = "cuda")]
#[path = "../warp/algebra.rs"]
mod algebra;
#[cfg(feature = "cuda")]
#[path = "../waves/bounds.rs"]
mod bounds;
pub mod cpu;
#[cfg(feature = "cuda")]
#[path = "../warp/finish.rs"]
mod finish;
#[cfg(feature = "cuda")]
mod gpu;
#[path = "../segments/kernel.rs"]
mod kernel;
#[path = "../segments/layout.rs"]
pub mod layout;
#[cfg(feature = "cuda")]
#[path = "../neural/model.rs"]
pub mod model;
#[cfg(feature = "cuda")]
#[allow(dead_code)]
#[path = "../neural/device_kernel.rs"]
mod original;
#[cfg(feature = "cuda")]
#[path = "../warp/stage.rs"]
mod stage;
mod timing;
#[path = "../waves/world.rs"]
pub mod world;

pub use layout::Table;
use std::{
    collections::BTreeSet,
    io::{self, BufRead},
};

pub const C: f64 = 0.25;

struct Cell {
    key: String,
    width: usize,
    n: usize,
    seed: u32,
    order: u64,
}

impl Cell {
    fn parse(line: &str, formal: bool) -> Self {
        let fields: [&str; 5] = line
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let [key, width, n, seed, order] = fields;
        let cell = Self {
            key: key.to_owned(),
            width: width.parse().unwrap(),
            n: n.parse().unwrap(),
            seed: seed.parse().unwrap(),
            order: order.parse().unwrap(),
        };
        assert!(key.len() <= 64 && key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'));
        assert!(matches!(cell.width, 4 | 32) && matches!(cell.n, 1 | 64 | 1024));
        if formal {
            assert_eq!(cell.seed >> 24, 0x78);
        }
        cell
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().expect("expected a run mode");
    assert!(args.next().is_none());
    let (gpu, groups) = match mode.as_str() {
        "cpu" => (false, 1),
        #[cfg(feature = "cuda")]
        "quick" => (true, 1),
        #[cfg(feature = "cuda")]
        "paired" => (true, 5),
        _ => panic!("unsupported mode for this build"),
    };
    let mut seen = BTreeSet::new();
    for line in io::stdin().lock().lines() {
        let cell = Cell::parse(&line.unwrap(), mode == "paired");
        assert!(seen.insert(cell.key.clone()));
        timing::run(&cell, gpu, groups);
    }
    assert!(!seen.is_empty());
}
