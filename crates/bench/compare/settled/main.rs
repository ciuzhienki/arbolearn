//! Fixed-root, pure execution comparison. No policy labels or reuse.
mod audit;
mod search;
mod tasks;
mod timing;

use arbolearn::{rl::Step, rng::Rng, sampled::TreeConfig};
use std::fmt::Debug;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Root<S> = (S, u64);
const ROOTS: usize = 25_600;

trait Model: Clone {
    type Action: Copy + PartialEq + Debug;
    fn propose(slot: usize, rng: &mut Rng) -> Self::Action;
    fn simulate(&self, action: Self::Action, seed: u64) -> Result<Step<Self>>;
    fn bits(action: Self::Action) -> u64;
}

#[derive(Clone, Copy)]
enum Run {
    Audit,
    Time,
}

impl Run {
    fn compare<S: Model>(
        self,
        task: &str,
        mut roots: Vec<Root<S>>,
        config: TreeConfig,
    ) -> Result<()> {
        assert_eq!(roots.len(), ROOTS);
        Rng::new(196_000_000).shuffle(&mut roots);
        match self {
            Self::Audit => audit::run(task, &roots, config),
            Self::Time => timing::run(task, &roots, config),
        }
    }
}

fn main() -> Result<()> {
    let run = match std::env::args().collect::<Vec<_>>().as_slice() {
        [_, mode] if mode == "audit" => Run::Audit,
        [_, mode] if mode == "time" => Run::Time,
        _ => return Err("expected audit or time".into()),
    };
    println!(
        "{}",
        match run {
            Run::Audit => audit::HEADER,
            Run::Time => timing::HEADER,
        }
    );
    tasks::run(run)
}
