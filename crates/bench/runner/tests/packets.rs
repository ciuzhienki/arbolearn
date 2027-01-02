//! Measure the public driver with the library compiled as a dependency, without its internal test switches.

use arbolearn::driver::lockstep;
use arbolearn::game::{Game, ZeroSum};
use arbolearn::search::{Config, Error, Search, Spec};
use arbolearn::{driver, game};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::Instant;

#[path = "../../../../src/_testing/_uniform.rs"]
mod _testing;
#[path = "../../../../src/_testing/dice.rs"]
mod dice;
#[path = "../../../../src/_testing/othello.rs"]
mod othello;
#[path = "../../../../src/_testing/paid.rs"]
mod paid;

/// Summarize the full root reports after the timer stops. Compare these fingerprints only between builds with the same compiler.
fn fingerprint<G: Game<Utility = ZeroSum>>(trees: &[Search<G>]) -> u64 {
    let mut fingerprint = DefaultHasher::new();
    for tree in trees {
        assert!(tree.drained());
        let out = tree.outcome();
        format!(
            "{:?} {:?} {:?} {:?} {:?}",
            out.node_count(),
            out.value(),
            out.actions(),
            out.training_targets(),
            out.principal_variation()
        )
        .hash(&mut fingerprint);
    }
    fingerprint.finish()
}

fn measure<G: Game<Utility = ZeroSum>>(name: &str, root: G, k: u32) -> Result<(), Error> {
    let mut trees: Vec<_> = (0..80)
        .map(|seed| {
            let mut s = Search::new(
                root.clone(),
                Config {
                    seed,
                    ..Config::default()
                },
            );
            s.begin(Spec::halving(1024))?;
            Ok(s)
        })
        .collect::<Result<_, Error>>()?;
    let now = Instant::now();
    lockstep(&mut trees, &mut _testing::Uniform, k, || false)?;
    let ns = now.elapsed().as_nanos();
    let visits = trees.iter().map(|s| s.outcome().visits().0).sum::<u64>();
    let report = fingerprint(&trees);
    println!("lockstep {name} k={k} visits={visits} report={report} ns={ns}");
    Ok(())
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn cost_of_lockstep_packets() -> Result<(), Error> {
    for k in [1, 8, 32] {
        measure("othello", othello::Othello::new(), k)?;
        measure("dice", dice::Dice::new(5), k)?;
        measure("paid", paid::PaidZeroSum::new(59, 12, 7, true), k)?;
    }
    Ok(())
}
