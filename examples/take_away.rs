//! Take one or two stones. The player who takes the last stone wins.

mod common;

use arbolearn::driver::{self, Evaluated, Evaluator, Uniform};
use arbolearn::game::ZeroSum;
use arbolearn::search::{Config, Error, Proof, RootPolicy, Search, Spec};
use common::Pile;

/// Uniform priors and a solver for positions that win in one move.
#[derive(Default)]
struct Endgame {
    proofs: Vec<Option<Proof<u8>>>,
}

impl Evaluator<Pile> for Endgame {
    fn evaluate(&mut self, batch: &[&Pile], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        self.proofs.clear();
        for &pile in batch {
            let mut prediction = Uniform::predict(pile);
            let proof = if pile.stones <= 2 {
                prediction.value = ZeroSum(if pile.player == 0 { 1. } else { -1. });
                Some(Proof::decision(pile.stones, 1))
            } else {
                None
            };
            self.proofs.push(proof);
            out.push(prediction);
        }
    }

    fn take_proof(&mut self, index: usize) -> Option<Proof<u8>> {
        self.proofs.get_mut(index).and_then(Option::take)
    }
}

fn solve(stones: u8) -> Result<Option<u8>, Error> {
    let mut search = Search::new(Pile { stones, player: 0 }, Config::default());
    search.begin(Spec {
        root: RootPolicy::Interior,
        ..Spec::halving(128)
    })?;
    driver::single(&mut search, &mut Endgame::default(), 4, || false)?;
    let result = search.outcome();
    println!(
        "{stones} stones, {:?}, bounds {:?}, {} visits across {} nodes",
        result.stop_reason(),
        result.bounds(),
        result.visits().0,
        result.node_count()
    );
    Ok(result.played_action())
}

fn main() -> Result<(), Error> {
    if let Some(action) = solve(8)? {
        println!("Take {action} stones.");
    }
    Ok(())
}

#[test]
fn leaves_a_multiple_of_three() -> Result<(), Error> {
    assert_eq!(solve(2)?, Some(2));
    assert_eq!(solve(7)?, Some(1));
    assert_eq!(solve(8)?, Some(2));
    Ok(())
}
