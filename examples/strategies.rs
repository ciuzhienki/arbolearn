//! Watch EXP3-IX update both players' strategies as the budget grows.

#[path = "common/duel.rs"]
mod duel;

use arbolearn::sampled::Error;
use duel::{HANDS, Rules, Strategies};

fn main() -> Result<(), Error> {
    println!("Counts are in {HANDS:?} order.");
    for bonus in std::iter::once(None).chain(HANDS.map(Some)) {
        let rules = Rules { bonus };
        let mut search = Strategies::new(rules)?;
        match bonus {
            Some(hand) => println!("\nWins with {hand:?} score two points."),
            None => println!("\nEvery win scores one point."),
        }
        let [rock, paper, scissors] = rules.equilibrium().map(|p| 100.0 * p);
        println!("Equilibrium for each player [{rock:.1}%, {paper:.1}%, {scissors:.1}%]");
        println!("Rounds  Row visits             Column visits          Best-response gap");
        for trials in [16, 64, 256, 1024, 4096, 16384] {
            let report = search.run_to(trials)?;
            println!(
                "{:>6}  {:<21}  {:<21}  {:.4}",
                report.trials,
                format!("{:?}", report.row),
                format!("{:?}", report.column),
                report.gap
            );
        }
    }
    Ok(())
}
