//! Reuse one forest, compare all readouts as words, and leave its columns untouched.

#[path = "reader/tasks.rs"]
mod tasks;
#[path = "reader/words.rs"]
mod words;

use arbolearn::root::{ChanceBackup, PriorUpdate, Rule, TreePolicy, TreeRule};
use arbolearn_device::direct_reader;
use std::{
    io::{self, BufRead},
    num::NonZeroU32,
    time::Instant,
};
use words::{Payoff, Words, checksum, equal};

fn main() {
    println!("case\ttask\tarm\tns\twords\thash\tretained");
    for line in io::stdin().lock().lines() {
        let text = line.unwrap();
        let fields: Vec<_> = text.split_whitespace().collect();
        let [
            label,
            mode,
            seed,
            rows,
            width,
            visits,
            precision,
            pattern,
            order,
        ] = fields.as_slice()
        else {
            panic!("bad request");
        };
        let batch = tasks::Batch::new(
            seed.parse().unwrap(),
            rows.parse().unwrap(),
            width.parse().unwrap(),
            visits.parse().unwrap(),
            precision,
            pattern,
        );
        let _ = batch.stones;
        direct_reader(false);
        #[cfg(feature = "cuda")]
        let mut forest = if batch.single {
            batch
                .table
                .to_f32()
                .unwrap()
                .cuda(0)
                .search_forest(&batch.roots, batch.config)
        } else {
            batch
                .table
                .cuda(0)
                .search_forest(&batch.roots, batch.config)
        }
        .unwrap();
        #[cfg(not(feature = "cuda"))]
        let mut forest = if batch.single {
            batch
                .table
                .to_f32()
                .unwrap()
                .search_forest(&batch.roots, batch.config, 1)
        } else {
            batch.table.search_forest(&batch.roots, batch.config, 1)
        }
        .unwrap();
        #[cfg(feature = "cuda")]
        let original = forest.columns().unwrap();
        #[cfg(not(feature = "cuda"))]
        let original = forest.columns().clone();
        let arms: Vec<u32> = order.split(',').map(|s| s.parse().unwrap()).collect();

        macro_rules! time {
            ($name:literal, $run:expr) => {{
                direct_reader(false);
                let reference = $run.words();
                direct_reader(true);
                equal(&$run.words(), &reference, label);
                let mut records = Vec::new();
                for &arm in &arms {
                    assert!(arm <= 1);
                    direct_reader(arm == 1);
                    let start = Instant::now();
                    let answer = $run;
                    let ns = start.elapsed().as_nanos();
                    let output = answer.words();
                    equal(&output, &reference, label);
                    records.push((arm, ns));
                }
                let id = checksum(&reference);
                for (arm, ns) in records {
                    println!(
                        "{}\t{}\t{}\t{}\t{}\t{:016x}\t{}",
                        label,
                        $name,
                        arm,
                        ns,
                        reference.len(),
                        id,
                        forest.tree_bytes()
                    );
                }
            }};
        }
        let greedy = TreeRule::from(Rule::GREEDY);
        let keep = TreeRule {
            keep_prediction: true,
            ..greedy
        };
        let rules = [greedy, keep, Rule::Visits.into()];
        time!("labels", forest.targets(greedy, Rule::Visits).unwrap());
        #[cfg(feature = "cuda")]
        time!(
            "value",
            forest
                .revalue(0, Rule::Visits)
                .unwrap()
                .values(Rule::GREEDY)
                .unwrap()
        );
        #[cfg(not(feature = "cuda"))]
        time!(
            "value",
            forest
                .revalue(0, Rule::Visits)
                .unwrap()
                .values(Rule::GREEDY, 1)
                .unwrap()
        );
        #[cfg(feature = "cuda")]
        time!(
            "rank",
            forest
                .revalue_many::<Payoff, 3>(rules, &batch.priors)
                .unwrap()
        );
        #[cfg(not(feature = "cuda"))]
        time!(
            "rank",
            forest
                .revalue_many::<Payoff, 3>(rules, &batch.priors, 1)
                .unwrap()
        );
        time!(
            "argmax",
            forest.targets(Rule::Argmax, Rule::GREEDY).unwrap()
        );
        time!(
            "soft",
            forest.targets(Rule::Boltzmann(0.7), Rule::Visits).unwrap()
        );

        if *mode == "check" {
            let depth = NonZeroU32::new(3).unwrap();
            let trace = keep
                .with_prior_coverage()
                .with_trace_decay(0.875)
                .with_horizon(depth);
            time!("keep", forest.targets(trace, Rule::Argmax).unwrap());
            time!(
                "elite",
                forest.targets(Rule::Elite(1), Rule::Elite(1)).unwrap()
            );
            time!(
                "eps",
                forest
                    .targets(Rule::EpsilonGreedy(0.4), Rule::Boltzmann(1.))
                    .unwrap()
            );
            time!(
                "tilted",
                forest.targets(PriorUpdate::new(0.3), Rule::Visits).unwrap()
            );
            time!(
                "empirical",
                forest
                    .targets(TreeRule::empirical(depth), Rule::Visits)
                    .unwrap()
            );
            let forecast = Rule::GREEDY.with_chance(ChanceBackup::Predicted);
            time!("forecast", forest.targets(forecast, Rule::Visits).unwrap());
            let slots: Vec<_> = original
                .visits
                .chunks_exact(original.actions)
                .enumerate()
                .map(|(i, ns)| {
                    if i % 5 == 1 {
                        None
                    } else {
                        ns.iter().position(|&n| n > 0)
                    }
                })
                .collect();
            let policy = TreePolicy::new(keep, Rule::GREEDY);
            #[cfg(feature = "cuda")]
            time!(
                "query",
                forest.tree_estimates::<Payoff>(policy, &slots).unwrap()
            );
            #[cfg(not(feature = "cuda"))]
            time!(
                "query",
                forest.tree_estimates::<Payoff>(policy, &slots, 1).unwrap()
            );
            for arm in [false, true] {
                direct_reader(arm);
                assert!(
                    forest
                        .targets(Rule::Elite(1), Rule::Elite(original.actions + 1))
                        .is_err()
                );
            }
        }
        #[cfg(feature = "cuda")]
        let after = forest.columns().unwrap();
        #[cfg(not(feature = "cuda"))]
        let after = forest.columns();
        equal(&after.words(), &original.words(), label);
    }
}
