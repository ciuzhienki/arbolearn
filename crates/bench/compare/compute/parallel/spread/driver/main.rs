//! A single client runs every schedule. Timers include synchronized host outputs.

mod cross;
mod tasks;
mod words;

use arbolearn::{
    root::{Rule, TreePolicy, TreeRule},
    utility::GeneralSum,
};
use arbolearn_device::{
    Columns,
    cuda::{CudaForest, choice},
};
use std::{
    io::{self, BufRead},
    num::NonZeroU32,
    time::Instant,
};
use tasks::Batch;
use words::{Payoff, Words, checksum, equal};

fn rules() -> [TreeRule; 3] {
    let greedy = TreeRule::from(Rule::GREEDY);
    [
        greedy,
        TreeRule {
            keep_prediction: true,
            ..greedy
        },
        Rule::Visits.into(),
    ]
}

fn select(arm: u32) {
    choice::choose(if arm == 63 { 64 } else { arm });
}

struct Trial<'a> {
    label: &'a str,
    mode: &'a str,
    arms: Vec<u32>,
    records: std::cell::RefCell<Vec<String>>,
}

impl Trial<'_> {
    fn time<T: Words>(&self, task: &str, mut op: impl FnMut() -> T) {
        let mut expected: Option<Vec<u64>> = None;
        let mut digest = 0;
        let warm = matches!(self.mode, "warm" | "check");
        let prelude: &[u32] = if warm { &[64, 0] } else { &[] };
        for (i, &arm) in prelude.iter().chain(&self.arms).enumerate() {
            select(arm);
            let start = Instant::now();
            let result = op();
            let ns = start.elapsed().as_nanos();
            let [calls, rows, sm, grid, threads] = choice::dimensions();
            let words = result.words();
            let count = words.len();
            if let Some(reference) = &expected {
                equal(&words, reference, self.label);
            } else {
                digest = checksum(&words);
                expected = Some(words);
            }
            if i >= prelude.len() {
                let index = i - prelude.len();
                let name = self.label;
                self.records.borrow_mut().push(format!(
                    "{name}\t{task}\t{index}\t{arm}\t{ns}\t{calls}\t{rows}\t{sm}\t{grid}\t{threads}\t{count}\t{digest:016x}"
                ));
            }
        }
    }

    fn read(&self, batch: &Batch, forest: &mut CudaForest, columns: &Columns) {
        self.time("labels", || {
            forest.targets(Rule::GREEDY, Rule::Visits).unwrap()
        });
        self.time("value", || {
            forest
                .revalue(0, Rule::Visits)
                .unwrap()
                .values(Rule::GREEDY)
                .unwrap()
        });
        self.time("rank", || {
            forest
                .revalue_many::<Payoff, 3>(rules(), &batch.priors)
                .unwrap()
        });
        if self.mode != "check" {
            return;
        }
        let interior = TreeRule::empirical(NonZeroU32::new(2).unwrap());
        self.time("empirical", || {
            forest.targets(interior, Rule::Visits).unwrap()
        });
        let slots: Vec<_> = columns
            .visits
            .chunks_exact(columns.actions)
            .enumerate()
            .map(|(i, ns)| {
                if i % 5 == 1 {
                    None
                } else {
                    ns.iter().position(|&n| n > 0)
                }
            })
            .collect();
        self.time("query", || {
            forest
                .tree_estimates::<Payoff>(TreePolicy::new(interior, Rule::GREEDY), &slots)
                .unwrap()
        });
        self.time("after", || forest.columns().unwrap());
        equal(
            &forest.columns().unwrap().words(),
            &columns.words(),
            self.label,
        );
        if batch.stones {
            let mut cpu = batch
                .table
                .search_forest(&batch.roots, batch.config, 1)
                .unwrap();
            assert_eq!(cpu.columns().action, columns.action);
            assert_eq!(cpu.columns().visits, columns.visits);
            let raw = cpu
                .revalue_many::<GeneralSum<2>, 3>(rules(), &batch.priors, 1)
                .unwrap();
            let gpu = forest
                .revalue_many::<Payoff, 3>(rules(), &batch.priors)
                .unwrap();
            assert_eq!(raw, gpu);
        }
    }

    fn run(&self, batch: &Batch) {
        let roots = &batch.roots;
        let cfg = batch.config;
        macro_rules! execute {
            ($table:expr) => {{
                let device = $table.cuda(0);
                let mut plan = device.prepare(roots, cfg).unwrap();
                self.time("play", || plan.run_actions().unwrap());
                select(if self.mode == "check" {
                    64
                } else {
                    self.arms[0]
                });
                let mut forest = device.search_forest(roots, cfg).unwrap();
                let columns = forest.columns().unwrap();
                let bytes = forest.tree_bytes();
                let visits: u64 = columns.visits.iter().copied().map(u64::from).sum();
                let expansions: u64 = forest.expansions().into_iter().map(u64::from).sum();
                assert!((roots.len() as u64..=visits).contains(&expansions));
                if self.mode == "check" {
                    self.time("planes", || plan.run_columns().unwrap());
                    select(64);
                    equal(
                        &plan.run_columns().unwrap().words(),
                        &columns.words(),
                        self.label,
                    );
                }
                if cfg.max_depth != Some(1) {
                    self.read(batch, &mut forest, &columns);
                    if self.mode == "check" {
                        self.time("cross", || {
                            cross::inspect(
                                device.search_forest(roots, cfg).unwrap(),
                                &mut forest,
                                batch,
                                &columns,
                            )
                        });
                        if roots.len() > 1 {
                            let mut changed = roots.clone();
                            let last = changed.len() - 1;
                            changed[last].budget = Some(1);
                            self.time("recover", || {
                                cross::recover(device.search_forest(&changed, cfg).unwrap(), last)
                            });
                        }
                    }
                }
                if matches!(self.mode, "warm" | "check") {
                    self.time("fresh", || {
                        $table
                            .cuda(0)
                            .search_forest(roots, cfg)
                            .unwrap()
                            .targets(Rule::GREEDY, Rule::Visits)
                            .unwrap()
                    });
                }
                for row in self.records.borrow().iter() {
                    println!("{row}\t{bytes}\t{visits}\t{expansions}");
                }
            }};
        }
        if batch.single {
            let table = batch.table.to_f32().unwrap();
            execute!(table);
        } else {
            execute!(batch.table);
        }
    }
}

fn main() {
    println!(
        "case\ttask\tindex\tarm\tns\tcalls\trows\tsm\tgrid\tthreads\twords\tchecksum\tbytes\tvisits\texpansions"
    );
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let fields: Vec<_> = line.split_whitespace().collect();
        let [label, mode, seed, n, a, b, precision, pattern, order] = fields.as_slice() else {
            panic!("bad job {line}")
        };
        assert!(matches!(*mode, "warm" | "check" | "cold" | "trace"));
        let batch = Batch::new(
            seed.parse().unwrap(),
            n.parse().unwrap(),
            a.parse().unwrap(),
            b.parse().unwrap(),
            precision,
            pattern,
        );
        let arms = order.split(',').map(|s| s.parse().unwrap()).collect();
        let trial = Trial {
            label,
            mode,
            arms,
            records: std::cell::RefCell::default(),
        };
        trial.run(&batch);
    }
}
