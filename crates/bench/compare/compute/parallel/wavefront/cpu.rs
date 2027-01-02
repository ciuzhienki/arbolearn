//! Inspect the same validation tables with the host implementations.

use std::io::{self, BufRead};

mod tasks;

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let items: Vec<_> = line.split_whitespace().collect();
        let [name, _, seed, n, a, b, precision, pattern, _] = items.as_slice() else {
            panic!("bad request");
        };
        let batch = tasks::Batch::new(
            seed.parse().unwrap(),
            n.parse().unwrap(),
            a.parse().unwrap(),
            b.parse().unwrap(),
            precision,
            pattern,
        );
        let _ = (batch.stones, batch.priors.len());
        let forest = if batch.single {
            batch
                .table
                .to_f32()
                .unwrap()
                .search_forest(&batch.roots, batch.config, 1)
        } else {
            batch.table.search_forest(&batch.roots, batch.config, 1)
        }
        .unwrap();
        let rows = forest.inspect();
        assert_eq!(batch.roots.len(), rows.len());
        for row in &rows {
            print!("{name}");
            for value in row {
                print!("\t{value}");
            }
            println!();
        }
    }
}
