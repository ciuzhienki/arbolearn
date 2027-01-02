//! Deterministic correctness driver. Do not benchmark this double run or its text I/O.
mod serial;

use serial::{Chain, Decision, Row};
use std::io::{self, Read, Write};

fn main() {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).unwrap();
    let mut words = text.split_ascii_whitespace();
    let mut dst = io::BufWriter::new(io::stdout().lock());
    while let Some(n) = words.next() {
        let h: usize = n.parse().unwrap();
        let mut next = || words.next().unwrap().parse::<f64>().unwrap();
        let terminal = [next(), next()];
        let input: Vec<[Row; 2]> = (0..h)
            .map(|_| {
                std::array::from_fn(|_| Row {
                    p: next(),
                    penalty: next(),
                    reward: [next(), next()],
                    next: [next(), next()],
                })
            })
            .collect();
        let problem = Chain::new(&input).unwrap();
        let mut serial = vec![[Decision::default(); 2]; h];
        let mut scaled = vec![[Decision::default(); 2]; h];
        let method = problem.solve(terminal, &mut serial).unwrap();
        problem.solve_scaled(terminal, &mut scaled).unwrap();
        writeln!(dst, "{method:?}").unwrap();
        for (fast, reference) in serial
            .into_iter()
            .flatten()
            .zip(scaled.into_iter().flatten())
        {
            for d in [fast, reference] {
                writeln!(
                    dst,
                    "{:e} {:e} {:e} {}",
                    d.probability, d.value, d.gap, d.greedy
                )
                .unwrap();
            }
        }
    }
    dst.flush().unwrap();
}
