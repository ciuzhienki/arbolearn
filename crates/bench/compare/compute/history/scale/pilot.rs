//! Exploratory selection on independent pilot roots.

#[path = "../sites/dynamics.rs"]
mod dynamics;
mod judge;
mod local;
#[allow(dead_code)]
#[path = "../sites/planner.rs"]
mod planner;
#[allow(dead_code)]
#[path = "../task.rs"]
mod task;

use dynamics::{Law, Tape};
use judge::{Judge, Score};
use std::io::{self, BufRead, Write};

fn main() -> io::Result<()> {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    assert!(args.is_empty() || args.len() == 6);
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut n = 0;
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let [law, seed, order]: [u64; 3] = line?
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let world = Law::new(i.is_multiple_of(2), law);
        let mut smooth = world;
        smooth.sign = 0.;
        out.write_all(b"SCL0")?;
        for s in [law, seed, order] {
            out.write_all(&s.to_le_bytes())?;
        }
        for w in [world, smooth] {
            let tape = Tape::new(w, seed, 80);
            let check = Judge::new(w);
            for (j, b) in [140, 280].into_iter().enumerate() {
                let counts = planner::allocate(&tape, order, b, 7, None).counts;
                let data = tape.observe(&counts);
                let policies = if args.is_empty() {
                    local::all(b, &counts, &data)
                } else {
                    let mut chosen = vec![0];
                    chosen.extend(&args[3 * j..3 * j + 3]);
                    chosen
                        .iter()
                        .map(|&k| local::one(k, b, &counts, &data))
                        .collect()
                };
                for policy in policies {
                    let Score {
                        mean,
                        peak,
                        outer_mean,
                        outer_peak,
                        pos,
                        outer_pos,
                    } = check.score(&policy);
                    for v in [mean, peak, outer_mean, outer_peak] {
                        out.write_all(&v.to_le_bytes())?;
                    }
                    out.write_all(&[pos as u8, outer_pos as u8])?;
                }
            }
        }
        n += 1;
    }
    assert_eq!(n, 512);
    out.flush()
}
