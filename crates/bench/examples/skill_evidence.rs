//! Time a complete skill fit from recorded paths. Compare paired release builds with the same inputs. Exclude input construction, checks, and output disposal.

use arbolearn::rl::options::{Demonstration, Skills};
use std::{hint::black_box, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("case,paths,length,repeats,entries,keys,goals,fingerprint,median_us,p95_us");
    for (name, n, len, repeats) in [
        ("distinct", 1024, 8, 1),
        ("pairs", 1024, 8, 2),
        ("small", 1024, 8, 8),
        ("medium", 1024, 8, 32),
        ("repeated", 1024, 8, 1024),
        ("slips", 1024, 8, 128),
        ("multi", 1024, 8, 128),
        ("long", 512, 47, 512),
    ] {
        let paths: Vec<Demonstration<usize>> = (0..n)
            .map(|i| {
                let class = i / repeats;
                let goal = (n + 1) * len + 3 * class;
                let miss = name == "slips" && i % 4 == 0;
                Demonstration {
                    steps: (0..len).map(|j| (class * len + j, j % 2)).collect(),
                    end: match name {
                        "distinct" => n * len,
                        "multi" => goal + i % 2,
                        _ => goal + usize::from(miss),
                    },
                    gain: if miss { -1. } else { 1. },
                }
            })
            .collect();
        let reference = Skills::discover(&paths, 2..10)?;
        let entries = reference.entries();
        assert!(!entries.is_empty());
        let mut hash = 0usize;
        for item in entries {
            for key in item.starts.iter().chain(&item.goals) {
                hash = hash.wrapping_mul(31).wrapping_add(*key);
            }
            for (key, action) in &item.policy {
                hash = hash.wrapping_mul(31).wrapping_add(*key ^ *action);
            }
        }
        let keys = entries.iter().map(|s| s.policy.len()).sum::<usize>();
        let goals = entries.iter().map(|s| s.goals.len()).sum::<usize>();
        let mut times = vec![];
        for i in 0..24 {
            let start = Instant::now();
            let output = Skills::discover(black_box(&paths), 2..10)?;
            let time = start.elapsed().as_micros();
            assert_eq!(output, reference);
            if i >= 3 {
                times.push(time);
            }
        }
        times.sort_unstable();
        let median = times.get(10).ok_or("median")?;
        let p95 = times.get(19).ok_or("p95")?;
        println!(
            "{name},{n},{len},{repeats},{},{keys},{goals},{hash},{median},{p95}",
            entries.len()
        );
    }
    Ok(())
}
