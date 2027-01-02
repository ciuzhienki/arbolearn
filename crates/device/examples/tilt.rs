//! Repeat the prepared single-precision table workloads on CUDA device zero.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("Enable the cuda feature to measure a prepared table.");
}

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use arbolearn_device::{Config, Edge, F32Table, Root, RootPolicy, State, Transform};
    use std::time::{Duration, Instant};

    const STATES: usize = 17;
    const CASES: [(&str, usize, usize, u32, u32, bool); 5] = [
        ("binary", 1024, 2, 64, 9, false),
        ("short", 512, 7, 48, 6, false),
        ("irregular", 257, 19, 47, 7, true),
        ("wide", 128, 131, 32, 4, false),
        ("deep", 256, 5, 256, 14, true),
    ];
    for (name, batch, width, budget, depth, halving) in CASES {
        let config = Config {
            budget,
            max_depth: Some(depth),
            root: Some(if halving {
                RootPolicy::HALVING
            } else {
                RootPolicy::Interior
            }),
            transform: if matches!(name, "short" | "wide") {
                Transform::Gumbel
            } else {
                Transform::Standardized
            },
            ..Config::default()
        };
        let rows: Vec<_> = (0..STATES)
            .map(|s| State {
                player: 0,
                chance: false,
                value: vec![(s as f64 - 8.) / 32.],
                actions: (0..width)
                    .map(|a| {
                        let key = 31 * s + 23 * a + 7 * s * a;
                        Some(Edge {
                            child: (key + 3 * s + 1) % STATES,
                            prior: (1 + (key + a) % 29) as f64,
                            reward: vec![(((key * 13 + a) % 41) as f64 - 20.) / 64.],
                            discount: 0.9375,
                        })
                    })
                    .collect(),
            })
            .collect();
        let roots: Vec<_> = (0..batch).map(|i| Root::new(i % STATES)).collect();
        let table = F32Table::new(&rows)?;
        let start = Instant::now();
        let gpu = table.cuda(0);
        let mut plan = gpu.prepare(&roots, config)?;
        let prepare_ns = start.elapsed().as_nanos();
        let start = Instant::now();
        let expected = plan.run_columns()?;
        let first_ns = start.elapsed().as_nanos();
        let mut step = || -> Result<u64, Box<dyn std::error::Error>> {
            let start = Instant::now();
            let out = plan.run_columns()?;
            let ns = start.elapsed().as_nanos() as u64;
            if out != expected {
                return Err(format!("{name} output changed").into());
            }
            Ok(ns)
        };
        let preheat = Instant::now();
        while preheat.elapsed() < Duration::from_millis(350) {
            step()?;
        }
        step()?;
        step()?;
        let raw = (0..67).map(|_| step()).collect::<Result<Vec<_>, _>>()?;
        let mut ordered = raw.clone();
        ordered.sort_unstable();
        let improved = expected
            .improved
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .fold(0xcbf29ce484222325_u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
        println!(
            "{}",
            serde_json::json!({
                "case":name, "tree_bytes":plan.tree_bytes(), "prepare_ns":prepare_ns, "first_ns":first_ns,
                "median_ns":ordered.get(33), "p95_ns":ordered.get(63),
                "improved":format!("{improved:016x}"), "raw_ns":raw
            })
        );
    }
    Ok(())
}
