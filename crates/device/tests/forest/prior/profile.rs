//! Price a decision on an existing one-ply tree. Include both transfers.
use super::*;
use std::time::Instant;

#[test]
#[ignore = "timings require an idle CUDA device"]
fn repeated_prior_timings() -> Result<(), Error> {
    eprintln!();
    for (rows, width) in [(8192, 8), (4096, 32), (1024, 64)] {
        let states = [
            State {
                player: 0,
                chance: false,
                value: vec![0.],
                actions: (0..width)
                    .map(|a| {
                        Some(Edge {
                            child: 1,
                            prior: 1.,
                            reward: vec![(a as f64 - 3.) / width as f64],
                            discount: 1.,
                        })
                    })
                    .collect(),
            },
            State {
                player: 0,
                chance: false,
                value: vec![0.],
                actions: vec![None; width],
            },
        ];
        let table = Table::new(&states)?;
        let roots = (0..rows).map(|_| Root::new(0)).collect::<Vec<_>>();
        let cfg = Config {
            max_depth: Some(1),
            budget: width as u32,
            root: Some(arbolearn_device::RootPolicy::Halving {
                candidates: width as u32,
            }),
            ..config()
        };
        let priors = (0..rows * width)
            .map(|i| 1. + ((i * 37) % 101) as f64)
            .collect::<Vec<_>>();
        let mut device = table.cuda(0).search_forest(&roots, cfg)?;
        let mut host = table.search_forest(&roots, cfg, 2)?;
        assert!(host.columns().visits.iter().all(|&n| n == 1));
        for (name, update) in [
            ("forward", PriorUpdate::new(3.)),
            ("reverse", PriorUpdate::reverse_kl(3.)),
            ("forward-capped", PriorUpdate::new(3.).with_max_kl(0.04)),
            (
                "reverse-capped",
                PriorUpdate::reverse_kl(3.).with_max_kl(0.04),
            ),
        ] {
            let update = update.with_value(PriorValue::Soft);
            let mut read = || device.prior_targets(Rule::Visits, &priors, update);
            let reference = host.prior_targets(Rule::Visits, &priors, update, 2)?;
            let first = read()?;
            close(&first.policy, &reference.policy);
            close(&first.value, &reference.value);
            let mut samples = [0.; 31];
            for t in &mut samples {
                let start = Instant::now();
                std::hint::black_box(read()?);
                *t = start.elapsed().as_secs_f64() * 1e3;
            }
            samples.sort_unstable_by(f64::total_cmp);
            eprintln!(
                "prior {name} {rows}x{width} ms median={:.4} p95={:.4}",
                samples[15], samples[29]
            );
        }
    }
    Ok(())
}
