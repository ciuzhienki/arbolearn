//! Check full node values, schedules, repeated use and the existing table policy.

mod adapter;
mod bounds;
#[cfg(feature = "cuda")]
mod gpu;
#[path = "../segments/kernel.rs"]
mod kernel;
#[path = "../segments/layout.rs"]
mod layout;
use bounds::height;
use layout::{Buffer, Table};

fn check(width: usize, budget: usize, lanes: usize) {
    let mut table = Table::new(139, width);
    for i in 0..139 {
        let actor = (i / 2 % 2) as u32;
        let choices = (0..width)
            .map(|j| {
                let weight = 1 + (3 * j + 5 * i) % 7;
                let child = (7 * i + 17 * j + 11) % 139;
                let r = ((5 * i + 7 * j) % 31) as f64 / 64. - 0.25;
                (weight as u32, child as u32, r)
            })
            .collect::<Vec<_>>();
        table.row(i, actor, ((i * 3) % 13) as f64 / 32. - 0.125, &choices);
    }
    let starts = (0..lanes)
        .map(|s| (s as u32, (s * 2347 + 984) as u32))
        .collect::<Vec<_>>();
    let mut expected = Buffer::new(width, budget, &starts);
    let limit = height(&table, budget);
    let packed = adapter::pack(&table);
    let (roots, config) = adapter::plan(&starts, budget);
    let baseline = packed.search_actions(&roots, config, 1).unwrap();
    assert!(baseline.iter().all(|&a| (0..width as i64).contains(&a)));
    #[cfg(feature = "cuda")]
    let mut candidate = gpu::Gpu::new(&table, &starts, budget);
    for c in [0.25, 1., 0.25] {
        expected.cpu(&table, c);
        let mut checksum = 0usize;
        for id in 0..lanes {
            let r = expected.output(&table, id);
            assert!(r.depth <= limit);
            assert!(r.counts[r.action] > 0 && r.policy[r.action] > 0. && r.value.is_finite());
            checksum += (id + 1) * (r.action + 1);
        }
        #[cfg(feature = "cuda")]
        for waves in [gpu::Mode::Block, gpu::Mode::Serial, gpu::Mode::Waves] {
            candidate.enqueue(c, waves);
            candidate.synchronize();
            let error = candidate.check(&expected);
            let policy = candidate.read();
            let choices = candidate.actions();
            let mut changed = 0;
            for id in 0..lanes {
                let mut action = 0;
                for a in 1..width {
                    if policy[id + a * lanes] > policy[id + action * lanes] {
                        action = a;
                    }
                }
                let r = expected.output(&table, id);
                assert_eq!(choices[id] as usize, action);
                if action != r.action {
                    assert!(r.policy[r.action] - r.policy[action] < 1e-11);
                    changed += 1;
                }
            }
            println!("posterior {width} {budget} {lanes} {waves:?} {c} {error:e} {changed}");
        }
        println!("cpu {width} {budget} {lanes} {limit} {c} {checksum}");
    }
    #[cfg(feature = "cuda")]
    {
        let device = packed.cuda(0);
        let mut session = device.prepare(&roots, config).unwrap();
        let decisions = session.run_actions().unwrap();
        let opposed = decisions
            .iter()
            .zip(baseline)
            .filter(|(a, b)| **a != *b)
            .count();
        println!("tracking {width} {budget} {lanes} {opposed}");
    }
}

fn main() {
    for (width, budget, lanes) in [(4, 32, 1), (4, 128, 65), (32, 8, 5), (32, 128, 129)] {
        check(width, budget, lanes);
    }
}
