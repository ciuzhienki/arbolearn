//! Four matched methods. Only the search and work accounting are timed.
use super::{Model, Result, Root, search::*};
use arbolearn::{rng::Rng, sampled::TreeConfig};
use std::{hint::black_box, time::Instant};

pub(super) const HEADER: &str = "task,budget,round,order,offset,roots,full_ns,once_ns,external_ns,cache_ns,full_visits,external_visits,full_requests,external_requests,checksum,cache_visits,cache_requests";

// A Williams design balances position and immediate predecessors.
const ORDER: [[u8; 4]; 4] = [
    [FULL, ONCE, CACHE, EXTERNAL],
    [ONCE, EXTERNAL, FULL, CACHE],
    [EXTERNAL, CACHE, ONCE, FULL],
    [CACHE, FULL, EXTERNAL, ONCE],
];

#[derive(Default, Clone, Copy)]
struct Block {
    ns: u128,
    visits: u64,
    requests: u64,
    hash: u64,
}

fn block<const HOW: u8, S: Model>(
    roots: &[Root<S>],
    config: TreeConfig,
    offset: usize,
    n: usize,
) -> Result<Block> {
    let (before, after) = roots.split_at(offset);
    let mut out = Block::default();
    let start = Instant::now();
    for root in after.iter().chain(before).take(n) {
        let pick = play::<HOW, false, S>(root, config)?;
        out.hash = digest::<S>(out.hash, &pick);
        out.visits += u64::from(pick.visits);
        out.requests += u64::from(pick.requests);
    }
    black_box((out.hash, out.visits, out.requests));
    out.ns = start.elapsed().as_nanos();
    Ok(out)
}

pub(super) fn run<S: Model>(task: &str, roots: &[Root<S>], mut config: TreeConfig) -> Result<()> {
    let mut rng = Rng::new(197_000_000);
    for budget in [4, 12, 13, 14, 32, 64, 128, 256] {
        config.simulations = budget;
        let mut n = 128;
        for (index, methods) in ORDER.iter().cycle().take(18).enumerate() {
            let offset = rng.index(roots.len()).ok_or("no roots")?;
            let order = index % 4;
            let mut blocks = [Block::default(); 4];
            for &method in methods {
                let result = blocks.get_mut(usize::from(method)).ok_or("unknown arm")?;
                *result = match method {
                    FULL => block::<FULL, _>(roots, config, offset, n)?,
                    ONCE => block::<ONCE, _>(roots, config, offset, n)?,
                    EXTERNAL => block::<EXTERNAL, _>(roots, config, offset, n)?,
                    CACHE => block::<CACHE, _>(roots, config, offset, n)?,
                    _ => return Err("unknown arm".into()),
                };
            }
            let [full, once, external, cache] = blocks;
            assert!(blocks.iter().all(|b| b.hash == full.hash));
            assert_eq!(full.visits, n as u64 * u64::from(budget));
            assert_eq!((full.visits, full.requests), (once.visits, once.requests));
            assert!(cache.visits <= external.visits && cache.requests <= external.requests);
            if index < 2 {
                // Separate calibration. Freeze work before timing any of the 16 rounds.
                n = (12_000_000 * n as u128)
                    .div_ceil(full.ns.max(1))
                    .clamp(1, roots.len() as u128) as usize;
                continue;
            }
            let round = index - 2;
            println!(
                "{task},{budget},{round},{order},{offset},{n},{},{},{},{},{},{},{},{},{},{},{}",
                full.ns,
                once.ns,
                external.ns,
                cache.ns,
                full.visits,
                external.visits,
                full.requests,
                external.requests,
                full.hash,
                cache.visits,
                cache.requests
            );
        }
    }
    Ok(())
}
