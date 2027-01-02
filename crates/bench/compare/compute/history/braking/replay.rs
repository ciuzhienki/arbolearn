//! Hold the data, arrival order, and revaluation rule fixed across fits.

use super::*;
use crate::DqnConfig;
use arbolearn::rl::{End, Transition};

pub(super) const N: usize = 4096;
pub(super) const H: usize = 401;
pub(super) const B: usize = 64;
pub(super) type Sample = Transition<View, usize>;

pub(super) fn protected([p, v]: [f32; 2]) -> bool {
    (0.09499..=0.09801).contains(&p.abs())
        && (0.16949 / 0.4..=0.17051 / 0.4).contains(&v.abs())
        && p * v < 0.
}

fn word(check: &mut u64, value: u64) {
    *check = check.wrapping_mul(65599).wrapping_add(value);
}

fn collect(seed: u64) -> Result<(Vec<Sample>, usize, u64)> {
    let mut rows = Vec::with_capacity(N);
    let mut rng = Rng::new(seed);
    let mut cart = Cart::default();
    let mut taken = 0;
    let mut check = 0;
    while rows.len() < N {
        cart.reset(&mut rng)?;
        for t in 1..=LIMIT {
            let observation = cart.view();
            let action = rng.index(3).ok_or("missing action")?;
            let mut next = cart.step(&action, &mut rng)?;
            if t == LIMIT && !next.end.done() {
                next.end = End::Truncated;
            }
            taken += 1;
            let done = next.end.done();
            let skip = protected(observation.state) || protected(next.observation.state);
            for x in observation.state.into_iter().chain(next.observation.state) {
                word(&mut check, u64::from(x.to_bits()));
            }
            word(&mut check, next.reward.to_bits());
            word(
                &mut check,
                action as u64 + 3 * u64::from(skip) + 6 * u64::from(done),
            );
            if !skip {
                rows.push(Sample {
                    observation,
                    action,
                    info: (),
                    next,
                });
            }
            if done || rows.len() == N {
                break;
            }
        }
    }
    Ok((rows, taken, check))
}

pub(super) fn price(rows: &mut [Sample]) {
    for row in rows {
        if row.action != 1 {
            row.next.reward -= 0.2;
        }
    }
}

pub(super) fn config() -> DqnConfig {
    DqnConfig {
        gamma: 0.95,
        ..DqnConfig::default()
    }
}

pub(super) struct Input {
    pub original: MlpSchedule,
    pub priced: MlpSchedule,
    pub initial: Vec<f32>,
    pub starts: Vec<Cart>,
    pub early: usize,
}

pub(super) fn prepare(args: &[u64]) -> Result<Input> {
    let &[early, late, tape, order, init, panel] = args else {
        return Err("expected six inputs".into());
    };
    let (early, late) = (early as usize, late as usize);
    if !(252..=335).contains(&early) || !(504..=671).contains(&late) {
        return Err("invalid stopping times".into());
    }
    let now = Instant::now();
    let (mut rows, taken, checksum) = collect(tape)?;
    let collected = now.elapsed().as_nanos();
    let now = Instant::now();
    let mut rng = Rng::new(order);
    let mut positions = Vec::with_capacity(late * B);
    let mut index = 0;
    while positions.len() < late * B {
        let mut epoch: Vec<_> = (0..N).collect();
        rng.shuffle(&mut epoch);
        positions.extend(epoch.into_iter().take(late * B - positions.len()));
    }
    let mut original = MlpSchedule::new(2, 3, config())?;
    let mut priced = MlpSchedule::new(2, 3, config())?;
    let mut live = 0;
    for batch in positions.chunks_exact(B) {
        for &id in batch {
            word(&mut index, id as u64);
            live += usize::from(rows[id].next.end != End::Terminated);
        }
        original.push(&batch.iter().map(|&id| &rows[id]).collect::<Vec<_>>())?;
    }
    let packed = now.elapsed().as_nanos();
    let now = Instant::now();
    price(&mut rows);
    let mut extra = 0;
    for batch in positions[H * B..].chunks_exact(B) {
        for &id in batch {
            extra += usize::from(rows[id].next.end != End::Terminated);
        }
        priced.push(&batch.iter().map(|&id| &rows[id]).collect::<Vec<_>>())?;
    }
    let changed = now.elapsed().as_nanos();
    let now = Instant::now();
    let initial = initialize(init)?;
    let built = now.elapsed().as_nanos();
    let starts = super::starts(panel)?;
    println!(
        "tape\t{early}\t{late}\t{tape}\t{order}\t{init}\t{panel}\t{taken}\t{checksum}\t{index}\t{live}\t{extra}\t{collected}\t{packed}\t{changed}\t{built}\t{}",
        bits(&initial)
    );
    Ok(Input {
        original,
        priced,
        initial,
        starts,
        early,
    })
}
