//! Paired timing blocks. No traces, counters or CSV writes in the timed loop.
use super::{Case, Result};
use arbolearn::rl::{End, Env, EpisodeStart, Policy};
use std::{fmt::Debug, hint::black_box, time::Instant};

pub(super) const HEADER: &str = "task,variant,round,seed,pairs,swapped,paired_first,independent_ns,paired_ns,policy_calls,common_steps,checksum";

struct Block {
    ns: u128,
    steps: usize,
    common: usize,
    check: u64,
}

pub(super) fn measure<E, P>(case: Case, env: E, mut policies: [P; 2]) -> Result<()>
where
    E: Env<Reward = f64> + Clone,
    E::Observation: Clone,
    E::Action: PartialEq,
    E::Error: Debug + 'static,
    P: Policy<E::Observation, Action = E::Action>,
    P::Error: Debug + 'static,
{
    let limit = case.limit;
    measure_blocks(case, |seed, n, swapped, paired| {
        let [left, right] = &mut policies;
        let (first, second) = if swapped {
            (right, left)
        } else {
            (left, right)
        };
        let (mut steps, mut common, mut check) = (0, 0, 0_u64);
        let start_at = Instant::now();
        for start in EpisodeStart::sequence(seed).take(n) {
            let mut labels = if paired {
                let result = start.paired(env.clone(), first, second, limit)?;
                common += result.common_steps;
                result.episodes
            } else {
                [
                    start.evaluate(env.clone(), first, limit)?,
                    start.evaluate(env.clone(), second, limit)?,
                ]
            };
            if swapped {
                labels.reverse()
            }
            for episode in labels {
                steps += episode.steps;
                let end = match episode.end {
                    End::Terminated => 1,
                    End::Truncated => 2,
                    End::Continuing => return Err("unfinished episode".into()),
                };
                check = check.rotate_left(11)
                    ^ episode.reward.to_bits().rotate_left(29)
                    ^ ((episode.steps as u64) << 2)
                    ^ end;
            }
        }
        let check = black_box(check);
        Ok(Block {
            ns: start_at.elapsed().as_nanos(),
            steps,
            common,
            check,
        })
    })
}

fn measure_blocks(
    case: Case,
    mut block: impl FnMut(u64, usize, bool, bool) -> Result<Block>,
) -> Result<()> {
    let Case {
        task,
        variant,
        seed: base,
        ..
    } = case;
    // Pilot on separate starts. Freeze repetitions before measurement.
    let mut n = if task == "pendulum_uct" { 8 } else { 64 };
    for warmup in 0..2_u64 {
        let seed = base + (1 << 48) + (warmup << 32);
        let x = block(seed, n, false, warmup == 0)?;
        let y = block(seed, n, false, warmup != 0)?;
        assert_eq!((x.steps, x.check), (y.steps, y.check));
        let ns = x.ns.min(y.ns).max(1);
        n = (16_000_000_u128 * n as u128).div_ceil(ns).clamp(1, 32768) as usize;
    }
    // ABBA by method, alternating policy order. Each combination runs five times.
    for round in 0..20_u64 {
        let seed = base + ((round + 1) << 32);
        let swapped = round % 2 == 1;
        let paired_first = matches!(round % 4, 1 | 2);
        let a = block(seed, n, swapped, paired_first)?;
        let b = block(seed, n, swapped, !paired_first)?;
        let (reference, shared) = if paired_first { (b, a) } else { (a, b) };
        assert_eq!(
            (reference.steps, reference.check),
            (shared.steps, shared.check),
            "{task} {variant} block {round}"
        );
        assert!(shared.common * 2 <= reference.steps);
        println!(
            "{task},{variant},{round},{seed},{n},{swapped},{paired_first},{},{},{},{},{}",
            reference.ns, shared.ns, reference.steps, shared.common, reference.check
        );
    }
    Ok(())
}
