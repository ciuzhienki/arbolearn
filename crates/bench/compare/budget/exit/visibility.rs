//! Replay the frozen choices and measure what an independent paired test can observe. See docs/performance/budget/verification/visibility.md.

use super::*;
use replay::Replay;
use std::fmt::Write;

#[path = "visibility/active.rs"]
pub(crate) mod active;
#[path = "visibility/moments.rs"]
mod moments;
#[path = "visibility/replay.rs"]
mod replay;
#[cfg(test)]
#[path = "visibility/tests.rs"]
mod tests;

fn matched(p: &Replay, q: &Replay) -> Vec<char> {
    fn proposals(x: &Replay) -> impl Iterator<Item = (Option<usize>, Option<usize>)> + '_ {
        x.initial()
            .iter()
            .copied()
            .zip(x.frozen.rival.iter().copied())
    }
    proposals(p)
        .zip(proposals(q))
        .zip(p.frozen.jobs.iter().zip(&q.frozen.jobs))
        .map(|((a, b), (&here, &there))| if a == b { there } else { here })
        .collect()
}

fn record(panel: u64, task: Task, seed: u64, p: &Replay, q: &Replay) -> Result<String> {
    let f = &p.frozen;
    let (r, r_rows) = p.select(&f.jobs)?;
    let (a, a_rows) = p.select(&q.frozen.jobs)?;
    let (k, k_rows) = p.select(&matched(p, q))?;
    let world = p.world();
    let initial = p.initial();
    let more = &p.more;
    let fresh = &p.fresh;
    let mut line = format!(
        "{panel},{task:?},{seed},{},{},{},{},{}",
        f.roots,
        p.draws,
        f.checks,
        p.assembly,
        p.common_rows()
    );
    for chars in [&f.votes[0], &f.votes[1], &f.jobs] {
        line.push(',');
        line.extend(chars);
    }
    for policy in [&f.rival, initial, more, fresh, &r] {
        write!(line, ",{}", moves(policy)?)?;
    }
    let s_value = score(world, initial)?;
    let m_value = score(world, more)?;
    let c_value = score(world, fresh)?;
    let r_value = score(world, &r)?;
    let m_rows = p.more_rows.iter().sum::<usize>();
    let c_rows = f.roots + p.fresh_rows.iter().sum::<usize>();
    write!(
        line,
        ",{s_value},{m_value},{c_value},{r_value},{},{},{m_rows},{c_rows},{r_rows},{a_rows},{k_rows}",
        score(world, &a)?,
        score(world, &k)?
    )?;
    for (policies, delta) in [
        ([initial, more], m_value - s_value),
        ([initial, fresh], c_value - s_value),
        ([fresh, more], m_value - c_value),
        ([&r, fresh], c_value - r_value),
    ] {
        // Deployment skips identical policies. Any changed pair, even if unreachable from reset, pays for both members of every episode.
        let stats = if policies[0] == policies[1] {
            moments::Moments::default()
        } else {
            moments::estimate(world, policies, task == Task::Contracts, STEPS)?
        };
        if (stats.mean - delta).abs() > 1e-9 {
            return Err("paired and marginal scores disagree".into());
        }
        write!(
            line,
            ",{},{},{},{}",
            stats.action,
            stats.reward,
            stats.variance(),
            stats.steps
        )?;
    }
    Ok(line)
}

pub(crate) fn experiment() -> Result<()> {
    let mut header = String::from(concat!(
        "panel,task,seed,roots,draws,checks,assembly,prefix,vote_a,vote_b,r_mask,",
        "rival,s_moves,m_moves,c_moves,r_moves,s_j,m_j,c_j,r_j,a_j,k_j,",
        "m_rows,c_rows,r_rows,a_rows,k_rows",
    ));
    for pair in ["sm", "sc", "cm", "rc"] {
        write!(
            header,
            ",{pair}_action,{pair}_reward,{pair}_variance,{pair}_steps"
        )?;
    }
    println!("{header}");
    panels(9030, |panel, task, seed, trust| {
        if seed.is_multiple_of(2) {
            let left = replay::decide(task, seed, trust)?;
            let right = replay::decide(task, seed + 1, trust)?;
            let p = left.finish()?;
            let q = right.finish()?;
            println!("{}", record(panel, task, seed, &p, &q)?);
            println!("{}", record(panel, task, seed + 1, &q, &p)?);
        }
        Ok(())
    })
}
