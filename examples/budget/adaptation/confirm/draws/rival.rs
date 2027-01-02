//! A challenger on independent panels, fixed in
//! docs/performance/budget/menus/draws/rival-protocol.md.

use super::super::{Pair, confirm, ranked_argmax};
use super::{
    Fit, Mean, Proposals, Result, Rng, Sampler, TASKS, Task, Trial, Write, draw_seed, io, law,
    proposals,
};

fn base(block: u64, task: usize, stream: u64) -> u64 {
    0x7269_7661_0000_0000 + block * 10_000_000 + task as u64 * 1_000_000 + stream * 4096
}

fn list_seed(seed: u64) -> u64 {
    seed | (1 << 59)
}

// No models, reference payoffs or simulator outcomes enter this function.
// Scores contain every visited menu action in physical action order.
fn targets(p: usize, f: usize, scores: &[(usize, f64)], seed: u64) -> Result<[usize; 2]> {
    if p != f {
        return Ok([f; 2]);
    }
    let mut challengers = scores.iter().copied().filter(|&(a, _)| a != p);
    let size = challengers.clone().count();
    if size == 0 {
        return Ok([p; 2]);
    }
    let (ranked, _) = ranked_argmax(challengers.clone().map(|(a, q)| (a, q, q)))?;
    if size == 1 {
        return Ok([ranked; 2]);
    }
    let i = Rng::new(list_seed(seed)).index(size).ok_or("empty list")?;
    let (random, _) = challengers.nth(i).ok_or("missing rival")?;
    Ok([ranked, random])
}

struct Decisions {
    ranked: usize,
    random: usize,
    left: Option<Pair>,
    right: Option<Pair>,
}

fn decide(record: &Proposals, task: Task, t: &Trial, seed: u64) -> Result<Decisions> {
    let p = record.prefix.action;
    let [ranked, random] = targets(p, record.full.action, &record.scores, seed)?;
    let simulator = Sampler { task, trial: t };
    let compare = |action| -> Result<Option<Pair>> {
        let pairs = confirm(Mean::Exact, p, action, draw_seed(seed), |slot, rng| {
            simulator.draw(slot, &mut Rng::new(rng))
        })?;
        Ok(pairs.last().copied())
    };
    let left = compare(ranked)?;
    let right = if ranked == random {
        left
    } else {
        compare(random)?
    };
    assert_eq!(left.map(|x| x.prefix), right.map(|x| x.prefix));
    Ok(Decisions {
        ranked,
        random,
        left,
        right,
    })
}

fn emit(
    out: &mut impl Write,
    fit: &Fit,
    task: Task,
    t: &Trial,
    seed: u64,
    key: &str,
) -> Result<()> {
    let mask = fit.menu.candidate_mask(&t.forecast)?.collect::<Vec<_>>();
    let bits = super::bits(&mask);
    let record = proposals(fit, t, &mask, false)?;
    let p = record.prefix.action;
    let f = record.full.action;
    let Decisions {
        ranked,
        random,
        left,
        right,
    } = decide(&record, task, t, seed)?;
    let q = left.map_or(p, |x| x.winner);
    let u = right.map_or(p, |x| x.winner);
    let baseline = if p == f { p } else { q };

    // Only the offline checker sees the counterfactual candidate laws.
    writeln!(
        out,
        "rival_root,{key},{seed},{},{},{bits},{},{p},{f},{},{},{ranked},{random},{baseline},{q},{u},{}",
        draw_seed(seed),
        list_seed(seed),
        record.visited,
        record.prefix.rows,
        record.full.rows,
        t.regret(p)?
    )?;
    let (Some(left), Some(right)) = (left, right) else {
        assert_eq!(p, ranked);
        return Ok(());
    };
    for &(action, value) in &record.scores {
        if p != f && action != p && action != f {
            continue;
        }
        let sample = if action == p {
            Some(left.prefix)
        } else if action == ranked {
            Some(left.full)
        } else if action == random {
            Some(right.full)
        } else {
            None
        };
        write!(
            out,
            "rival_arm,{key},{action},{value},{},",
            t.regret(action)?
        )?;
        match sample {
            Some(value) => write!(out, "{value}")?,
            None => write!(out, "-")?,
        }
        for atom in law(task, t, action)? {
            write!(out, ",{},{}", atom.payoff, atom.probability)?;
        }
        writeln!(out)?;
    }
    Ok(())
}

#[test]
#[ignore = "two independent panels of ranked and random agreement challenges"]
fn draw_rival_panel() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "rival_root,block,task,stream,offset,seed,sim_seed,list_seed,menu,visited,prefix,full,prefix_rows,rows,ranked,random,baseline,ranked_choice,random_choice,prefix_regret"
    )?;
    writeln!(
        out,
        "rival_arm,block,task,stream,offset,action,q,regret,sample,payoff,probability,..."
    )?;
    for block in 0..2 {
        for (id, task) in TASKS.into_iter().enumerate() {
            for stream in 0..32 {
                let start = base(block, id, stream);
                let fit = Fit::new(task, start)?;
                for offset in 0..128 {
                    let seed = start + 1024 + offset;
                    let key = format!("{block},{task:?},{stream},{offset}");
                    emit(&mut out, &fit, task, &task.trial(seed)?, seed, &key)?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[test]
fn draw_rival_ranks_only_visited_alternatives() -> Result<()> {
    assert_eq!(targets(2, 2, &[], 1)?, [2, 2]);
    assert_eq!(targets(2, 2, &[(2, 4.), (3, 1.)], 1)?, [3, 3]);
    let scores = [(0, 2.), (2, 4.), (3, 2.), (4, 1.)];
    assert_eq!(targets(2, 4, &scores, 1)?, [4, 4]);
    let mut sampled = 0;
    for seed in 0..64 {
        let [q, random] = targets(2, 2, &scores, seed)?;
        assert_eq!(q, 0);
        sampled |= 1 << random;
    }
    assert_eq!(sampled, 0b11001);
    assert!(targets(2, 2, &[(1, f64::NAN)], 1).is_err());
    Ok(())
}

#[test]
fn draw_rival_keeps_baseline_on_a_change() -> Result<()> {
    let start = super::base(0, 2, 12);
    let seed = start + 1024 + 27;
    let task = Task::Contracts;
    let t = task.trial(seed)?;
    let fit = Fit::new(task, start)?;
    let replay = super::run(Mean::Exact, &fit, task, &t, seed)?;
    assert_ne!(replay.prefix.action, replay.full.action);
    let mask = fit.menu.candidate_mask(&t.forecast)?.collect::<Vec<_>>();
    let record = proposals(&fit, &t, &mask, false)?;
    let d = decide(&record, task, &t, seed)?;
    assert_eq!(d.left, replay.pairs.last().copied());
    assert_eq!(d.right, d.left);
    Ok(())
}
