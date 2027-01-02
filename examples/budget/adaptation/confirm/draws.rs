//! Export the conditional simulator law only after the real comparison.
//! See docs/performance/budget/menus/draws/protocol.md.

use super::{
    Backup, Checkpoint, Fit, Intervention, Mean, Result, Rng, SAMPLES, Sampler, TASKS, Task, Trial,
    Write, checkpoint, draw_seed, io, run,
};
use crate::{CAP, SMALL, tasks::GAMMA};
use arbolearn::rl::mdp::{Branch, Mdp};

#[path = "draws/attribution.rs"]
mod attribution;
#[path = "draws/rival.rs"]
mod rival;

fn bits(mask: &[bool]) -> u32 {
    mask.iter()
        .enumerate()
        .fold(0_u32, |v, (i, &keep)| v | (u32::from(keep) << i))
}

// Preserve the two checkpoints and all visited Q values. The retrospective
// arm also reuses the original menu when replacing the dynamics.
#[derive(Debug)]
struct Proposals {
    prefix: Checkpoint,
    full: Checkpoint,
    visited: u32,
    scores: Vec<(usize, f64)>,
}

fn proposals(fit: &Fit, t: &Trial, menu: &[bool], dynamics: bool) -> Result<Proposals> {
    let width = menu.iter().filter(|&&keep| keep).count();
    if width == 1 {
        let direct = Checkpoint {
            action: menu.iter().position(|&keep| keep).ok_or("empty menu")?,
            ..Checkpoint::default()
        };
        return Ok(Proposals {
            prefix: direct,
            full: direct,
            visited: 0,
            scores: Vec::new(),
        });
    }
    let change = Intervention {
        dynamics,
        ..Intervention::default()
    };
    let mut search = fit.search(t, CAP, Some(menu), change)?;
    search.advance(SMALL)?;
    let prefix = checkpoint(&search)?;
    let offered = search.finish()?;
    let full = checkpoint(&search)?;
    let mut scores = Vec::with_capacity(width);
    let mut visited = 0;
    let mut visits = 0;
    for (action, count, value) in search.visited_root() {
        let q = value.ok_or("missing Q on a visited action")?;
        assert!(q.is_finite() && offered.contains(&action));
        assert_eq!(menu.get(action), Some(&true));
        assert_eq!(visited & (1 << action), 0);
        visited |= 1 << action;
        scores.push((action, q));
        visits += count;
    }
    assert_eq!(visits, u64::from(CAP));
    scores.sort_unstable_by_key(|&(a, _)| a);
    Ok(Proposals {
        prefix,
        full,
        visited,
        scores,
    })
}

#[test]
fn draw_attribution_root_q_matches_the_full_explanation() -> Result<()> {
    for task in TASKS {
        let t = task.trial(42)?;
        let mut search = t.start(1., CAP, Intervention::default())?;
        for visits in [SMALL, CAP] {
            search.advance(visits)?;
            let rows = search.rows()?;
            let explained = rows.iter().map(|r| (r.action, r.visits, Some(r.q)));
            assert!(search.visited_root().eq(explained));
        }
    }
    Ok(())
}

fn base(block: u64, task: usize, stream: u64) -> u64 {
    0x6472_6177_0000_0000 + block * 10_000_000 + task as u64 * 1_000_000 + stream * 4096
}

#[derive(Debug, PartialEq)]
struct Atom {
    payoff: f64,
    probability: f64,
    fitted: f64,
}

// The first step commits to the contract. Only the next step reveals
// the rate used by Sampler::draw for its Bernoulli observation.
fn rate(mdp: &Mdp, root: usize, action: usize) -> Result<f64> {
    let [commit] = mdp.outcomes(root, action).ok_or("missing contract")? else {
        return Err("stochastic commitment".into());
    };
    let [payment] = mdp.outcomes(commit.next, 0).ok_or("missing payment")? else {
        return Err("stochastic payment rate".into());
    };
    assert_eq!((commit.reward, payment.next), (0., commit.next));
    Ok(payment.reward)
}

fn law(task: Task, t: &Trial, action: usize) -> Result<Vec<Atom>> {
    if task == Task::Contracts {
        let probability = rate(&t.task, t.root, action)?;
        let fitted = rate(&t.fitted, t.root, action)?;
        return Ok(vec![
            Atom {
                payoff: 0.,
                probability: 1. - probability,
                fitted: 1. - fitted,
            },
            Atom {
                payoff: GAMMA / (1. - GAMMA),
                probability,
                fitted,
            },
        ]);
    }

    let payoff = |b: &Branch| -> Result<f64> {
        let terminal = t.task.legal(b.next).ok_or("missing successor")?.is_empty();
        Ok(Backup {
            reward: b.reward,
            discount: if terminal { 0. } else { GAMMA * b.discount },
        }
        .apply(*t.critic.get(b.next).ok_or("missing continuation")?))
    };
    let mut atoms = Vec::new();
    for b in t.task.outcomes(t.root, action).ok_or("missing task row")? {
        atoms.push(Atom {
            payoff: payoff(b)?,
            probability: b.probability,
            fitted: 0.,
        });
    }
    // A missing observation drops a branch from the fit. The order of
    // the survivors need not match. Equal payoffs are interchangeable.
    for b in t.fitted.outcomes(t.root, action).ok_or("missing fit row")? {
        let x = payoff(b)?;
        let atom = atoms
            .iter_mut()
            .find(|a| a.payoff == x)
            .ok_or("unknown return")?;
        atom.fitted += b.probability;
    }
    for (mdp, fitted) in [(&t.task, false), (&t.fitted, true)] {
        let mean: f64 = atoms
            .iter()
            .map(|a| a.payoff * if fitted { a.fitted } else { a.probability })
            .sum();
        let reference = mdp.action_value(t.root, action, GAMMA, &t.critic)?;
        assert!((mean - reference).abs() < 1e-10);
    }
    Ok(atoms)
}

#[test]
#[ignore = "two blocks of unchanged Draw16 searches with offline conditional laws"]
fn draw_distribution_panel() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "draw_root,block,task,stream,offset,fit_seed,eval_seed,draw_seed,width,prefix_visits,prefix_rows,visits,rows,prefix,full,winner,prefix_regret,full_regret"
    )?;
    writeln!(
        out,
        "draw_law,block,task,stream,offset,action,n,mean,payoff,probability,fitted,..."
    )?;
    for block in 0..2 {
        for (id, task) in TASKS.into_iter().enumerate() {
            for stream in 0..32 {
                let base = base(block, id, stream);
                let fit = Fit::new(task, base)?;
                for offset in 0..128 {
                    let seed = base + 1024 + offset;
                    let t = task.trial(seed)?;
                    let record = run(Mean::Exact, &fit, task, &t, seed)?;
                    let [p, f, _, winner] = record.actions();
                    let key = format!("{block},{task:?},{stream},{offset}");
                    write!(
                        out,
                        "draw_root,{key},{base},{seed},{},{}",
                        draw_seed(seed),
                        record.width
                    )?;
                    for c in [record.prefix, record.full] {
                        write!(out, ",{},{}", c.visits, c.rows)?;
                    }
                    writeln!(out, ",{p},{f},{winner},{},{}", t.regret(p)?, t.regret(f)?)?;
                    assert_eq!(p == f, record.pairs.is_empty());
                    if let Some(pair) = record.pairs.last() {
                        assert_eq!(pair.n, SAMPLES);
                        for (action, mean) in [(p, pair.prefix), (f, pair.full)] {
                            write!(out, "draw_law,{key},{action},{},{mean}", pair.n)?;
                            for a in law(task, &t, action)? {
                                write!(out, ",{},{},{}", a.payoff, a.probability, a.fitted)?;
                            }
                            writeln!(out)?;
                        }
                    }
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[test]
fn draw_distribution_covers_the_unchanged_simulator() -> Result<()> {
    for task in TASKS {
        let t = task.trial(42)?;
        let simulator = Sampler { task, trial: &t };
        for action in 0..t.forecast.len() {
            let atoms = law(task, &t, action)?;
            assert!(atoms.len() <= 3);
            for i in 0..SAMPLES {
                let x = simulator.draw(action, &mut Rng::new(u64::from(i)))?;
                assert!(atoms.iter().any(|a| a.payoff == x && a.probability > 0.));
            }
        }
    }
    Ok(())
}

#[test]
fn draw_distribution_contract_payments_ignore_the_critic() -> Result<()> {
    let mut t = Task::Contracts.trial(22)?;
    let atoms = law(Task::Contracts, &t, 0)?;
    let [_, win] = atoms.as_slice() else {
        return Err("expected a binary contract".into());
    };
    assert!((win.probability * win.payoff - t.truth.first().ok_or("missing label")?).abs() < 1e-9);
    t.critic.fill(f64::NAN);
    assert_eq!(atoms, law(Task::Contracts, &t, 0)?);
    Ok(())
}
