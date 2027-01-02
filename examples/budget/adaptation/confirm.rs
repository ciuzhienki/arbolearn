//! Ask for fresh evidence only when one search changes its recommendation.
//! The root slots preserve the incumbent on an exact tie, even if the new action has a lower original slot number.

use super::{Fit, Intervention, Result, TASKS, Task, Trial};
use crate::{CAP, SMALL, adaptation::rollouts::Sampler, audit, tasks::SAMPLES};
use arbolearn::{
    rng::Rng,
    root::ranked_argmax,
    sampled::{self, RootSchedule, Scenarios, Tree, TreeConfig, Widening},
    utility::Backup,
};
use std::{
    io::{self, Write},
    num::NonZeroU32,
};

#[path = "confirm/checks.rs"]
mod checks;
#[path = "confirm/draws.rs"]
mod draws;

fn base(block: u64, task: usize, stream: u64) -> u64 {
    0x636f_6e66_0000_0000 + block * 10_000_000 + task as u64 * 1_000_000 + stream * 4096
}

fn draw_seed(seed: u64) -> u64 {
    seed | (1 << 63)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Pair {
    n: u32,
    prefix: f64,
    full: f64,
    winner: usize,
}

// Only this diagnostic can replay the original online readout. In either mode the same sampled tree chooses the action and the simulator seed.
#[derive(Clone, Copy, PartialEq)]
enum Mean {
    Exact,
    Incremental,
}

fn confirm(
    mode: Mean,
    prefix: usize,
    full: usize,
    seed: u64,
    mut draw: impl FnMut(usize, u64) -> Result<f64>,
) -> Result<Vec<Pair>> {
    if prefix == full {
        return Ok(Vec::new());
    }
    let actions = [prefix, full];
    let config = TreeConfig {
        simulations: 2 * SAMPLES,
        max_depth: 1,
        exploration: 0.,
        actions: Widening::Fixed(NonZeroU32::MIN.saturating_add(1)),
        outcomes: Widening::Always,
        schedule: RootSchedule {
            initial_rounds: SAMPLES,
            scenarios: Scenarios::BySlot,
        },
    };
    let mut tree = Tree::new((), config, seed)?;
    let mut pairs = Vec::new();
    let mut old = [0.; 2];
    while let Some(input) = tree.try_request(|_, slot, _| {
        actions
            .get(slot)
            .copied()
            .ok_or(sampled::Error::InvalidConfig)
    })? {
        let reward = draw(input.action, input.seed)?;
        if mode == Mean::Incremental {
            let estimate = if input.action == prefix {
                &mut old[0]
            } else {
                &mut old[1]
            };
            let step = reward - *estimate;
            assert!(step.is_finite(), "only bounded simulator returns");
            *estimate += step / f64::from(tree.completed() / 2 + 1);
        }
        tree.resolve(
            Backup {
                reward,
                discount: 0.,
            },
            0.,
            None,
        )?;
        let total = tree.completed();
        if total >= 2 && total.is_power_of_two() {
            let out = tree.outcome().ok_or("empty sampled root")?;
            let [a, b] = out.policy.as_slice() else {
                return Err("missing comparison slot".into());
            };
            assert_eq!([a.action, b.action], actions);
            assert_eq!((a.visits, b.visits), (total / 2, total / 2));
            let winner = out.best().ok_or("invalid sampled decision")?;
            assert_eq!(winner, if b.mean > a.mean { full } else { prefix });
            pairs.push(match mode {
                Mean::Exact => Pair {
                    n: a.visits,
                    prefix: a.mean,
                    full: b.mean,
                    winner,
                },
                Mean::Incremental => Pair {
                    n: a.visits,
                    prefix: old[0],
                    full: old[1],
                    winner: if old[1] > old[0] { full } else { prefix },
                },
            });
        }
    }
    assert_eq!(
        (tree.completed(), tree.samples()),
        (2 * SAMPLES, 2 * SAMPLES)
    );
    assert_eq!(pairs.last().map(|p| p.n), Some(SAMPLES));
    Ok(pairs)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Checkpoint {
    action: usize,
    visits: u64,
    rows: usize,
    depth: usize,
}

fn checkpoint(run: &audit::Run<'_>) -> Result<Checkpoint> {
    let (visits, depth) = run.shape();
    Ok(Checkpoint {
        action: run.action()?,
        visits,
        rows: run.evaluations(),
        depth,
    })
}

#[derive(Debug, PartialEq)]
struct Record {
    width: usize,
    prefix: Checkpoint,
    full: Checkpoint,
    greedy: usize,
    pairs: Vec<Pair>,
}

impl Record {
    fn actions(&self) -> [usize; 4] {
        let winner = self.pairs.last().map_or(self.prefix.action, |p| p.winner);
        [self.prefix.action, self.full.action, self.greedy, winner]
    }

    fn write(
        &self,
        t: &Trial,
        task: Task,
        key: &str,
        base: u64,
        seed: u64,
        out: &mut impl Write,
    ) -> Result<()> {
        let draw = draw_seed(seed);
        write!(
            out,
            "confirm_root,{key},{base},{seed},{draw},{}",
            self.width
        )?;
        for c in [self.prefix, self.full] {
            write!(out, ",{},{},{}", c.visits, c.rows, c.depth)?;
        }
        let actions = self.actions();
        for a in actions {
            write!(out, ",{a}")?;
        }
        // Neither the fitted verifier nor optimal values participate in play.
        for a in actions {
            write!(out, ",{}", t.regret(a)?)?;
        }
        for a in actions {
            write!(
                out,
                ",{}",
                t.verifier.get(a).ok_or("missing verifier value")?
            )?;
        }
        let n = self.pairs.last().map_or(0, |p| p.n);
        let bernoulli = if task == Task::Contracts { 2 * n } else { 0 };
        let steps = 2 * n + bernoulli;
        writeln!(out, ",{n},{n},{steps},{bernoulli}")?;
        for p in &self.pairs {
            writeln!(
                out,
                "confirm_pair,{key},{},{},{},{}",
                p.n, p.prefix, p.full, p.winner
            )?;
        }
        Ok(())
    }
}

fn run(mode: Mean, fit: &Fit, task: Task, t: &Trial, seed: u64) -> Result<Record> {
    let mask = fit.menu.candidate_mask(&t.forecast)?.collect::<Vec<_>>();
    let width = mask.iter().filter(|&&keep| keep).count();
    if width == 1 {
        let action = mask.iter().position(|&keep| keep).ok_or("empty menu")?;
        let direct = Checkpoint {
            action,
            ..Checkpoint::default()
        };
        return Ok(Record {
            width,
            prefix: direct,
            full: direct,
            greedy: action,
            pairs: Vec::new(),
        });
    }

    let mut search = fit.search(t, CAP, Some(&mask), Intervention::default())?;
    search.advance(SMALL)?;
    let prefix = checkpoint(&search)?;
    let offered = search.finish()?;
    let full = checkpoint(&search)?;
    assert_eq!(
        (prefix.visits, full.visits),
        (u64::from(SMALL), u64::from(CAP))
    );
    assert!(prefix.rows <= full.rows && prefix.depth <= full.depth);

    // Replay uses a fitted-model reference only to decompose the fixed tree.
    // Rank the alternative continuation itself, with no reference payoff.
    let rows = search.rows()?;
    let (greedy, _) = ranked_argmax(rows.iter().map(|r| (r.action, r.greedy, r.greedy)))?;
    for a in [prefix.action, full.action, greedy] {
        assert!(offered.contains(&a) && mask.get(a) == Some(&true));
    }
    let sampler = Sampler { task, trial: t };
    let pairs = confirm(
        mode,
        prefix.action,
        full.action,
        draw_seed(seed),
        |slot, rng| sampler.draw(slot, &mut Rng::new(rng)),
    )?;
    Ok(Record {
        width,
        prefix,
        full,
        greedy,
        pairs,
    })
}

#[test]
#[ignore = "two independent blocks of fixed menu fits and fresh simulator comparisons"]
fn confirm_draw_panel() -> Result<()> {
    let mode = match std::env::var("ARBOLEARN_CONFIRM_INCREMENTAL").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => Mean::Exact,
        Ok("1") => Mean::Incremental,
        _ => return Err("ARBOLEARN_CONFIRM_INCREMENTAL expects 0 or 1".into()),
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "confirm_root,block,task,stream,offset,fit_seed,eval_seed,draw_seed,width,prefix_visits,prefix_rows,prefix_depth,visits,rows,depth,prefix,full,greedy,winner,prefix_regret,full_regret,greedy_regret,winner_regret,prefix_verifier,full_verifier,greedy_verifier,winner_verifier,prefix_draws,full_draws,sim_steps,bernoulli"
    )?;
    writeln!(
        out,
        "confirm_pair,block,task,stream,offset,n,prefix_mean,full_mean,winner"
    )?;
    for block in 0..2 {
        for (id, task) in TASKS.into_iter().enumerate() {
            for stream in 0..32 {
                let base = base(block, id, stream);
                let fit = Fit::new(task, base)?;
                for offset in 0..128 {
                    let seed = base + 1024 + offset;
                    let t = task.trial(seed)?;
                    let key = format!("{block},{task:?},{stream},{offset}");
                    run(mode, &fit, task, &t, seed)?.write(&t, task, &key, base, seed, &mut out)?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[test]
fn confirm_keeps_exact_ties_and_skips_agreement() -> Result<()> {
    use std::collections::BTreeSet;

    let empty = confirm(
        Mean::Exact,
        5,
        5,
        19,
        |_, _| Err("unexpected sample".into()),
    )?;
    assert!(empty.is_empty());
    let mut seeds = BTreeSet::new();
    let pairs = confirm(Mean::Exact, 5, 1, 19, |slot, seed| {
        assert_eq!(slot, if seeds.len().is_multiple_of(2) { 5 } else { 1 });
        assert!(seeds.insert(seed));
        Ok(3.)
    })?;
    assert_eq!(seeds.len(), 2 * SAMPLES as usize);
    assert!(pairs.iter().map(|p| p.n).eq([1, 2, 4, 8, 16]));
    assert!(
        pairs
            .iter()
            .all(|p| (p.prefix, p.full, p.winner) == (3., 3., 5))
    );
    Ok(())
}

#[test]
fn confirm_equal_counts_keep_the_first_action_independent_of_order() -> Result<()> {
    let mut original = Vec::new();
    for mode in [Mean::Exact, Mean::Incremental] {
        let mut samples = Vec::new();
        let pairs = confirm(mode, 5, 1, 29, |slot, seed| {
            let draw = samples.len() / 2;
            let reward = f64::from(if slot == 5 { draw == 7 } else { draw == 0 });
            samples.push((slot, seed, reward.to_bits()));
            Ok(reward)
        })?;
        if mode == Mean::Exact {
            original = samples;
        } else {
            assert_eq!(samples, original);
        }
        let result = pairs.iter().find(|p| p.n == 8).ok_or("missing draw")?;
        assert_eq!(result.prefix, 0.125);
        match mode {
            Mean::Exact => assert_eq!((result.full, result.winner), (0.125, 5)),
            Mean::Incremental => assert_eq!((result.full, result.winner), (0.125_f64.next_up(), 1)),
        }
    }
    Ok(())
}

#[test]
fn confirm_reads_nested_means_on_one_tree() -> Result<()> {
    let mut count = 0;
    let pairs = confirm(Mean::Exact, 3, 7, 29, |slot, _| {
        count += 1;
        Ok(if slot == 3 {
            0.
        } else if count <= 2 {
            -1.
        } else {
            1.
        })
    })?;
    assert_eq!(count, 2 * SAMPLES);
    for p in pairs {
        assert_eq!(p.prefix, 0.);
        assert!((p.full - (1. - 2. / f64::from(p.n))).abs() < 1e-12);
        assert_eq!(p.winner, if p.n <= 2 { 3 } else { 7 });
    }
    Ok(())
}

#[test]
fn confirm_uses_no_value_labels_for_the_old_contract_switch() -> Result<()> {
    // Replay the old fifth-transition reversal, outside both new blocks.
    let base = 0x6761_7465_0000_0000 + 2 * 1_000_000 + 12 * 4096;
    let seed = base + 1024 + 40;
    let task = Task::Contracts;
    let fit = Fit::new(task, base)?;
    let mut t = task.trial(seed)?;
    let expected = run(Mean::Exact, &fit, task, &t, seed)?;
    assert_eq!((expected.prefix.action, expected.full.action), (5, 7));
    assert_eq!(expected.pairs.len(), 5);
    t.verifier.clear();
    t.truth.clear();
    assert_eq!(run(Mean::Exact, &fit, task, &t, seed)?, expected);
    Ok(())
}

#[test]
#[ignore = "replay every model and simulator decision with a changed action"]
fn replay_confirm_disagreements() -> Result<()> {
    let index = crate::tests::archived("docs/performance/budget/menus/confirm-cases.csv")?;
    let mut cases = index.lines();
    assert_eq!(
        cases.next(),
        Some(
            "block,task,stream,offset,prefix,full,greedy,winner,full_minus_prefix,winner_minus_full"
        )
    );
    assert_eq!(cases.clone().count(), 5_046);
    let mut cases = cases.peekable();
    // Each pair counts all disagreements and the subset that required simulation. A different greedy replay alone never triggers a draw.
    let expected = [
        [(926, 516), (1_033, 725), (615, 581)],
        [(934, 555), (920, 653), (618, 593)],
    ];
    for (block, counts) in (0..2).zip(expected) {
        for (id, (task, target)) in TASKS.into_iter().zip(counts).enumerate() {
            let mut count = (0, 0);
            for stream in 0..32 {
                let key = format!("{block},{task:?},{stream},");
                if !cases.peek().is_some_and(|s| s.starts_with(&key)) {
                    continue;
                }
                let base = base(block, id, stream);
                let fit = Fit::new(task, base)?;
                let mut previous = None;
                while let Some(row) = cases.next_if(|s| s.starts_with(&key)) {
                    let mut fields = row.strip_prefix(&key).ok_or("invalid case")?.split(',');
                    let offset = fields.next().ok_or("missing offset")?.parse::<u64>()?;
                    assert!(offset < 128 && previous.is_none_or(|n| n < offset), "{row}");
                    previous = Some(offset);
                    let seed = base + 1024 + offset;
                    let t = task.trial(seed)?;
                    let actions = run(Mean::Exact, &fit, task, &t, seed)?.actions();
                    let [prefix, full, greedy, winner] = actions;
                    assert!(prefix != full || greedy != full);
                    count.0 += 1;
                    count.1 += usize::from(prefix != full);
                    for a in actions {
                        let expected = fields.next().ok_or("missing slot")?.parse::<usize>()?;
                        assert_eq!(a, expected, "{row}");
                    }
                    for (a, b) in [(full, prefix), (winner, full)] {
                        let delta = t.regret(a)? - t.regret(b)?;
                        let expected = fields.next().ok_or("missing difference")?.parse::<f64>()?;
                        assert!((delta - expected).abs() <= 1e-9, "{row}");
                    }
                    assert!(fields.next().is_none());
                }
            }
            assert_eq!(count, target, "block={block} task={task:?}");
        }
    }
    assert!(cases.next().is_none());
    Ok(())
}
