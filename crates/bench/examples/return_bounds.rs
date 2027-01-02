//! Replay fixed evaluation streams from the depth-one controller experiment.
//! Read records.csv from stdin and emit the first proof for each schedule.

use arbolearn::root::{BoundedReturns, BranchSamples, Rule};
use std::io::{self, BufRead};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Interval = (f64, f64);
const N: usize = 32;

struct Pair {
    direct: f64,
    search: f64,
    task: Interval,
    reset: Interval,
}

fn evaluate(key: &str, panel: &[Pair], expected: usize) -> Result<()> {
    let first = panel.first().ok_or("empty panel")?;
    if panel.len() != N || panel.iter().any(|p| p.task != first.task) {
        return Err("expected 32 consistent pairs".into());
    }
    // Audit the full archive separately. The stopping rule below never sees the hidden suffix or the full panel winner.
    let mut full = [BranchSamples::new(), BranchSamples::new()];
    for pair in panel {
        for (row, reward) in full.iter_mut().zip([pair.direct, pair.search]) {
            for (lo, hi) in [pair.task, pair.reset] {
                if !(lo..=hi).contains(&reward) {
                    return Err(format!("return outside its interval on {key}").into());
                }
            }
            row.observe(reward)?;
        }
    }
    let [a, b] = full;
    let winner = Rule::Argmax.targets(0, [a.branch(0)?, b.branch(1)?])?;
    if !winner.policy.contains(&(expected, 1.)) {
        return Err(format!("incorrect full panel winner for {key}").into());
    }
    let resets: Vec<_> = panel.iter().map(|p| p.reset).collect();
    let uniform = BoundedReturns::uniform(N as u64, first.task)?;
    let ordered = BoundedReturns::from_bounds(&resets)?;
    for (scope, empty) in [("task", uniform), ("initial", ordered)] {
        for method in ["direct", "pairs", "direct_both", "alternating"] {
            let mut rows = [empty.clone(), empty.clone()];
            let complete_first = matches!(method, "direct" | "direct_both");
            if complete_first {
                for pair in panel {
                    rows[0].observe(pair.direct)?;
                }
            }
            let settled = |rows: &[BoundedReturns<'_>; 2]| {
                BoundedReturns::settled_slot(rows).is_some_and(|i| {
                    // The one-sided control always finishes a winning challenger.
                    method != "direct" || i == 0 || rows[1].remaining() == 0
                })
            };
            for pair in panel {
                if settled(&rows) {
                    break;
                }
                if !complete_first {
                    rows[0].observe(pair.direct)?;
                    if method == "alternating" && settled(&rows) {
                        break;
                    }
                }
                rows[1].observe(pair.search)?;
            }
            let pick = BoundedReturns::settled_slot(&rows).ok_or("unfinished comparison")?;
            if pick != expected {
                return Err(format!("full panel and prefix disagree on {key}").into());
            }
            let [a, b] = rows;
            let (dlo, dhi) = a.mean_bounds();
            let (slo, shi) = b.mean_bounds();
            let direct = N as u64 - a.remaining();
            let search = N as u64 - b.remaining();
            println!("{key},{scope},{method},{pick},{direct},{search},{dlo},{dhi},{slo},{shi}");
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut input = io::stdin().lock().lines();
    let header = input.next().ok_or("no input")??;
    if header
        != concat!(
            "panel,task,seed,test,validation,id,direct_reward,direct_steps,direct_success,",
            "search_reward,search_steps,search_success,model_steps,leaf_rows,task_lower,",
            "task_upper,lower,upper,pick"
        )
    {
        return Err("unrecognized evaluation record".into());
    }
    println!("panel,task,seed,test,validation,scope,rule,pick,direct,search,dlo,dhi,slo,shi");
    let mut pairs = Vec::with_capacity(N);
    let mut group = None;
    let mut seen = std::collections::HashSet::new();
    for line in input {
        let line = line?;
        let fields: Vec<_> = line.split(',').collect();
        let [
            p,
            t,
            s,
            test,
            seed,
            id,
            direct,
            _,
            _,
            search,
            _,
            _,
            _,
            _,
            l,
            h,
            a,
            b,
            pick,
        ] = fields.as_slice()
        else {
            return Err("wrong field count".into());
        };
        let key = format!("{p},{t},{s},{test},{seed}");
        let pick = pick.parse::<usize>()?;
        if id.parse::<usize>()? != pairs.len()
            || group.as_ref().is_some_and(|(k, i)| k != &key || *i != pick)
        {
            return Err("inconsistent order or label".into());
        }
        pairs.push(Pair {
            direct: direct.parse()?,
            search: search.parse()?,
            task: (l.parse()?, h.parse()?),
            reset: (a.parse()?, b.parse()?),
        });
        if pairs.len() == N {
            if !seen.insert(key.clone()) {
                return Err("repeated evaluation group".into());
            }
            evaluate(&key, &pairs, pick)?;
            pairs.clear();
            group = None;
        } else if group.is_none() {
            group = Some((key, pick));
        }
    }
    if !pairs.is_empty() || seen.is_empty() {
        return Err("incomplete evaluation stream".into());
    }
    Ok(())
}
