//! Produce complete policies before scoring them from reset.

mod tree;
mod world;

use arbolearn::{
    rl::mdp::{Mdp, Solution},
    rng::Rng,
};
use std::{
    fmt::Display,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};
use tree::{PLAY, Plan, Root};
use world::{Data, Fit};

const GAMMA: f64 = 0.9;
const STEPS: usize = 320;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn vector(out: &mut impl Write, items: impl IntoIterator<Item = impl Display>) -> Result<()> {
    for (i, item) in items.into_iter().enumerate() {
        write!(out, "{}{item}", if i == 0 { '\t' } else { ',' })?;
    }
    Ok(())
}

fn actions(solution: &Solution, live: &[usize]) -> Result<Vec<usize>> {
    live.iter()
        .map(|&s| solution.actions[s].ok_or_else(|| "missing decision".into()))
        .collect()
}

fn measure<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, u128)> {
    let start = Instant::now();
    let value = f()?;
    Ok((value, start.elapsed().as_nanos()))
}

#[derive(Clone, Copy)]
struct Method {
    b: u32,
    name: &'static str,
    plan: Plan,
}

// Choose plans without consulting any observation or test label.
fn methods(width: usize, config: &[&str], seed: u64) -> Result<Vec<Method>> {
    let mut list = Vec::new();
    for (b, pair) in [8, 16].into_iter().zip(config.as_chunks::<2>().0) {
        if pair[0] == "-" {
            for plan in Plan::grid(width) {
                for name in ["uniform", "joint"] {
                    list.push(Method { b, name, plan });
                }
            }
        } else {
            for name in [
                "uniform", "joint", "visits", "gap", "floor", "balanced", "random", "play",
                "tuned", "direct",
            ] {
                let plan = match name {
                    "play" | "direct" => PLAY,
                    "tuned" => Plan::lookup(pair[1], width)?,
                    _ => Plan::lookup(pair[0], width)?,
                };
                list.push(Method { b, name, plan });
            }
        }
    }
    Rng::new(seed.rotate_left(29)).shuffle(&mut list);
    Ok(list)
}

struct Policy {
    method: Method,
    schedule_ns: u128,
    tree_ns: u128,
    roots: Vec<Root>,
}

impl Policy {
    fn plain(name: &'static str, actions: &[usize]) -> Self {
        Self {
            method: Method {
                b: 0,
                name,
                plan: PLAY,
            },
            schedule_ns: 0,
            tree_ns: 0,
            roots: actions.iter().copied().map(Root::fallback).collect(),
        }
    }

    fn write(&self, out: &mut impl Write, live: &[usize], truth: &Mdp) -> Result<()> {
        let mut map = vec![None; truth.states()];
        for (&s, root) in live.iter().zip(&self.roots) {
            map[s] = Some(root.action);
        }
        let value = truth.evaluate_policy(&map, GAMMA, STEPS)?[truth.start()];
        let Method { b, name, plan } = self.method;
        let config = if b == 0 || name == "direct" {
            "-".to_string()
        } else {
            plan.name()
        };
        write!(
            out,
            "D\t{b}\t{name}\t{config}\t{}\t{}\t{value}",
            self.schedule_ns, self.tree_ns
        )?;
        for r in &self.roots {
            write!(
                out,
                "\t{},{},{},{},{},{}",
                r.action, r.visits, r.recurrent, r.depth, r.admitted, r.tried
            )?;
        }
        writeln!(out)?;
        Ok(())
    }
}

fn collect(out: &mut impl Write, words: &[&str]) -> Result<()> {
    let &[panel, task, index, number, _, _, _, _] = words else {
        return Err("expected eight columns".into());
    };
    let seed: u64 = number.parse()?;
    let mut rng = Rng::new(seed);
    let truth = world::world(task, &mut rng)?;
    let (data, sample_ns) = measure(|| Data::draw(&truth, &mut rng))?;
    let live = &data.live;
    let (fit, fit_ns);
    let (pooled, pooled_ns);
    if seed & 1 == 0 {
        (fit, fit_ns) = measure(|| Fit::new(&data))?;
        (pooled, pooled_ns) = measure(|| data.pooled())?;
    } else {
        (pooled, pooled_ns) = measure(|| data.pooled())?;
        (fit, fit_ns) = measure(|| Fit::new(&data))?;
    }
    let (model, model_ns) = measure(|| fit.model(live))?;
    let mut policies = vec![
        Policy::plain("zero", &fit.zero),
        Policy::plain("pooled", &actions(&pooled, live)?),
    ];
    let mut signals = None;
    for method in methods(fit.a.actions(), &words[4..], seed)? {
        let (schedule, schedule_ns) =
            measure(|| tree::assign(method.name, method.b, &fit, live, seed))?;
        let (roots, tree_ns) = measure(|| {
            let mut results = Vec::with_capacity(live.len());
            for (i, &s) in live.iter().enumerate() {
                let v = schedule.quota[i];
                let root = if v == 0 {
                    Root::fallback(fit.zero[i])
                } else if method.name == "direct" {
                    Root::fallback(fit.direct(i))
                } else {
                    tree::search(&model, s, seed, method.plan, v)?
                };
                results.push(root);
            }
            Ok(results)
        })?;
        if method.name == "joint" && signals.is_none() {
            signals = Some((schedule.d, schedule.g));
        }
        policies.push(Policy {
            method,
            schedule_ns,
            tree_ns,
            roots,
        });
    }
    let (d, g) = signals.ok_or("missing placement audit")?;
    writeln!(
        out,
        "G\t{panel}\t{task}\t{index}\t{seed}\t{sample_ns}\t{fit_ns}\t{model_ns}\t{pooled_ns}"
    )?;
    write!(out, "F")?;
    vector(out, data.codes())?;
    vector(out, actions(&fit.b, live)?)?;
    vector(out, actions(&fit.c, live)?)?;
    vector(out, actions(&world::solve(&truth)?, live)?)?;
    vector(out, d)?;
    vector(out, g)?;
    writeln!(out)?;
    for policy in policies {
        policy.write(out, live, &truth)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        collect(&mut out, &line?.split('\t').collect::<Vec<_>>())?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_deployed_policy_can_be_evaluated() -> Result<()> {
        for task in ["stock", "shift", "lake", "lake8", "cliff"] {
            let mut out = Vec::new();
            collect(
                &mut out,
                &[
                    "test", task, "0", "123", "t-16-0", "p-2-2", "p-2-0", "t-16-2",
                ],
            )?;
            let text = String::from_utf8(out)?;
            assert_eq!(text.lines().count(), 24);
        }
        Ok(())
    }
}
