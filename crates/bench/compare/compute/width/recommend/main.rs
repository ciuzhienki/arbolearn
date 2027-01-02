//! Compare fixed readers of one completed Arbolearn search.

#[allow(
    dead_code,
    reason = "The benchmark exports other games, policies, and adapters."
)]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
#[path = "../defaults/method.rs"]
mod method;
mod tasks {
    include!(env!("TASKS"));
    include!("../controls/dispatch.rs");
}
use arbolearn::{
    game::Utility,
    model::{self, Evaluator, ModelSearch, Prediction},
    rl::{
        Discrete,
        planning::{FiniteModel, Measured, Model},
    },
    rng::Rng,
    search::{Environment, Outcome, StopReason},
};
use std::{
    fmt::Write as _,
    hint::black_box,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};
use tasks::Input;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const POOL: usize = 8;
const N: usize = 6;
include!(env!("SIMPLE"));

#[derive(Clone, Copy, Debug)]
struct Row {
    action: usize,
    visits: u64,
    value: f64,
    prior: f64,
}

#[derive(Debug)]
struct Evidence {
    candidates: u64,
    keep: bool,
    tightened: u64,
    rows: Vec<Row>,
    scale: f64,
}

impl Evidence {
    fn capture<G: Environment>(out: &Outcome<'_, G>, mover: u8) -> Self
    where
        G::Action: Into<usize>,
    {
        let candidates = out
            .halving()
            .unwrap()
            .candidates()
            .fold(0u64, |m, a| m | (1u64 << a.into()));
        let mut tightened = 0u64;
        let mut rows = Vec::with_capacity(candidates.count_ones() as usize);
        let mut most = 0;
        for e in out.allowed_edges() {
            if e.bounds_for(mover).is_some_and(|b| b != (-1., 1.)) {
                tightened |= 1u64 << e.action.into();
            }
            most = most.max(e.visits);
            let action = e.action.into();
            if e.visits > 0 && candidates & (1u64 << action) != 0 {
                rows.push(Row {
                    action,
                    visits: e.visits,
                    value: e.value().unwrap().of(mover),
                    prior: e.prior,
                });
            }
        }
        assert!(!rows.is_empty());
        Self {
            candidates,
            keep: tightened != 0 || out.stop_reason() == Some(StopReason::Solved),
            tightened,
            rows,
            scale: out.standardized_scale(most),
        }
    }

    fn best(&self, reader: usize) -> usize {
        // Leader1, Leader0, Count, All1, and All0 use the same stored order.
        let score = |x: &Row| match reader {
            1 | 4 => self.scale.mul_add(x.value, x.prior.ln()),
            2 | 5 => x.value,
            3 => 0.,
            _ => unreachable!(),
        };
        let mut leader = &self.rows[0];
        for other in &self.rows[1..] {
            let better = if reader <= 3 && other.visits != leader.visits {
                other.visits > leader.visits
            } else if matches!(reader, 1 | 4) && other.prior == leader.prior {
                other.value > leader.value
            } else {
                score(other) > score(leader)
            };
            if better {
                leader = other;
            }
        }
        leader.action
    }

    fn encode(&self) -> String {
        let mut line = format!(
            "{:x}\t{}:{:x}\t{}",
            self.candidates,
            u8::from(self.keep),
            self.tightened,
            self.scale
        );
        for (i, r) in self.rows.iter().enumerate() {
            write!(
                line,
                "{}{}:{}:{}:{}",
                if i == 0 { '\t' } else { ',' },
                r.action,
                r.visits,
                r.prior,
                r.value
            )
            .unwrap();
        }
        line
    }
}

fn observe<G: Environment>(out: &Outcome<'_, G>, mover: u8, order: &mut Rng) -> String
where
    G::Action: Into<usize>,
{
    let mut choices = [0usize; N];
    let mut times = [0u128; N];
    let mut perm = [0, 1, 2, 3, 4, 5];
    order.shuffle(&mut perm);
    for k in perm {
        let begin = Instant::now();
        let play = || out.played_action().unwrap().into();
        let x = if k == 0 {
            play()
        } else {
            let evidence = Evidence::capture(out, mover);
            if evidence.keep {
                play()
            } else {
                evidence.best(k)
            }
        };
        choices[k] = black_box(x);
        times[k] = begin.elapsed().as_nanos();
    }
    let begin = Instant::now();
    let evidence = Evidence::capture(out, mover);
    assert_eq!(choices[0], choices[1], "{evidence:?}");
    let sample = evidence.encode();
    let elapsed = begin.elapsed().as_nanos();
    format!(
        "{}\t{}\t{sample}\t{}\t{elapsed}\t{}",
        out.visits().1,
        u8::from(out.stop_reason() == Some(StopReason::Solved)),
        csv(choices),
        csv(times)
    )
}

fn csv<I: IntoIterator>(xs: I) -> String
where
    I::Item: ToString,
{
    xs.into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn model_run(
    log: &mut String,
    x: &Input,
    b: u32,
    p: u8,
    name: &str,
    order: &mut Rng,
) -> Result<()> {
    let start = Instant::now();
    let (config, spec) = method::plan(name, b, x.seed);
    let model = if p == 0 { &x.model } else { &x.blended };
    let mut m = Measured::new(model.as_ref());
    let mut root = initial(x, &mut m)?;
    if let Prediction::Decision {
        actions, priors, ..
    } = &mut root
    {
        let mut pairs: Vec<_> = actions
            .iter()
            .copied()
            .zip(priors.iter().copied())
            .collect();
        Rng::new(!x.seed).shuffle(&mut pairs);
        for (k, (a, v)) in pairs.into_iter().enumerate() {
            actions[k] = a;
            priors[k] = v;
        }
    }
    let mut tree = ModelSearch::new(&root, config)?;
    tree.begin(spec)?;
    model::single_until(&mut tree, &mut m, 1, |s| s.visits().1 >= u64::from(b))?;
    let make = start.elapsed().as_nanos();
    assert_eq!(tree.in_flight(), 0);
    let report = observe(&tree.outcome(), 0, order);
    let start = Instant::now();
    drop(tree);
    drop(root);
    let release = start.elapsed().as_nanos();
    let c = m.counts();
    assert_eq!(c.initial_batches, c.initial_rows);
    assert_eq!(c.recurrent_batches, c.recurrent_rows);
    writeln!(
        log,
        "D\t{p}\t{b}\t{name}\t{}\t{}\t0\t0\t{report}\t{make}\t{release}",
        c.initial_rows, c.recurrent_rows
    )?;
    Ok(())
}

fn control(log: &mut String, task: &str, seed: u64) -> Result<()> {
    let start = Instant::now();
    let pool = tasks::draw(task, seed)?;
    let prep = start.elapsed().as_nanos();
    writeln!(
        log,
        "P\t{task}\t{seed}\t{}\t{}\t{prep}",
        pool.observations, pool.fit_ns
    )?;
    let mut order = Rng::new(!seed);
    for (x, label) in pool.inputs.iter().zip(&pool.labels) {
        let start = Instant::now();
        let mean: Vec<_> = x.q.iter().zip(&x.r).map(|(a, b)| (a + b) * 0.5).collect();
        let prior = top(&mean);
        drop(mean);
        let ns = start.elapsed().as_nanos();
        let start = Instant::now();
        let (single, i, r) = sweep(x)?;
        let sweep_ns = start.elapsed().as_nanos();
        writeln!(
            log,
            "R\t{}\t{}\t{prior}\t{single}\t{i}\t{r}\t{ns}\t{sweep_ns}\t{}\t{}\t{}",
            x.state,
            x.seed,
            csv(&x.q),
            csv(&x.r),
            csv(label)
        )?;
        let mut runs = Vec::new();
        for p in [0, 1] {
            for b in [32, 128] {
                for name in ["T16", "Q32"] {
                    runs.push((b, p, name));
                }
            }
        }
        order.shuffle(&mut runs);
        for (b, p, name) in runs {
            model_run(log, x, b, p, name, &mut order)?;
        }
    }
    Ok(())
}

mod board {
    use super::shared::othello::{Move, Othello, solver::Solver};
    use super::{Result, csv, method, observe};
    use arbolearn::{
        driver::{self, Evaluated, Evaluator, Uniform},
        game::{Game, ZeroSum},
        rng::Rng,
        search::Search,
    };
    use std::{fmt::Write as _, time::Instant};
    #[allow(dead_code, reason = "The original control records more audit fields.")]
    mod wrapper {
        use super::*;
        include!(env!("GAME"));
        pub(super) fn collect(log: &mut String, seeds: &[u64], solver: &mut Solver) -> Result<()> {
            let &[start, search, seed, shuffle] = seeds else {
                return Err("need game seeds".into());
            };
            let begin = Instant::now();
            let (board, path) = draw(EMPTY, start);
            let draw_ns = begin.elapsed().as_nanos();
            let mut report = String::new();
            let mut runs = Vec::new();
            for p in [0, 1] {
                runs.push((p, 0, "Z"));
                for b in [32, 128] {
                    for name in ["T16", "Q32", "F"] {
                        runs.push((p, b, name));
                    }
                    if let Some(alt) = match (p, b) {
                        (1, 32) if board.move_mask().count_ones() > 2 => Some("Q2"),
                        (1, 128) => Some("P4"),
                        (0, 128) => Some("U16"),
                        _ => None,
                    } {
                        runs.push((p, b, alt));
                    }
                }
            }
            let mut order = Rng::new(shuffle);
            order.shuffle(&mut runs);
            for (p, b, name) in runs {
                let begin = Instant::now();
                let mut leaves = Leaves {
                    seed,
                    informed: p == 1,
                    ..Leaves::default()
                };
                if matches!(name, "Z" | "F") {
                    let run = flat(board, &mut leaves, b, search);
                    let ns = begin.elapsed().as_nanos();
                    writeln!(
                        report,
                        "B\t{p}\t{b}\t{name}\t{}\t{}\t{}\t{ns}",
                        run.action, leaves.steps, leaves.extra
                    )?;
                    continue;
                }
                let (config, spec) = method::plan(name, b, search);
                let mut tree = Search::new(board, config);
                tree.begin(spec)?;
                driver::single_until(&mut tree, &mut leaves, 1, |s| s.visits().1 >= u64::from(b))?;
                let make = begin.elapsed().as_nanos();
                assert_eq!(tree.in_flight(), 0);
                let read = observe(&tree.outcome(), board.to_move, &mut order);
                let start = Instant::now();
                drop(tree);
                let release = start.elapsed().as_nanos();
                writeln!(
                    report,
                    "D\t{p}\t{b}\t{name}\t1\t{}\t{}\t{}\t{read}\t{make}\t{release}",
                    leaves.rows - 1,
                    leaves.steps,
                    leaves.extra
                )?;
            }
            let begin = Instant::now();
            let scores = solver.values(&board);
            let solve_ns = begin.elapsed().as_nanos();
            let values = csv(scores.iter().map(|(a, v)| format!("{a}:{v}")));
            writeln!(
                log,
                "W\t{start}\t{}\t{:x}\t{:x}\t{values}\t{draw_ns}\t{solve_ns}",
                csv(path),
                board.own,
                board.opp
            )?;
            log.push_str(&report);
            Ok(())
        }
    }
    pub(super) fn draw_and_play(
        log: &mut String,
        seeds: &[u64],
        solver: &mut Solver,
    ) -> Result<()> {
        wrapper::collect(log, seeds, solver)
    }
}

fn main() -> Result<()> {
    let mut output = BufWriter::new(io::stdout().lock());
    let mut solver = shared::othello::solver::Solver::default();
    let mut log = String::new();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (task, fields) = line.split_once(' ').ok_or("task fields")?;
        let seeds = fields
            .split_whitespace()
            .map(str::parse::<u64>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        log.clear();
        if task == "game" {
            board::draw_and_play(&mut log, &seeds, &mut solver)?;
        } else if let [seed] = &seeds[..] {
            control(&mut log, task, *seed)?;
        } else {
            return Err("bad task input".into());
        }
        output.write_all(log.as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(action: usize, visits: u64, value: f64, prior: f64) -> Row {
        Row {
            action,
            visits,
            value,
            prior,
        }
    }
    #[test]
    fn visits_then_values_or_prior() {
        let e = Evidence {
            candidates: 7,
            keep: false,
            tightened: 0,
            scale: 1.,
            rows: vec![
                row(0, 4, -1., 0.8),
                row(1, 4, 0.25, 0.1),
                row(2, 1, 1., 0.1),
            ],
        };
        assert_eq!([1, 2, 3, 4, 5].map(|k| e.best(k)), [0, 1, 0, 0, 2]);
    }

    #[test]
    fn tiny_values_with_equal_priors() {
        let e = Evidence {
            candidates: 3,
            keep: false,
            tightened: 0,
            scale: 1e-16,
            rows: vec![row(0, 1, 0., 0.5), row(1, 1, 1e-17, 0.5)],
        };
        assert_eq!(e.best(1), 1);
        assert_eq!(e.best(4), 1);
    }

    #[test]
    fn flat_prior_preserves_exact_order_and_ties() {
        let mut e = Evidence {
            candidates: 7,
            keep: false,
            tightened: 0,
            scale: 0.01,
            rows: vec![row(0, 8, 0., 1.), row(1, 8, 0., 1.), row(2, 9, -1., 1.)],
        };
        assert_eq!([1, 2, 3, 4, 5].map(|k| e.best(k)), [2, 2, 2, 0, 0]);
        e.rows[1].value = 1.;
        assert_eq!([1, 2, 3, 4, 5].map(|k| e.best(k)), [2, 2, 2, 1, 1]);
    }
}
