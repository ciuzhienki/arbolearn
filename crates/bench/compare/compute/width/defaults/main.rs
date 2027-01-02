//! Full deterministic play grid against fresh exact endgame scores.

#[allow(dead_code, reason = "The shared module also exports viewer helpers.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
mod method;

use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, ZeroSum},
    rng::Rng,
    search::{Search, StopReason},
};
use shared::othello::{Move, Othello, solver::Solver};
use std::{
    fmt::Write as _,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CORNERS: u64 = 0x8100_0000_0000_0081;
const EMPTY: u32 = 11;

include!(env!("OTHELLO_DRAW"));

// Evaluate one reply mask per action. Count the extra copies and moves independently.
fn weight(mut state: Othello, action: Move) -> f32 {
    if action >= 64 {
        return 1.;
    }
    state.play(action);
    let replies = state.move_mask();
    let cost = replies.count_ones() + 3 * (replies & CORNERS).count_ones();
    let gain = if (CORNERS >> action) & 1 != 0 { 4. } else { 1. };
    gain / (1 + cost) as f32
}

#[derive(Default)]
struct Leaves {
    seed: u64,
    informed: bool,
    rows: u32,
    steps: u32,
    extra: u32,
    prior_ns: u128,
}

impl Leaves {
    fn menu(&mut self, state: &Othello) -> Evaluated<Move, ZeroSum> {
        let start = Instant::now();
        let mut row = Uniform::predict(state);
        if self.informed {
            for (&a, w) in row.actions.iter().zip(&mut row.priors) {
                *w = weight(*state, a);
                self.extra += u32::from(a < 64);
            }
        }
        self.rows += 1;
        self.prior_ns += start.elapsed().as_nanos();
        row
    }

    fn rollout(&mut self, mut state: Othello, number: u64) -> i32 {
        let key = state.key().unwrap();
        let stream = self.seed ^ number.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let low = Rng::new(stream ^ key as u64).next_u64();
        let mut rng = Rng::new(low ^ (key >> 64) as u64);
        while !state.is_over() {
            state.play(state.pick(rng.next_u64()));
            self.steps += 1;
        }
        state.result_for(0)
    }
}

impl Evaluator<Othello> for Leaves {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        assert_eq!(batch.len(), 1);
        let state = batch[0];
        let mut row = self.menu(state);
        row.value = ZeroSum(f64::from(self.rollout(*state, 0)));
        out.push(row);
    }
}

#[derive(Debug)]
struct Run {
    action: Move,
    mask: u64,
    visits: u64,
    solved: bool,
    audit_ns: u128,
}

fn flat(board: Othello, leaves: &mut Leaves, b: u32, seed: u64) -> Run {
    let root = leaves.menu(&board);
    let n = root.actions.len();
    assert!(b == 0 || b as usize >= n);
    let mut order = (0..n).collect::<Vec<_>>();
    Rng::new(seed ^ 0x0be5_d3f1_db76_4b08).shuffle(&mut order);
    let mut sums = vec![0; n];
    let mut mask = 0;
    let mut counts = vec![0; n];
    for i in 0..b as usize {
        let j = order[i % n];
        mask |= 1u64 << root.actions[j];
        let mut child = board;
        child.play(root.actions[j]);
        let value = leaves.rollout(child, (i / n) as u64);
        sums[j] += if board.to_move == 0 { value } else { -value };
        counts[j] += 1;
        leaves.rows += 1;
        leaves.steps += 1;
    }
    let mut best = order[0];
    for &j in &order[1..] {
        let gain = sums[j] * counts[best] - sums[best] * counts[j];
        if gain > 0 || (gain == 0 && root.priors[j] > root.priors[best]) {
            best = j;
        }
    }
    Run {
        action: root.actions[best],
        mask,
        visits: u64::from(b),
        solved: false,
        audit_ns: 0,
    }
}

fn play(board: Othello, seed: u64, b: u32, name: &str, leaves: &mut Leaves) -> Result<Run> {
    if matches!(name, "Z" | "F") {
        return Ok(flat(board, leaves, b, seed));
    }
    let (config, spec) = method::plan(name, b, seed);
    let mut tree = Search::new(board, config);
    tree.begin(spec)?;
    driver::single_until(&mut tree, leaves, 1, |s| s.visits().1 >= u64::from(b))?;
    let out = tree.outcome();
    let action = out.played_action().ok_or("no action")?;
    let audit = Instant::now();
    let (visits, added) = out.visits();
    let solved = match out.stop_reason() {
        Some(StopReason::Solved) if visits <= b.into() => true,
        Some(StopReason::Budget) if visits == b.into() => false,
        reason => return Err(format!("unexpected stop {reason:?}").into()),
    };
    assert_eq!(visits, added);
    assert_eq!(tree.in_flight(), 0);
    let mut mask = 0;
    for e in out.root_node().touched_edges() {
        if e.visits > 0 {
            mask |= 1 << e.action;
        }
    }
    let audit_ns = audit.elapsed().as_nanos();
    drop(tree);
    Ok(Run {
        action,
        mask,
        visits,
        solved,
        audit_ns,
    })
}

// A cap at or above the legal count is equivalent to the full 16-candidate control.
fn canonical(name: &str, n: u32, b: u32) -> String {
    assert!(name.is_ascii() && name.len() >= 2);
    let (prefix, width) = name.split_at(1);
    assert!("TRUVPQG".contains(prefix));
    assert!(matches!(width, "0" | "2" | "4" | "8" | "16" | "32" | "a"));
    let cap = match width {
        "a" if b == 32 => 8,
        "a" => 25,
        _ => width.parse::<u32>().unwrap(),
    };
    format!("{prefix}{}", if cap < n { cap } else { 16 })
}

fn deck(n: u32, seed: u64, choices: &[&str]) -> Vec<(u8, u32, String)> {
    let mut trials = Vec::new();
    assert!(choices.is_empty() || choices.len() == 4);
    let mut saved = choices.iter();
    for prior in [0, 1] {
        if choices.is_empty() {
            trials.push((prior, 0, "Z".to_owned()));
        }
        for b in [32, 128] {
            let subset = saved.next().map(|s| {
                s.split(',')
                    .map(|name| canonical(name, n, b))
                    .collect::<Vec<_>>()
            });
            if let Some(labels) = &subset {
                assert!(labels.iter().any(|m| m == "T16"));
            }
            trials.push((prior, b, "F".to_owned()));
            for rule in ['T', 'R', 'U', 'V', 'P', 'Q', 'G'] {
                for k in [16, 0, 2, 4, 8] {
                    if k == 16 || k < n {
                        let name = format!("{rule}{k}");
                        if subset.as_ref().is_none_or(|m| m.contains(&name)) {
                            trials.push((prior, b, name));
                        }
                    }
                }
            }
            if let Some(labels) = subset {
                assert!(
                    labels
                        .iter()
                        .all(|m| trials.contains(&(prior, b, m.clone())))
                );
            }
        }
    }
    Rng::new(seed).shuffle(&mut trials);
    trials
}

fn collect(line: &str, writer: &mut impl Write, solver: &mut Solver) -> Result<()> {
    let mut fields = line.split_whitespace();
    let seeds = fields
        .by_ref()
        .take(4)
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let &[start, seed, leaf, order] = seeds.as_slice() else {
        return Err("expected four seeds".into());
    };
    let begin = Instant::now();
    let (board, path) = draw(EMPTY, start);
    let draw_ns = begin.elapsed().as_nanos();
    let mut log = String::new();
    for (prior, b, name) in deck(
        board.move_mask().count_ones(),
        order,
        &fields.collect::<Vec<_>>(),
    ) {
        let begin = Instant::now();
        let mut leaves = Leaves {
            seed: leaf,
            informed: prior == 1,
            ..Leaves::default()
        };
        let run = play(board, seed, b, &name, &mut leaves)?;
        let elapsed = begin.elapsed().as_nanos() - run.audit_ns;
        writeln!(
            log,
            "D\t{prior}\t{b}\t{name}\t{}\t{:x}\t{}\t{}\t{}\t{}\t{}\t{}\t{elapsed}",
            run.action,
            run.mask,
            run.visits,
            u8::from(run.solved),
            leaves.rows,
            leaves.steps,
            leaves.extra,
            leaves.prior_ns
        )?;
    }
    let begin = Instant::now();
    let scores = solver.values(&board);
    let score_ns = begin.elapsed().as_nanos();
    let path = path.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let values = scores
        .iter()
        .map(|(a, v)| format!("{a}:{v}"))
        .collect::<Vec<_>>()
        .join(",");
    writeln!(
        writer,
        "W\t{start}\t{path}\t{:x}\t{:x}\t{values}\t{draw_ns}\t{score_ns}",
        board.own, board.opp
    )?;
    write!(writer, "{log}")?;
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    let mut solver = Solver::default();
    for line in io::stdin().lock().lines() {
        collect(&line?, &mut out, &mut solver)?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actual_root_caps_share_the_same_choices() {
        let (board, _) = draw(EMPTY, 9);
        for prior in [false, true] {
            for b in [32, 128] {
                for rule in ['T', 'R', 'U', 'V', 'P', 'Q', 'G'] {
                    let mut decision = None;
                    for k in ["16", "32", "a"] {
                        let name = format!("{rule}{k}");
                        assert_eq!(
                            canonical(&name, board.move_mask().count_ones(), b),
                            format!("{rule}16")
                        );
                        let mut leaves = Leaves {
                            seed: 7,
                            informed: prior,
                            ..Leaves::default()
                        };
                        let x = play(board, 19, b, &name, &mut leaves).unwrap();
                        let result = (
                            x.action,
                            x.mask,
                            x.visits,
                            x.solved,
                            leaves.rows,
                            leaves.steps,
                            leaves.extra,
                        );
                        assert_eq!(*decision.get_or_insert(result), result);
                    }
                }
            }
        }
    }

    #[test]
    fn subset_preserves_effective_work() {
        let small = deck(7, 12, &["T16,Ta", "T16,T8", "T16,R4", "T16,P0"]);
        assert_eq!(small.len(), 10);
        assert_eq!(deck(10, 13, &["T16,Ta"; 4]).len(), 10);
        assert_eq!(deck(10, 14, &[]).len(), 146);
        assert_eq!(deck(2, 15, &[]).len(), 62);
    }

    #[test]
    fn adaptive_caps_include_large_menus() {
        let mut counts = [false; 3];
        for seed in 1..4096 {
            let (board, _) = draw(EMPTY, seed);
            let n = board.move_mask().count_ones() as usize;
            if n < 9 || counts[n - 9] {
                continue;
            }
            counts[n - 9] = true;
            for b in [32, 128] {
                for prior in [false, true] {
                    let mut result = None;
                    for name in ["Ta", if b == 32 { "T8" } else { "T16" }] {
                        let mut leaves = Leaves {
                            seed: 79,
                            informed: prior,
                            ..Leaves::default()
                        };
                        let play = play(board, 7, b, name, &mut leaves).unwrap();
                        let answer = (
                            play.action,
                            play.mask,
                            play.visits,
                            leaves.rows,
                            leaves.extra,
                        );
                        assert_eq!(*result.get_or_insert(answer), answer);
                    }
                }
            }
            if counts.iter().all(|x| *x) {
                break;
            }
        }
        assert_eq!(counts, [true; 3]);
    }

    #[test]
    #[should_panic]
    fn unknown_schedule_cannot_disappear() {
        let _ = deck(9, 3, &["T16,T5"; 4]);
    }

    #[test]
    #[should_panic]
    fn baseline_is_mandatory() {
        let _ = deck(9, 3, &["R16"; 4]);
    }
}
