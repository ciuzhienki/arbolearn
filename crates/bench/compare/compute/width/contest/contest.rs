//! Compare a tree and root-only allocation against two continuation laws.

#[allow(dead_code, reason = "Other consumers need the full comparison module.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
pub use arbolearn::game;
mod allocate;
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "Only the unit check calls the Hex solver.")
)]
#[path = "../schedule/hex.rs"]
mod hex;
#[path = "../defaults/method.rs"]
mod method;

use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, Utility, ZeroSum},
    rng::Rng,
    search::{Search, StopReason},
};
use hex::Hex;
use shared::othello::{Move, Othello};
use std::{
    collections::HashMap,
    fmt::Write as _,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};
include!(env!("SHARED"));

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const UNIT: i64 = 2 * 6 * 12 * 60 * 60 * 420 * 840;
type Scores = (i8, i64);
trait Board: Game<Action = u8, Utility = ZeroSum> + Copy {}
impl<T: Game<Action = u8, Utility = ZeroSum> + Copy> Board for T {}

fn oracle<G: Board>(game: G, memo: &mut HashMap<u128, Scores>) -> Scores {
    if let Some(result) = game.outcome() {
        let v = result.of(game.to_move()) as i8;
        return (v, i64::from(v) * UNIT);
    }
    let key = game.key().unwrap();
    if let Some(&score) = memo.get(&key) {
        return score;
    }
    let mut legal = Vec::new();
    game.legal_actions(&mut legal);
    let n = legal.len() as i64;
    let mut sum = 0;
    let mut best = -1;
    for a in legal {
        let mut child = game;
        child.play(a);
        let (value, mean) = oracle(child, memo);
        assert_eq!(mean % n, 0, "inexact uniform transition");
        best = best.max(-value);
        sum -= mean / n;
    }
    let scores = (best, sum);
    memo.insert(key, scores);
    scores
}

fn uniform(rng: &mut Rng, size: usize) -> usize {
    let n = size as u64;
    let threshold = n.wrapping_neg() % n;
    loop {
        let w = rng.next_u64();
        if w >= threshold {
            return (w % n) as usize;
        }
    }
}

fn pull<G: Board>(mut game: G, action: u8, seed: u64, legal: &mut Vec<u8>) -> (i32, u32) {
    let mut rng = Rng::new(seed);
    let mover = game.to_move();
    game.play(action);
    let mut moves = 1;
    loop {
        if let Some(result) = game.outcome() {
            return (result.of(mover) as i32, moves);
        }
        legal.clear();
        game.legal_actions(legal);
        game.play(legal[uniform(&mut rng, legal.len())]);
        moves += 1;
    }
}

struct Trial {
    search: u64,
    leaf: u64,
    tape: u64,
    ties: u64,
}

impl Trial {
    fn permute(&self, moves: &mut [u8]) {
        let mut rng = Rng::new(self.ties);
        for n in (2..=moves.len()).rev() {
            moves.swap(n - 1, uniform(&mut rng, n));
        }
    }

    fn play<G: Board>(&self, game: G, name: &str, budget: u32, log: &mut String) -> Result<()>
    where
        Leaves: Evaluator<G>,
    {
        let start = Instant::now();
        if name == "T16" {
            let (config, spec) = method::plan(name, budget, self.search);
            let mut tree = Search::new(game, config);
            tree.begin(spec)?;
            let mut leaves = Leaves {
                seed: self.leaf,
                ..Leaves::default()
            };
            driver::single_until(&mut tree, &mut leaves, 1, |_| false)?;
            let out = tree.outcome();
            let action = out.played_action().ok_or("no tree move")?;
            let ns = start.elapsed().as_nanos();
            let (visits, added) = out.visits();
            assert_eq!(visits, added);
            assert_eq!(tree.in_flight(), 0);
            let status = match out.stop_reason() {
                Some(StopReason::Solved) if visits <= budget.into() => "S",
                Some(StopReason::Budget) if visits == budget.into() => "B",
                _ => return Err("tree did not stop at proof or budget".into()),
            };
            writeln!(
                log,
                "D\t{budget}\t{name}\t{action}\t{visits}\t{}\t{}\t{ns}\t{status}\t-",
                leaves.rows, leaves.plies
            )?;
            return Ok(());
        }
        let mut actions = Vec::new();
        game.legal_actions(&mut actions);
        if name == "Zero" {
            let action = actions[0];
            let ns = start.elapsed().as_nanos();
            writeln!(log, "D\t{budget}\tZero\t{action}\t0\t0\t0\t{ns}\tZ\t-")?;
            return Ok(());
        }
        self.permute(&mut actions);
        let mut legal = Vec::new();
        let mut trace = allocate::Trace::default();
        let chosen = trace.run(name, budget, actions.len(), |i, turn| {
            let act = actions[i];
            let seed = self.tape | (u64::from(act) << 8) | u64::from(turn);
            pull(game, act, seed, &mut legal)
        });
        let action = actions[chosen];
        let ns = start.elapsed().as_nanos();
        let tape = trace.samples[..actions.len()]
            .iter()
            .map(|v| std::str::from_utf8(v).unwrap())
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            log,
            "D\t{budget}\t{name}\t{action}\t{budget}\t0\t{}\t{ns}\tF\t{tape}",
            trace.plies
        )?;
        Ok(())
    }
}

fn collect<G: Board>(
    game: G,
    masks: (u64, u64),
    moves: Vec<u8>,
    job: &str,
    draw_ns: u128,
    out: &mut impl Write,
) -> Result<()>
where
    Leaves: Evaluator<G>,
{
    let (us, them) = masks;
    let fields: Vec<_> = job.split('\t').collect();
    if fields.len() == 2 {
        writeln!(out, "{} {us:x} {them:x}", fields[0])?;
        return Ok(());
    }
    let &[_, _, search, leaf, tape, ties, order] = fields.as_slice() else {
        return Err("job format".into());
    };
    let trial = Trial {
        search: search.parse()?,
        leaf: leaf.parse()?,
        tape: tape.parse()?,
        ties: ties.parse()?,
    };
    assert_eq!(trial.tape & 65535, 0);
    let mut log = String::new();
    for method in order.split(',') {
        let (name, budget) = method.split_once(':').ok_or("selector")?;
        trial.play(game, name, budget.parse()?, &mut log)?;
    }
    let timer = Instant::now();
    let mut legal = Vec::new();
    game.legal_actions(&mut legal);
    let mut memo = HashMap::new();
    trial.permute(&mut legal);
    let mut labels = Vec::new();
    for a in legal {
        let mut child = game;
        child.play(a);
        let (v, mean) = oracle(child, &mut memo);
        labels.push((a, -v, -mean));
    }
    let solve_ns = timer.elapsed().as_nanos();
    let values = labels
        .iter()
        .map(|(a, v, m)| format!("{a}:{v}:{m}"))
        .collect::<Vec<_>>()
        .join(",");
    let path = moves
        .iter()
        .map(u8::to_string)
        .collect::<Vec<_>>()
        .join(",");
    write!(
        out,
        "R\t{job}\t{path}\t{us:x}\t{them:x}\t{draw_ns}\t{solve_ns}\t{values}\n{log}"
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let job = line?;
        let mut fields = job.split('\t');
        let name = fields.next().ok_or("game")?;
        let seed = fields.next().ok_or("seed")?.parse()?;
        let start = Instant::now();
        match name {
            "9" => {
                let (g, path) = draw(9, seed);
                collect(
                    g,
                    (g.own, g.opp),
                    path,
                    &job,
                    start.elapsed().as_nanos(),
                    &mut out,
                )?;
            }
            "hex" => {
                let (g, path) = hex::draw(seed);
                collect(
                    g,
                    hex::masks(&g),
                    path,
                    &job,
                    start.elapsed().as_nanos(),
                    &mut out,
                )?;
            }
            _ => return Err("unknown game".into()),
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared::othello::solver::Solver;

    fn check<G: Board>(board: G, truth: Vec<(u8, i32)>) {
        let mut memo = HashMap::new();
        let mut legal = Vec::new();
        board.legal_actions(&mut legal);
        assert_eq!(truth.len(), legal.len());
        for (&a, (b, value)) in legal.iter().zip(truth) {
            let mut child = board;
            child.play(a);
            let (v, mean) = oracle(child, &mut memo);
            assert_eq!(a, b);
            assert_eq!(-i32::from(v), value);
            assert!(mean.abs() <= UNIT);
            let (score, n) = pull(board, a, 91, &mut Vec::new());
            assert!((1..=20).contains(&n));
            if mean.abs() == UNIT {
                assert_eq!(i64::from(score), -mean.signum());
            }
        }
    }

    #[test]
    fn exact_labels_have_the_root_sign_and_integral_means() {
        let o = draw(9, 1).0;
        check(o, Solver::default().values(&o));
        let h = hex::draw(1).0;
        check(h, hex::values(&h));
    }
}
