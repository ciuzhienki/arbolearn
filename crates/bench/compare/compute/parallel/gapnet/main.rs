//! Compare shared vector forecasts and exact compact solvers, without a prepared table.
mod fit;
#[path = "../neural/model.rs"]
pub mod model;

use fit::Net;
use model::{Board, Model};
use std::{
    array,
    io::{self, Write},
    path::Path,
    time::Instant,
};

const WIDTH: usize = 32;
type Row = [f64; WIDTH];

fn local(board: &Board, p: usize, h: usize) -> i32 {
    (0..WIDTH).map(|a| board.gain(1, p, h, a)).max().unwrap()
}

// Iterate in reverse time using only the next layer of values.
fn expand(board: &Board, mut collect: impl FnMut(usize, i32, i32, &[i32; WIDTH])) {
    let mut next = [0; 1024];
    for t in (0..8).rev() {
        let mut current = [0; 1024];
        for (r, v) in current.iter_mut().enumerate() {
            let h = r % WIDTH;
            let (mut l, mut best) = (i32::MIN, i32::MIN);
            let q = array::from_fn(|a| {
                let reward = board.gain(t, r / 32, h, a);
                let total = reward + next[h * WIDTH + a];
                l = l.max(reward);
                best = best.max(total);
                total
            });
            *v = best;
            collect(1024 * t + r, l, best, &q);
        }
        next = current;
    }
}

fn full(board: &Board, roots: &[usize]) -> Vec<Row> {
    let mut positions = [usize::MAX; 1024];
    for (i, &r) in roots.iter().enumerate() {
        positions[r] = i;
    }
    let mut result = vec![[0.; WIDTH]; roots.len()];
    expand(board, |s, _, _, q| {
        if s < 1024 && positions[s] != usize::MAX {
            result[positions[s]] = q.map(f64::from);
        }
    });
    result
}

fn penalty(p: usize, a: usize) -> i32 {
    let x = (p % 8).abs_diff(a % 8);
    let y = (p / 8).abs_diff(a / 8);
    (6 - 2 * (x.min(8 - x) + y.min(4 - y)) as i32).max(0)
}

fn lazy(board: &Board, needed: &[bool; WIDTH]) -> ([i32; 1024], usize) {
    let mut inspected = 0;
    let mut next = [0; 1024];
    for t in (1..8).rev() {
        let mut current = [0; 1024];
        for h in 0..WIDTH {
            // Flipping bit two places the previous station four columns away,
            // so the revisit penalty is zero. Sorting negative bounds puts the
            // largest upper bound first, then the lowest destination index.
            let mut order: [_; WIDTH] = array::from_fn(|a| {
                let upper = board.gain(t, a ^ 4, h, a) + next[h * WIDTH + a];
                (-upper, a)
            });
            order.sort_unstable();
            for p in 0..WIDTH {
                if t == 1 && !needed[p] {
                    continue;
                }
                let mut best = i32::MIN;
                for &(negative, a) in &order {
                    if -negative <= best {
                        break;
                    }
                    inspected += 1;
                    best = best.max(-negative - penalty(p, a));
                }
                current[p * WIDTH + h] = best;
            }
        }
        next = current;
    }
    (next, inspected)
}

struct Models {
    old: Model,
    raw: Net,
    pair: Net,
}

fn choose(row: &Row) -> usize {
    (1..WIDTH).fold(0, |i, j| if row[j] > row[i] { j } else { i })
}

// Relax only revisit penalties from turn two. Turn one still uses the true history.
fn relaxed(board: &Board, needed: &[bool; WIDTH], cache: &mut [Row; WIDTH]) {
    let mut next = [0; WIDTH];
    for t in (2..8).rev() {
        next = array::from_fn(|h| {
            (0..WIDTH)
                .map(|a| board.gain(t, a ^ 4, h, a) + next[a])
                .max()
                .unwrap()
        });
    }
    for h in 0..WIDTH {
        if needed[h] {
            cache[h] = array::from_fn(|a| {
                f64::from(
                    (0..WIDTH)
                        .map(|b| board.gain(1, h, a, b) + next[b])
                        .max()
                        .unwrap(),
                )
            });
        }
    }
}

fn serve(nets: &Models, seed: u32, roots: &[usize], method: usize) -> (Vec<Row>, usize) {
    let board = Board::new(seed);
    if method == 5 {
        return (full(&board, roots), 0);
    }
    if method == 0 {
        return (
            roots
                .iter()
                .map(|&r| array::from_fn(|a| f64::from(board.gain(0, r / 32, r % 32, a))))
                .collect(),
            0,
        );
    }
    let mut needed = [false; WIDTH];
    for &r in roots {
        needed[r % WIDTH] = true;
    }
    let mut cache = [[0.; WIDTH]; WIDTH];
    let mut inspected = 0;
    if method == 6 {
        let (best, count) = lazy(&board, &needed);
        inspected = count;
        for h in 0..WIDTH {
            if needed[h] {
                cache[h] = array::from_fn(|a| f64::from(best[h * WIDTH + a]));
            }
        }
    } else if method == 7 {
        relaxed(&board, &needed, &mut cache);
    } else {
        for h in 0..WIDTH {
            if needed[h] {
                cache[h] = match method {
                    1 => array::from_fn(|a| f64::from(local(&board, h, a))),
                    2 => array::from_fn(|a| {
                        32. * f64::from(model::predict(&nets.old, &board.row(1024 + 32 * h + a)))
                    }),
                    3 => nets.raw.continuation(&board, h),
                    4 => nets.pair.continuation(&board, h),
                    _ => unreachable!(),
                };
            }
        }
    }
    let rows = roots
        .iter()
        .map(|&r| {
            let h = r % WIDTH;
            array::from_fn(|a| f64::from(board.gain(0, r / 32, h, a)) + cache[h][a])
        })
        .collect();
    (rows, inspected)
}

fn panel(nets: &Models, line: &str, out: &mut impl Write) {
    let words: Vec<u32> = line
        .split_ascii_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    assert_eq!(words.len(), 49);
    let seed = words[0];
    let roots: Vec<_> = words[1..33].iter().map(|&r| r as usize).collect();
    let mut order = words[33..].to_vec();
    order.sort_unstable();
    assert!(order.into_iter().eq(0..16));
    let mut clocks = Vec::with_capacity(16);
    let mut observations = Vec::with_capacity(16);
    for &job in &words[33..] {
        let n = if job < 8 { 1 } else { 32 };
        let k = job as usize % 8;
        let start = Instant::now();
        let (scores, inspected) = serve(nets, seed, &roots[..n], k);
        let actions: Vec<_> = scores.iter().map(choose).collect();
        clocks.push(start.elapsed().as_nanos());
        observations.push((job, scores, actions, inspected));
    }
    eprint!("{seed}");
    for ns in clocks {
        eprint!(" {ns}");
    }
    eprintln!();
    writeln!(out, "{line}").unwrap();
    for (job, scores, actions, inspected) in observations {
        writeln!(out, "{job} {inspected}").unwrap();
        for (q, a) in scores.into_iter().zip(actions) {
            write!(out, "{a}").unwrap();
            for v in q {
                assert!(v.is_finite());
                write!(out, " {v}").unwrap();
            }
            writeln!(out).unwrap();
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let folder = Path::new(&args[0]);
    let mut out = io::BufWriter::new(io::stdout().lock());
    fit::fit(folder, &mut out);
    let start = Instant::now();
    let old = Model::read(Path::new(&args[1])).unwrap();
    let n = start.elapsed().as_nanos();
    let start = Instant::now();
    let raw = Net::read(&folder.join("M.f32"));
    let m = start.elapsed().as_nanos();
    let start = Instant::now();
    let pair = Net::read(&folder.join("G.f32"));
    eprintln!("load {n} {m} {}", start.elapsed().as_nanos());
    let models = Models { old, raw, pair };
    for line in io::stdin().lines() {
        panel(&models, &line.unwrap(), &mut out);
    }
}
