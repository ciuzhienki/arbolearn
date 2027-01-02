//! Two public finite games. The search receives only the transition table.
//! The exact solver runs after construction and reads neither priors nor estimates.

use crate::layout::Table;
use std::{array, time::Instant};

const SCALE: f64 = 32.0;

pub struct World {
    pub table: Table,
    pub roots: usize,
    /// Player-zero optimum after each forced first action, in row-major order.
    pub q: Vec<f64>,
    pub table_ns: u64,
    pub dp_ns: u64,
    pub dp_edges: usize,
    pub dp_bytes: usize,
}

pub fn build(width: usize, seed: u32) -> World {
    let start = Instant::now();
    let (mut table, roots) = match width {
        4 => tag(seed),
        32 => stations(seed),
        _ => panic!("expected width 4 (Tag) or 32 (Stations)"),
    };
    let end = table.edges / width - 1;
    table.row(end, 0, 0., &[(1, end as u32, 0.); 32][..width]);
    let table_ns = start.elapsed().as_nanos() as u64;
    let start = Instant::now();
    let (q, dp_edges, dp_bytes) = exact(&table, roots);
    let dp_ns = start.elapsed().as_nanos() as u64;
    World {
        table,
        roots,
        q,
        table_ns,
        dp_ns,
        dp_edges,
        dp_bytes,
    }
}

// SplitMix64 at a separate address for each task, seed and public tariff.
fn draw(seed: u32, width: u64, index: usize) -> i32 {
    let address = (u64::from(seed) << 32) | (width << 24) | index as u64;
    let mut z = address.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 60) as i32
}

// Local rewards and forecasts are in the mover's units until this conversion.
struct Move {
    child: usize,
    gain: i32,
    estimate: i32,
}

fn write<const W: usize>(table: &mut Table, state: usize, actor: u32, moves: [Move; W]) {
    let sign = if actor == 0 { 1. } else { -1. };
    let best = moves.iter().map(|m| m.estimate).max().unwrap();
    let row: [_; W] = array::from_fn(|a| {
        let chosen = &moves[a];
        let rank = moves
            .iter()
            .filter(|m| m.estimate > chosen.estimate)
            .count();
        let weight = if W == 4 {
            [6, 3, 2, 1][rank]
        } else {
            32 >> rank.min(5)
        };
        (
            weight,
            chosen.child as u32,
            sign * f64::from(chosen.gain) / SCALE,
        )
    });
    table.row(state, actor, sign * f64::from(best) / SCALE, &row);
}

fn neighbors(p: usize) -> [usize; 4] {
    let row = p / 7 * 7;
    [
        (p + 42) % 49,
        row + (p + 1) % 7,
        (p + 7) % 49,
        row + (p + 6) % 7,
    ]
}

fn tag(seed: u32) -> (Table, usize) {
    const ROOTS: usize = 49 * 48;
    const END: usize = 6 * ROOTS;
    let mut table = Table::new(END + 1, 4);
    let tiles: [_; 49] = array::from_fn(|i| draw(seed, 4, i) & 7);
    for s in 0..END {
        let t = s / ROOTS;
        let mover = (s % ROOTS) / 48;
        let other = s % 48 + usize::from(s % 48 >= mover);
        let row = neighbors(mover).map(|dest| {
            let capture = other == dest;
            let gain = tiles[dest] + if capture { 16 } else { 0 };
            if capture || t == 5 {
                return Move {
                    child: END,
                    gain,
                    estimate: gain,
                };
            }
            // Next row stores the other player first, then our new position.
            let child = (t + 1) * ROOTS + other * 48 + dest - usize::from(dest > other);
            let estimate = if neighbors(other).contains(&dest) {
                // The opponent can collect this tile again and take the bonus.
                -16
            } else if t % 2 == 0 {
                gain - 6 // one unmatched reply, typically worth six ticks
            } else {
                gain
            };
            Move {
                child,
                gain,
                estimate,
            }
        });
        write(&mut table, s, (t % 2) as u32, row);
    }
    (table, ROOTS)
}

fn distance(a: usize, b: usize) -> i32 {
    let x = (a % 8).abs_diff(b % 8);
    let y = (a / 8).abs_diff(b / 8);
    (x.min(8 - x) + y.min(4 - y)) as i32
}

fn stations(seed: u32) -> (Table, usize) {
    const ROOTS: usize = 32 * 32;
    const END: usize = 8 * ROOTS;
    let mut table = Table::new(END + 1, 32);
    let fares: [_; 8 * 32] = array::from_fn(|i| draw(seed, 32, i));
    for s in 0..END {
        let t = s / ROOTS;
        let previous = (s % ROOTS) / 32;
        let here = s % 32;
        let row: [_; 32] = array::from_fn(|a| {
            let revisit = (6 - 2 * distance(previous, a)).max(0);
            let stay = if a == here { 4 } else { 0 };
            let gain = fares[32 * t + a] - 8 - 2 * distance(here, a) - revisit - stay;
            let child = ((t + 1) * ROOTS + here * 32 + a).min(END);
            Move {
                child,
                gain,
                estimate: gain,
            }
        });
        write(&mut table, s, 0, row);
    }
    (table, ROOTS)
}

fn exact(table: &Table, roots: usize) -> (Vec<f64>, usize, usize) {
    let states = table.edges / table.width;
    let mut values = vec![0i32; states];
    let mut q = vec![0.; roots * table.width];
    let mut inspected = 0;
    for s in (0..states - 1).rev() {
        let maximize = table.table[2 * table.edges + s] == 0;
        let mut best = if maximize { i32::MIN } else { i32::MAX };
        for a in 0..table.width {
            let e = s * table.width + a;
            let child = table.table[e] as usize;
            assert!(child > s);
            let ticks = table.data[e] * SCALE;
            assert_eq!(ticks, f64::from(ticks as i32));
            let value = ticks as i32 + values[child];
            best = if maximize {
                best.max(value)
            } else {
                best.min(value)
            };
            if s < roots {
                q[e] = f64::from(value) / SCALE;
            }
            inspected += 1;
        }
        values[s] = best;
    }
    let bytes = values.capacity() * size_of::<i32>() + q.capacity() * size_of::<f64>();
    (q, inspected, bytes)
}
