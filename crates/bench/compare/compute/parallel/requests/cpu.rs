//! CPU decisions on public maps. Request generation never runs a solver.

use crate::{
    C,
    layout::{Buffer, Table},
    world,
};
use arbolearn::rng::Rng;
use std::array;

fn shape(width: usize) -> (usize, usize) {
    match width {
        4 => (49 * 48, 6 * 49 * 48 + 1),
        32 => (1024, 8 * 1024 + 1),
        _ => panic!("unknown game"),
    }
}

pub fn generate(width: usize, seed: u32) -> Table {
    let (mut t, roots) = match width {
        4 => world::tag(seed),
        32 => world::stations(seed),
        _ => panic!("unknown game"),
    };
    let states = t.edges / width;
    assert_eq!(shape(width), (roots, states));
    let end = states - 1;
    t.row(end, 0, 0., &[(1, end as u32, 0.); 32][..width]);
    t
}

pub fn request(width: usize, n: usize, seed: u32, group: usize) -> Vec<(u32, u32)> {
    let (roots, _) = shape(width);
    assert!((1..=roots).contains(&n));
    let high = 0xa032_18b3_u32
        .checked_add(group.try_into().unwrap())
        .unwrap();
    let mut rng = Rng::new((u64::from(high) << 32) | u64::from(seed));
    let mut ids: Vec<_> = (0..roots as u32).collect();
    (0..n)
        .map(|_| {
            let index = rng.index(ids.len()).unwrap();
            (ids.swap_remove(index), rng.next_u64() as u32)
        })
        .collect()
}

fn first<T: PartialOrd>(width: usize, mut score: impl FnMut(usize) -> T) -> u32 {
    let mut best = score(0);
    let mut action = 0;
    for a in 1..width {
        let x = score(a);
        if x > best {
            best = x;
            action = a as u32;
        }
    }
    action
}

pub fn choose(actions: &[u32], starts: &[(u32, u32)]) -> Vec<u32> {
    starts.iter().map(|&(s, _)| actions[s as usize]).collect()
}

fn estimate(t: &Table, e: usize) -> f64 {
    t.data[e] + t.data[t.edges + t.table[e] as usize]
}

pub fn one(t: &Table, starts: &[(u32, u32)]) -> Vec<u32> {
    starts
        .iter()
        .map(|&(s, _)| first(t.width, |a| estimate(t, s as usize * t.width + a)))
        .collect()
}

// Public rewards are integer ticks divided by 32. Root rows always maximize.
fn backward(t: &Table, mut observe: impl FnMut(usize, i32)) -> Vec<u32> {
    let (roots, states) = shape(t.width);
    let mut values = vec![0; states];
    for s in (roots..states - 1).rev() {
        let upper = t.table[2 * t.edges + s] == 0;
        let mut best = if upper { i32::MIN } else { i32::MAX };
        for e in s * t.width..(s + 1) * t.width {
            let x = (32. * t.data[e]) as i32 + values[t.table[e] as usize];
            best = if upper { best.max(x) } else { best.min(x) };
        }
        values[s] = best;
    }
    (0..roots)
        .map(|s| {
            first(t.width, |a| {
                let e = s * t.width + a;
                let x = (32. * t.data[e]) as i32 + values[t.table[e] as usize];
                observe(e, x);
                x
            })
        })
        .collect()
}

pub fn exact(t: &Table) -> Vec<u32> {
    backward(t, |_, _| {})
}

fn penalty(previous: usize, action: usize) -> i32 {
    (6 - 2 * world::distance(previous, action)).max(0)
}

fn local(fare: i32, here: usize, action: usize) -> i32 {
    fare - 8 - 2 * world::distance(here, action) - 4 * i32::from(here == action)
}

// Removing the revisit charge gives an upper bound for every previous station.
// Only scalar continuation values enter the root comparison, so ties below it can stop.
fn fares(
    seed: u32,
    needed: &[bool; 32],
    roots: impl Iterator<Item = usize>,
    mut observe: impl FnMut(usize, i32),
) -> Vec<u32> {
    let prices: [i32; 256] = array::from_fn(|i| world::draw(seed, 32, i));
    let mut next = [0; 1024];
    for t in (1..8).rev() {
        let mut current = [0; 1024];
        for h in 0..32 {
            let mut order: [_; 32] = array::from_fn(|a| {
                let upper = local(prices[32 * t + a], h, a) + next[32 * h + a];
                (-upper, a)
            });
            order.sort_unstable();
            for previous in 0..32 {
                if t == 1 && !needed[previous] {
                    continue;
                }
                let mut best = i32::MIN;
                for &(negative, a) in &order {
                    if -negative <= best {
                        break;
                    }
                    best = best.max(-negative - penalty(previous, a));
                }
                current[32 * previous + h] = best;
            }
        }
        next = current;
    }
    roots
        .map(|s| {
            let h = s % 32;
            first(32, |a| {
                let x = local(prices[a], h, a) - penalty(s / 32, a) + next[32 * h + a];
                observe(s * 32 + a, x);
                x
            })
        })
        .collect()
}

pub fn lazy(seed: u32) -> Vec<u32> {
    fares(seed, &[true; 32], 0..1024, |_, _| {})
}

pub fn subset(seed: u32, starts: &[(u32, u32)]) -> Vec<u32> {
    let mut needed = [false; 32];
    for &(s, _) in starts {
        assert!(s < 1024);
        needed[s as usize % 32] = true;
    }
    fares(
        seed,
        &needed,
        starts.iter().map(|x| x.0 as usize),
        |_, _| {},
    )
}

pub fn solve(t: &Table, starts: &[(u32, u32)], budget: usize) -> Buffer {
    let mut b = Buffer::new(t.width, budget, starts);
    b.cpu(t, C);
    b
}

fn actions(b: &Buffer, width: usize) -> Vec<u32> {
    (0..b.lanes)
        .map(|i| first(width, |a| b.policies[b.lanes * a + i]))
        .collect()
}

pub fn k(t: &Table, starts: &[(u32, u32)], budget: usize) -> Vec<u32> {
    actions(&solve(t, starts, budget), t.width)
}

pub struct Tree(Buffer);

impl Tree {
    pub fn new(width: usize, n: usize, budget: usize) -> Self {
        Self(Buffer::new(width, budget, &vec![(0, 0); n]))
    }

    pub fn run(&mut self, t: &Table, starts: &[(u32, u32)]) -> Vec<u32> {
        let b = &mut self.0;
        assert_eq!(starts.len(), b.lanes);
        let (roots, keys) = b.roots.split_at_mut(b.lanes);
        for (i, &(root, key)) in starts.iter().enumerate() {
            roots[i] = root;
            keys[i] = key;
        }
        b.cpu(t, C);
        actions(b, t.width)
    }
}

// Explicit array payloads exclude allocator overhead, input requests, and returned batches.

pub fn table_bytes(width: usize) -> usize {
    shape(width).1 * (16 * width + 12)
}

pub fn exact_bytes(width: usize) -> usize {
    let (roots, states) = shape(width);
    4 * (states + roots)
}

pub fn lazy_bytes() -> usize {
    4 * (2 * 1024 + 256) + 32 + 32 * size_of::<(i32, usize)>()
}

pub fn k_bytes(width: usize, budget: usize, n: usize) -> usize {
    n * (8 + 36 * (budget + 1) + 8 * (width + 1))
}

#[cfg(test)]
#[path = "cpu_test.rs"]
mod tests;
