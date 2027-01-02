//! Direct policies, limited lookahead, and exact scoring.
use crate::tasks::{Case, N, State, Work, distance};
use std::{cmp::Reverse, collections::HashMap};

pub fn single(c: &Case, prior: bool, rich: bool, name: &str, budget: u32, work: &mut Work) -> u8 {
    match name {
        "Z" | "I" => {
            work.rows += 1;
            if prior || name == "I" {
                c.order(c.start, true, work)[0]
            } else {
                c.actions(c.start)[0]
            }
        }
        "A" => {
            work.rows += 1;
            let mut best = (i32::MIN, 0);
            let order = if prior {
                let mut list = c.order(c.start, true, work);
                list[4..].sort_unstable();
                list
            } else {
                c.actions(c.start)
            };
            for a in order {
                let (s, r) = c.step(c.start, a);
                work.steps += 1;
                work.rows += 1;
                let q = r + c.forecast(s, rich, work, None);
                if q > best.0 {
                    best = (q, a);
                }
            }
            best.1
        }
        "B1" | "B4" => beam(c, rich, if name == "B1" { 1 } else { 4 }, budget, work),
        "AB" => deepen(c, rich, budget, work),
        _ => panic!("unknown control"),
    }
}

fn beam(c: &Case, rich: bool, width: usize, budget: u32, work: &mut Work) -> u8 {
    let mut layer = vec![(0, 0, 0, c.start)];
    let mut best = (i32::MIN, 0);
    for depth in 0..N {
        let mut next = Vec::new();
        for (_, cost, first, state) in layer {
            for a in c.order(state, true, work) {
                let first = if depth == 0 { a } else { first };
                let (child, r) = c.step(state, a);
                work.steps += 1;
                work.rows += 1;
                let q = cost + r + c.forecast(child, rich, work, None);
                if q > best.0 {
                    best = (q, first);
                }
                next.push((q, cost + r, first, child));
                if work.steps == budget {
                    return best.1;
                }
            }
        }
        next.sort_by_key(|x| Reverse(x.0));
        next.truncate(width);
        layer = next;
    }
    best.1
}

struct Deepen<'a> {
    c: &'a Case,
    rich: bool,
    budget: u32,
    work: &'a mut Work,
}

impl Deepen<'_> {
    fn value(&mut self, s: State, depth: u8, mut lo: i32, mut hi: i32) -> Option<(i32, u8)> {
        if depth == 0 || self.c.end(s).is_some() {
            self.work.rows += 1;
            return Some((self.c.forecast(s, self.rich, self.work, None), 0));
        }
        let sign = 1 - 2 * i32::from(self.c.actor(s));
        let mut best = (-2 * sign, 0);
        for a in self.c.order(s, true, self.work) {
            if self.work.steps == self.budget {
                return None;
            }
            self.work.steps += 1;
            let score = self.value(self.c.step(s, a).0, depth - 1, lo, hi)?.0;
            if sign * score > sign * best.0 {
                best = (score, a);
            }
            if sign == 1 {
                lo = lo.max(score);
            } else {
                hi = hi.min(score);
            }
            if lo >= hi {
                break;
            }
        }
        Some(best)
    }
}

fn deepen(c: &Case, rich: bool, budget: u32, work: &mut Work) -> u8 {
    let mut job = Deepen {
        c,
        rich,
        budget,
        work,
    };
    let mut choice = None;
    for depth in 1..=16 {
        let Some((_, a)) = job.value(c.start, depth, -2, 2) else {
            break;
        };
        choice = Some(a);
    }
    choice.unwrap()
}

fn solve(c: &Case, s: State, memo: &mut HashMap<State, i32>) -> i32 {
    if let Some(y) = c.end(s) {
        return y;
    }
    if let Some(&y) = memo.get(&s) {
        return y;
    }
    let sign = 1 - 2 * i32::from(c.actor(s));
    let mut best = -1;
    for a in c.order(s, true, &mut Work::default()) {
        best = best.max(sign * solve(c, c.step(s, a).0, memo));
        if best == 1 {
            break;
        }
    }
    memo.insert(s, sign * best);
    sign * best
}

pub fn labels(c: &Case) -> Vec<(u8, i32)> {
    let Some(p) = &c.route else {
        let mut memo = HashMap::new();
        return c
            .actions(c.start)
            .into_iter()
            .map(|a| (a, solve(c, c.step(c.start, a).0, &mut memo)))
            .collect();
    };
    let full = (1usize << N) - 1;
    let mut table = vec![[0; N]; full + 1];
    for mask in 1..full {
        let waiting: i32 = (0..N)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| p[i].2)
            .sum();
        for i in 0..N {
            if mask & (1 << i) != 0 {
                continue;
            }
            let mut bits = mask;
            let mut min = i32::MAX;
            while bits != 0 {
                let j = bits.trailing_zeros() as usize;
                min = min.min(waiting * distance(p[i], p[j]) + table[mask ^ (1 << j)][j]);
                bits &= bits - 1;
            }
            table[mask][i] = min;
        }
    }
    (0..N as u8)
        .map(|a| {
            let (next, r) = c.step(c.start, a);
            (a, r - table[next.0 as usize][a as usize])
        })
        .collect()
}
