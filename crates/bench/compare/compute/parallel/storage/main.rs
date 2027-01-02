//! Compare input designs and root allocation with paid full trajectories.

mod inputs;
mod library;
mod world;

use inputs::{Tape, design, streams};
use std::{
    io::{self, BufRead, Write},
    time::Instant,
};
use world::{State, World, feedback};

type Step<'a> = dyn FnMut(State, usize, [u16; 2]) -> (State, i32) + 'a;

struct Sample<'a> {
    step: &'a mut Step<'a>,
    root: State,
    order: [usize; 8],
    sums: [i32; 8],
    counts: [usize; 8],
    feedback: usize,
}

impl Sample<'_> {
    fn play(&mut self, slot: usize, start: State, k: usize, ticket: [u16; 2]) -> State {
        let arm = if k == 0 {
            self.order[slot]
        } else {
            self.feedback += 1;
            feedback(start)
        };
        let (next, cost) = (self.step)(start, arm, ticket);
        self.sums[slot] += cost;
        if k == 23 {
            self.counts[slot] += 1;
            self.sums[slot] -= 3 * next.b;
        }
        next
    }

    fn draw(&mut self, slot: usize, tape: Tape) -> i32 {
        let before = self.sums[slot];
        let mut state = self.root;
        for (k, ticket) in tape.into_iter().enumerate() {
            state = self.play(slot, state, k, ticket);
        }
        self.sums[slot] - before
    }

    fn together(&mut self, tapes: [Tape; 8]) {
        let mut states = [self.root; 8];
        for (k, _) in tapes[0].iter().enumerate() {
            let prev = states;
            for (i, s) in states.iter_mut().enumerate() {
                let j = if k == 0 {
                    i
                } else {
                    prev[..=i].iter().position(|&x| x == *s).unwrap()
                };
                *s = self.play(i, *s, k, tapes[j][k]);
            }
        }
    }

    fn decide(&mut self, name: &str, width: usize, key: u64) -> (usize, usize, usize, usize) {
        let (mut dice, seed) = streams(key);
        let n = (8 * width) as u32;
        let (slot, nodes, traversals) = if matches!(name, "T16" | "Twin") || name.starts_with("UCT")
        {
            let mut shared = Vec::new();
            let mut draw = |i: usize| {
                let tape = if name == "Twin" {
                    let k = self.counts[i];
                    if k == shared.len() {
                        shared.push(dice[0].tape());
                    }
                    shared[k]
                } else {
                    dice[i].tape()
                };
                self.draw(i, tape)
            };
            let row = if matches!(name, "T16" | "Twin") {
                library::halving(n, seed, &mut draw)
            } else {
                library::uct(n, seed, name[3..].parse().unwrap(), &mut draw)
            };
            for (i, (visits, mean)) in row.estimates.into_iter().enumerate() {
                assert_eq!(visits, self.counts[i]);
                assert!((mean * visits as f64 - self.sums[i] as f64).abs() < 1e-7);
            }
            (row.action, row.nodes, row.traversals)
        } else {
            for row in design(name, &mut dice, width) {
                if name == "XDD" {
                    self.together(row);
                } else {
                    for (i, tape) in row.into_iter().enumerate() {
                        self.draw(i, tape);
                    }
                }
            }
            assert_eq!(self.counts, [width; 8]);
            ((0..8).min_by_key(|&i| self.sums[i]).unwrap(), 0, 0)
        };
        let words = dice.iter().map(|d| d.words).sum();
        assert!(self.counts.iter().all(|&n| n > 0));
        assert_eq!(self.counts.iter().sum::<usize>(), 8 * width);
        assert_eq!(self.feedback, 184 * width);
        (self.order[slot], words, nodes, traversals)
    }
}

fn run(line: &str, out: &mut impl Write) {
    let mut tokens = line.split_whitespace();
    let mut num = || tokens.next().unwrap().parse::<u64>().unwrap();
    let root = State {
        t: num() as i32,
        b: num() as i32,
        g: num() as i32,
        w: num() as i32,
    };
    let width = num() as usize;
    let q = num() as u16;
    let scrambled = num() == 1;
    let private = num();
    let key = num();
    let order = std::array::from_fn(|_| num() as usize);
    for name in tokens {
        let mut world = World::new(q, scrambled, private);
        let start = Instant::now();
        let mut trial = Sample {
            root,
            order,
            step: &mut |s, a, z| world.step(s, a, z),
            sums: [0; 8],
            counts: [0; 8],
            feedback: 0,
        };
        let (action, words, nodes, edges) = trial.decide(name, width, key);
        let ns = start.elapsed().as_nanos();
        let (calls, visits, costs) = (trial.feedback, trial.counts, trial.sums);
        assert_eq!(world.calls, width * 192);
        write!(
            out,
            "{name} {action} {ns} {} {calls} {words} {} {} {} {} {nodes} {edges}",
            world.calls, world.failures, world.spikes, world.hits, world.early
        )
        .unwrap();
        for n in visits {
            write!(out, " {n}").unwrap();
        }
        for c in costs {
            write!(out, " {c}").unwrap();
        }
        writeln!(out).unwrap();
    }
}

fn main() {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        run(&line.unwrap(), &mut out);
        out.flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn starts_apart_then_shares() {
        let root = State {
            t: 0,
            b: 0,
            g: 0,
            w: 0,
        };
        let mut seen = Vec::new();
        let mut trial = Sample {
            root,
            order: [4, 7, 6, 3, 2, 0, 1, 5],
            sums: [0; 8],
            counts: [0; 8],
            feedback: 0,
            step: &mut |_, _, z| {
                seen.push(z);
                (root, 0)
            },
        };
        trial.together(std::array::from_fn(|i| [[i as u16; 2]; 24]));
        assert_eq!(seen.len(), 192);
        assert!(
            seen[..8]
                .iter()
                .enumerate()
                .all(|(i, z)| *z == [i as u16; 2])
        );
        assert!(seen[8..].iter().all(|z| *z == [0, 0]));
    }
}
