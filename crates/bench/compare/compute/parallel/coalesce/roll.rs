//! Compare fixed scenarios in slot order. Resolve links in the same order.

use crate::{
    inputs::{Tape, streams},
    world::{State, World, feedback},
};

pub const METHODS: [&str; 5] = ["Plain", "Scan", "Dense", "ScanStop", "DenseStop"];
pub const CAP: usize = 512;

pub fn code(s: State) -> usize {
    ((s.b * 8 + s.g) * 2 + s.w) as usize
}

#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
pub struct Row {
    pub cost: [i32; 8],
    pub failed: [i32; 8],
    pub groups: [usize; 24],
    pub stops: usize,
}

impl Row {
    pub fn differences(&self) -> [i32; 8] {
        self.cost.map(|x| x - self.cost[0])
    }
    pub fn add(&mut self, x: &Self) {
        for i in 0..8 {
            self.cost[i] += x.cost[i];
            self.failed[i] += x.failed[i];
        }
        for k in 0..24 {
            self.groups[k] += x.groups[k];
        }
        self.stops += x.stops;
    }
}

#[derive(Clone, Copy)]
pub struct Query {
    pub start: State,
    pub actions: [usize; 8],
    pub width: usize,
    pub seed: u64,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Decision {
    pub totals: Row,
    pub action: usize,
    pub physical_failures: usize,
}

fn plain(world: &mut World, q: Query, tape: &Tape) -> Row {
    let mut out = Row {
        groups: [8; 24],
        ..Row::default()
    };
    for i in 0..8 {
        let mut s = q.start;
        for (k, &ticket) in tape.iter().enumerate() {
            let u = if k == 0 { q.actions[i] } else { feedback(s) };
            let (next, fee) = world.step(s, u, ticket);
            out.cost[i] += fee;
            out.failed[i] += i32::from(fee >= 256);
            s = next;
        }
        out.cost[i] -= 3 * s.b;
    }
    out
}

#[derive(Clone)]
pub struct Groups {
    keys: [State; 8],
    live: [usize; 8],
    parent: [usize; 8],
}

fn grouped<const SIZE: usize, const STOP: bool>(
    world: &mut World,
    q: Query,
    tape: &Tape,
    offset: usize,
    dense: &mut [u16; SIZE],
) -> Row {
    let mut out = Row::default();
    let mut g = Groups {
        keys: [q.start; 8],
        live: std::array::from_fn(|i| i),
        parent: std::array::from_fn(|i| i),
    };
    let mut n = 8;
    for (k, &ticket) in tape.iter().enumerate() {
        out.groups[k] = n;
        let old = n;
        n = 0;
        let stamp = ((offset + k + 1) << 3) as u16;
        for r in 0..old {
            let i = g.live[r];
            let s = g.keys[i];
            let u = if k == 0 { q.actions[i] } else { feedback(s) };
            let (next, cost) = world.step(s, u, ticket);
            out.cost[i] += cost;
            out.failed[i] += i32::from(cost >= 256);
            if k == 23 {
                out.cost[i] -= 3 * next.b;
                continue;
            }
            let match_slot = if SIZE == 0 {
                g.live[..n].iter().copied().find(|&j| g.keys[j] == next)
            } else {
                let id = code(next);
                let old = dense[id];
                if old & !7 == stamp {
                    Some((old & 7) as usize)
                } else {
                    dense[id] = stamp | i as u16;
                    None
                }
            };
            if let Some(j) = match_slot {
                debug_assert!(j < i);
                g.parent[i] = j;
                out.cost[i] -= out.cost[j];
                out.failed[i] -= out.failed[j];
            } else {
                g.keys[i] = next;
                g.live[n] = i;
                n += 1;
            }
        }
        if STOP && n == 1 {
            out.stops = 1;
            break;
        }
    }
    for (i, j) in g.parent.into_iter().enumerate() {
        if i != j {
            out.cost[i] += out.cost[j];
            out.failed[i] += out.failed[j];
        }
    }
    out
}

fn solve<const SIZE: usize, const STOP: bool, const DIRECT: bool, const CHECK: bool>(
    world: &mut World,
    q: Query,
    trace: &mut Vec<Row>,
) -> Decision {
    assert!(q.width < (1 << 13) / 24);
    let mut table = [0u16; SIZE];
    let mut dice = streams(q.seed).0;
    let mut totals = Row::default();
    for i in 0..q.width {
        let tape = dice[0].tape();
        let row = if DIRECT {
            plain(world, q, &tape)
        } else {
            grouped::<SIZE, STOP>(world, q, &tape, i * 24, &mut table)
        };
        if CHECK {
            trace.push(row);
        }
        totals.add(&row);
    }
    let slot = (0..8).min_by_key(|&i| totals.cost[i]).unwrap();
    Decision {
        totals,
        action: q.actions[slot],
        physical_failures: world.failures,
    }
}

pub fn run<const CHECK: bool>(
    method: usize,
    world: &mut World,
    q: Query,
    trace: &mut Vec<Row>,
) -> Decision {
    assert!(matches!(q.width, 8 | 32));
    match method {
        0 => solve::<0, false, true, CHECK>(world, q, trace),
        1 => solve::<0, false, false, CHECK>(world, q, trace),
        2 => solve::<CAP, false, false, CHECK>(world, q, trace),
        3 => solve::<0, true, false, CHECK>(world, q, trace),
        4 => solve::<CAP, true, false, CHECK>(world, q, trace),
        _ => panic!("unknown method"),
    }
}

pub fn verify(baseline: &[Row], trace: &[Row], stop: bool) {
    assert_eq!(baseline.len(), trace.len());
    for (a, b) in baseline.iter().zip(trace) {
        assert_eq!(a.differences(), b.differences());
        assert_eq!(
            a.failed.map(|x| x - a.failed[0]),
            b.failed.map(|x| x - b.failed[0])
        );
        if !stop || b.stops == 0 {
            assert_eq!((a.cost, a.failed), (b.cost, b.failed));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_batches_preserve_library_evidence() {
        use crate::inputs::Dice;
        use arbolearn::sampled::{HalvingBudget, HalvingRoot};
        let q = Query {
            start: State {
                t: 6,
                b: 0,
                g: 2,
                w: 1,
            },
            actions: [1, 6, 2, 3, 0, 5, 7, 4],
            width: 32,
            seed: 13,
        };
        let run = |method| {
            let mut root = HalvingRoot::new(
                q.actions.to_vec(),
                q.seed,
                HalvingBudget {
                    episodes: 256,
                    initial_rounds: 1,
                    finalists: 8,
                },
            )
            .unwrap();
            let batch: Vec<_> = root.requests().collect();
            let seeds: Vec<_> = batch[0].scenario_seeds().collect();
            assert_eq!((batch.len(), seeds.len()), (8, 32));
            let mut world = World::new(4, true, 123);
            let mut table = [0; CAP];
            let rows: Vec<_> = seeds
                .iter()
                .enumerate()
                .map(|(i, &seed)| {
                    let tape = Dice::new(seed).tape();
                    match method {
                        0 => plain(&mut world, q, &tape),
                        1 => grouped::<CAP, false>(&mut world, q, &tape, i * 24, &mut table),
                        _ => grouped::<CAP, true>(&mut world, q, &tape, i * 24, &mut table),
                    }
                })
                .collect();
            for request in batch {
                assert!(request.scenario_seeds().eq(seeds.iter().copied()));
                let values: Vec<_> = rows
                    .iter()
                    .map(|r| -f64::from(r.cost[request.slot]))
                    .collect();
                root.submit(request, &values).unwrap();
            }
            root.finish().unwrap()
        };
        let full = run(0);
        assert_eq!(full, run(1));
        let stopped = run(2);
        assert_eq!(full.root().best(), stopped.root().best());
        for x in [full, stopped] {
            assert_eq!(x.root().best(), x.retained().best());
        }
    }

    #[test]
    fn a_missing_scenario_tag_changes_values() {
        let q = Query {
            start: State {
                t: 5,
                b: 31,
                g: 2,
                w: 0,
            },
            actions: [0, 1, 2, 3, 4, 5, 6, 7],
            width: 8,
            seed: 17,
        };
        let mut world = World::new(1, false, 3);
        let mut table = [0; CAP];
        let tape = [[0; 2]; 24];
        let first = grouped::<CAP, false>(&mut world, q, &tape, 0, &mut table);
        let correct = grouped::<CAP, false>(&mut world, q, &tape, 24, &mut table);
        assert_eq!(first, correct);
        // The first post-action state was cached by a prior scenario.
        let mut stale = [0; CAP];
        stale[code(State {
            t: 6,
            b: 30,
            g: 1,
            w: 0,
        })] = 8;
        let mut safe = stale;
        assert_eq!(
            correct,
            grouped::<CAP, false>(&mut world, q, &tape, 24, &mut safe)
        );
        let bad = grouped::<CAP, false>(&mut world, q, &tape, 0, &mut stale);
        assert_ne!(bad.cost, correct.cost);
    }

    #[test]
    fn stale_table_entries_do_not_match() {
        for width in [8, 32] {
            for high in [0, 1] {
                let q = Query {
                    start: State {
                        t: 6,
                        b: high * 31,
                        g: 2,
                        w: high,
                    },
                    actions: [1, 6, 2, 3, 0, 5, 7, 4],
                    width,
                    seed: 13,
                };
                let mut trace = Vec::new();
                let base = run::<true>(0, &mut World::new(4, true, 123), q, &mut trace);
                for i in 1..5 {
                    let mut rows = Vec::new();
                    let decision = run::<true>(i, &mut World::new(4, true, 123), q, &mut rows);
                    verify(&trace, &rows, i >= 3);
                    assert_eq!(base.action, decision.action);
                }
            }
        }
    }
}
