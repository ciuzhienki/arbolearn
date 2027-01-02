//! Independent scalar references for time-major trace batches.

use super::{End, Row, Step, Trace, off_policy_returns};
use arbolearn::rl::returns::Lambda;

pub(super) fn boot(_: usize, &obs: &usize) -> f64 {
    (obs % 9) as f64 + 1.
}

pub(super) fn estimate(row: &Row) -> Trace {
    let v = (row.observation % 7) as f64 - 3.;
    let q = row.action as f64;
    let pi = q / 4.;
    if row.observation.is_multiple_of(2) {
        Trace::tree_backup(v, q, pi)
    } else {
        Trace::retrace(v, q, pi, 0.5)
    }
}

// Independently check exact fixed points, ordinary rounded tree edges, and the compensated batch against the core stream.
pub(super) fn check_lane(
    stream: &[Row],
    gamma: f64,
    lambda: f64,
    estimate: impl Fn(&Row) -> Trace,
    boot: impl Fn(usize, &usize) -> f64,
    actual: impl Iterator<Item = f64>,
    compensated: impl Iterator<Item = f64>,
) {
    let precise = off_policy_returns(stream, gamma, lambda, &estimate, &boot).unwrap();
    assert!(compensated.eq(precise.iter().copied()));
    let mut reference = vec![0.; stream.len()];
    let decay = Lambda::new(lambda).unwrap();
    for i in (0..stream.len()).rev() {
        let next = &stream[i].next;
        let edge = next.backup(gamma);
        reference[i] = if edge.discount == 0. {
            edge.reward
        } else if !next.end.done() && i + 1 < stream.len() {
            let branch = estimate(&stream[i + 1]);
            let (value, q, _) = branch.terms(decay).unwrap();
            if reference[i + 1] == q {
                // The action correction vanishes before the incoming edge rounds. A pre-rounded affine edge can differ.
                edge.apply(value)
            } else {
                branch.edge(edge, decay).unwrap().apply(reference[i + 1])
            }
        } else {
            edge.apply(boot(i, &next.observation))
        };
        assert!((reference[i] - precise[i]).abs() < 1e-12);
    }
    assert!(actual.eq(reference));
}

pub(super) fn timeline(n: usize) -> Vec<Row> {
    (0..n)
        .map(|i| Row {
            observation: i,
            action: i % 4,
            info: (),
            next: Step {
                observation: i + 100,
                reward: (i % 11) as f64 * 0.25 - 1.,
                discount: if i % 29 == 11 {
                    0.
                } else {
                    1. - (i % 3) as f64 / 16.
                },
                end: match i % 17 {
                    5 => End::Truncated,
                    13 => End::Terminated,
                    _ => End::Continuing,
                },
            },
        })
        .collect()
}
