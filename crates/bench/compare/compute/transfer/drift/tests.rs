//! Paired sample paths, causal control inputs, and terminal scoring.

use super::*;
use std::cell::Cell;

#[test]
fn bijection_and_suffix_visits() {
    let mut indices = Vec::new();
    for len in 0..4 {
        for bit in 0..2 {
            for cues in 0..1 << len {
                for reports in 0..1 << len {
                    indices.push(
                        History {
                            bit,
                            len,
                            reports,
                            cues,
                        }
                        .index(),
                    );
                }
            }
        }
    }
    assert_eq!(indices, (0..170).collect::<Vec<_>>());
    let mut paths = Rng::new(999);
    let fit = Past::default().fit(&mut paths);
    assert_eq!(fit.steps, 4800);
    assert!(fit.later[2..].iter().all(|&v| v <= 8));
}

#[test]
fn prefix_sharing_preserves_each_mixed_policy() {
    let model = game::Estimate {
        coin: 0.35,
        cue: 0.8,
    };
    for bit in 0..2 {
        let h = History::root(bit);
        let cost = Cell::new(0);
        let all = game::search(h, model, 133, &policy::PREFIXES, &cost);
        assert_eq!(cost.get(), 192 * 7);
        for (cap, value) in policy::PREFIXES.into_iter().zip(all) {
            let steps = Cell::new(0);
            assert_eq!(game::search(h, model, 133, &[cap], &steps), [value]);
            assert_eq!(steps.get(), cap * 7);
        }
    }
}

#[test]
fn estimates_do_not_route_visits() {
    let mut a = Past::default();
    let mut b = Past::default();
    let bits = [1, 0, 1, 1, 1, 1, 1, 1];
    a.observe(
        &bits.map(|bit| Completed {
            bit,
            cues: 7 * bit,
            opening: 8,
        }),
        &a.allocation(),
    );
    b.observe(
        &bits.map(|bit| Completed {
            bit,
            cues: 7 - 7 * bit,
            opening: 2,
        }),
        &b.allocation(),
    );
    assert_ne!(a.counts(), b.counts());
    let (a, b) = (a.allocation(), b.allocation());
    assert_eq!(a.windows, b.windows);
    assert_eq!(a.decay, b.decay);
    assert_eq!(a.adaptive, b.adaptive);
    assert_eq!(a.choice, b.choice);
    let start = Past::default().allocation();
    assert_eq!(start.adaptive, [6; 5]);
    assert_eq!(start.choice, [4; 5]);
}

#[test]
fn terminal_outcome_recovers_the_opening_move() {
    for bit in 0..=1 {
        let h = History::root(bit);
        for g in 0..=1 {
            let reward = h.points(g, bit) as u8;
            let sample = Completed {
                bit,
                cues: 0,
                opening: reward,
            };
            assert_eq!(sample.guess(), g);
            for r in 0..=1 {
                assert_eq!(
                    h.points(g, r) - 2 * i32::from(bit == r),
                    6 * i32::from(g == r)
                );
            }
        }
    }
    assert_eq!(go(History::root(1), 1, 1, &[8; 170], [1.; 3]), 1.);
    assert_eq!(go(History::root(1), 1, 0, &[8; 170], [1.; 3]), 23. / 32.);
    assert_eq!(go(History::root(0), 0, 0, &[0; 170], [0.; 3]), 1.);
}

#[test]
fn no_lookahead_before_a_change() {
    let run = |which| {
        let mut buffer = vec![];
        series(733, which, &mut buffer).unwrap();
        String::from_utf8(buffer)
            .unwrap()
            .replace("sudden", "stable")
    };
    let steady = run(0);
    let changed = run(1);
    for (a, b) in steady.lines().zip(changed.lines()).take(4) {
        assert_eq!(a, b);
    }
    // Even at the switch, both profiles must agree before any new feedback.
    let before = |line: &str| {
        line.split('\t')
            .take(28)
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        before(steady.lines().nth(4).unwrap()),
        before(changed.lines().nth(4).unwrap())
    );
}
