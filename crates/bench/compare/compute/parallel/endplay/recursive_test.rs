//! Test against a scalar recursion with one comparison per systematic point and bisection in payoff units.

use super::*;
use crate::board::PASS;

fn sample(board: Othello) -> Leaf {
    if terminal(board) {
        return Leaf {
            board,
            value: value(board),
            legal: vec![],
        };
    }
    let mut actions = vec![];
    board.legal_moves(&mut actions);
    let mut legal: Vec<_> = actions
        .into_iter()
        .map(|a| {
            let k = 1 + (board.own.rotate_left(u32::from(a)) ^ u64::from(a)) % 63;
            (a, k as f32)
        })
        .collect();
    let total: f32 = legal.iter().map(|&(_, w)| w).sum();
    for (_, w) in &mut legal {
        *w /= total;
    }
    let score = f64::from(2 * board.black_lead() + i32::from(board.to_move) - 7) / 256.;
    Leaf {
        board,
        value: score,
        legal,
    }
}

#[derive(Default)]
struct Probe {
    seen: Vec<Othello>,
    batches: Vec<usize>,
}

impl Predict for Probe {
    fn batch(&mut self, boards: &[Othello]) -> Vec<Leaf> {
        assert!(!boards.is_empty());
        self.batches.push(boards.len());
        self.seen.extend_from_slice(boards);
        boards.iter().copied().map(sample).collect()
    }
}

fn scalar(
    leaf: &Leaf,
    seed: u64,
    slot: u32,
    draws: u32,
    c: f64,
    seen: &mut Vec<Othello>,
) -> Decision {
    let mut out = Decision {
        action: 0,
        value: leaf.value,
        policy: [0.; 65],
        counts: [0; 65],
        transitions: 0,
        depth: 0,
    };
    if draws == 0 || leaf.legal.is_empty() {
        return out;
    }
    // All sample weights lie above 2^-12. One fixed denominator represents their rounded f32 values.
    let units = |w: f32| (f64::from(w) * 2f64.powi(36)) as u128;
    let total: u128 = leaf.legal.iter().map(|&(_, w)| units(w)).sum();
    for i in 0..draws {
        let point = ((u128::from(i) << 64) + u128::from(offset(seed, slot))) * total;
        let mut prefix = 0;
        for &(a, w) in &leaf.legal {
            prefix += units(w);
            if point < (prefix * u128::from(draws)) << 64 {
                out.counts[a as usize] += 1;
                break;
            }
        }
    }
    let sign = 1. - 2. * f64::from(leaf.board.to_move);
    let mut child_slot = slot + 1;
    let mut children = vec![];
    for &(a, w) in &leaf.legal {
        let k = out.counts[a as usize];
        if k > 0 {
            let mut board = leaf.board;
            board.play(a);
            seen.push(board);
            let child = scalar(&sample(board), seed, child_slot, k - 1, c, seen);
            children.push((a, f64::from(w), child.value));
            child_slot += k;
            out.transitions += 1 + child.transitions;
            out.depth = out.depth.max(1 + child.depth);
        }
    }
    assert_eq!(child_slot, slot + 1 + draws);
    let prior: f64 = children.iter().map(|&(_, w, _)| w).sum();
    let lambda = c / f64::from(draws).sqrt();
    let probability = |w: f64, q: f64, u: f64| lambda * w / (prior * (u - sign * q));
    let mut lo = children
        .iter()
        .map(|&(_, _, q)| sign * q)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut hi = lo + lambda;
    for _ in 0..80 {
        let u = (lo + hi) * 0.5;
        if u == lo || u == hi {
            break;
        }
        let mass: f64 = children.iter().map(|&(_, w, q)| probability(w, q, u)).sum();
        if mass > 1. {
            lo = u;
        } else {
            hi = u;
        }
    }
    let mut mass = 0.;
    for &(a, w, q) in &children {
        let p = probability(w, q, hi);
        out.policy[a as usize] = p;
        mass += p;
    }
    let mut expected = 0.;
    for &(a, _, q) in &children {
        out.policy[a as usize] /= mass;
        let p = out.policy[a as usize];
        expected += p * q;
        if p > out.policy[out.action as usize] {
            out.action = a;
        }
    }
    out.value = (leaf.value + f64::from(draws) * expected) / f64::from(draws + 1);
    out
}

fn sort(boards: &mut [Othello]) {
    boards.sort_by_key(|b| (b.own, b.opp, b.to_move, b.passes));
}

const FORCED: Othello = Othello {
    own: 2,
    opp: 1,
    to_move: 0,
    passes: 0,
};

#[test]
fn identical_trees_for_all_caps_and_a_scalar_reference() {
    let opening = Othello::new();
    let mut white = opening;
    white.play(19);
    // Square 11 captures both white discs. Square 17 leaves one, so the next sibling needs its original credit address.
    let mixed = Othello {
        own: 0x102,
        opp: 0x600,
        to_move: 0,
        passes: 0,
    };
    assert!(terminal(sample(mixed).play(11)));
    assert!(!terminal(sample(mixed).play(17)));
    let roots = [opening, white, FORCED, opening, mixed].map(sample);
    let seeds = [u64::MAX, 0, 37, 99, 47];
    for c in [0.25, 1.] {
        for budget in [32, 128] {
            let mut seen = vec![];
            let expected: Vec<_> = roots
                .iter()
                .zip(seeds)
                .map(|(root, seed)| scalar(root, seed, 0, budget, c, &mut seen))
                .collect();
            sort(&mut seen);
            let mut previous = None;
            for cap in [1, 8, usize::MAX] {
                let mut probe = Probe::default();
                let actual = decide(&mut probe, &roots, &seeds, c, budget as usize, cap);
                assert!(
                    probe
                        .batches
                        .iter()
                        .all(|&n| n <= cap.saturating_mul(roots.len()))
                );
                let width: usize = expected
                    .iter()
                    .map(|d| d.counts.iter().filter(|&&n| n > 0).count().min(cap))
                    .sum();
                assert_eq!(probe.batches[0], width);
                if cap == 1 {
                    assert_eq!(
                        probe.batches.len(),
                        expected
                            .iter()
                            .map(|d| d.transitions as usize)
                            .max()
                            .unwrap()
                    );
                } else if cap == usize::MAX {
                    assert_eq!(
                        probe.batches.len(),
                        expected.iter().map(|d| d.depth as usize).max().unwrap()
                    );
                }
                sort(&mut probe.seen);
                assert_eq!(probe.seen, seen);
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(
                        (a.action, a.transitions, a.depth),
                        (b.action, b.transitions, b.depth)
                    );
                    assert_eq!(a.counts, b.counts);
                    assert!((a.value - b.value).abs() < 2e-12);
                    assert!(
                        a.policy
                            .iter()
                            .zip(b.policy)
                            .all(|(p, q)| (p - q).abs() < 2e-12)
                    );
                    assert_eq!(a.counts.iter().sum::<u32>(), budget);
                }
                if let Some(last) = previous.replace(actual.clone()) {
                    assert_eq!(actual, last);
                }
            }
        }
    }
}

#[test]
fn terminal_consumes_the_remainder_after_a_pass() {
    for root in [
        FORCED,
        Othello {
            own: 1,
            opp: 1 << 63,
            to_move: 0,
            passes: 0,
        },
    ] {
        let mut probe = Probe::default();
        let leaf = sample(root);
        let d = decide(&mut probe, std::slice::from_ref(&leaf), &[1], 0.25, 128, 8).remove(0);
        assert_eq!((d.action, d.transitions, d.depth), (PASS, 2, 2));
        assert_eq!((d.counts[64], d.policy[64]), (128, 1.));
        assert_eq!(probe.batches, [1, 1]);
        let payoff = value(probe.seen[1]);
        assert_eq!(payoff, if root == FORCED { -1. } else { 0. });
        let expected = (leaf.value + sample(probe.seen[0]).value + 127. * payoff) / 129.;
        assert!((d.value - expected).abs() < 1e-14);
    }
}

#[test]
fn conditional_prior_and_black_expectation_for_both_players() {
    struct Model(Othello, f64);
    impl Predict for Model {
        fn batch(&mut self, boards: &[Othello]) -> Vec<Leaf> {
            boards
                .iter()
                .map(|&board| Leaf {
                    value: if board == self.0 { self.1 } else { 0. },
                    ..sample(board)
                })
                .collect()
        }
    }
    let seed = (0..100).find(|&s| offset(s, 0) < 1 << 63).unwrap();
    for player in [0, 1] {
        let mut root = sample(Othello {
            to_move: player,
            ..Othello::new()
        });
        root.legal = vec![(19, 5.), (26, 3.), (37, 1.), (44, 1.)];
        let q = if player == 0 { 0.45 } else { -0.45 };
        let mut model = Model(root.play(26), q);
        let d = decide(
            &mut model,
            std::slice::from_ref(&root),
            &[seed],
            2f64.sqrt(),
            2,
            1,
        )
        .remove(0);
        assert_eq!((d.counts[19], d.counts[26], d.action), (1, 1, 19));
        let p = d.policy[26];
        assert!((0.375 / p - 0.625 / (1. - p) + 0.45).abs() < 1e-12);
        assert!((d.value - (root.value + 2. * p * q) / 3.).abs() < 1e-14);
    }
}

#[test]
fn tied_modes_at_zero_and_positive_budgets() {
    let mut probe = Probe::default();
    let mut root = sample(Othello::new());
    root.legal.iter_mut().for_each(|(_, w)| *w = 1.);
    let d = decide(&mut probe, std::slice::from_ref(&root), &[0], 1., 0, 1).remove(0);
    assert_eq!(
        (d.action, d.policy[19], d.depth, d.transitions),
        (19, 0.25, 0, 0)
    );
    assert!(probe.seen.is_empty());
    for budget in [2, 4] {
        let d = decide(&mut probe, std::slice::from_ref(&root), &[0], 1., budget, 1).remove(0);
        let first = d.counts.iter().position(|&n| n > 0).unwrap();
        assert_eq!(usize::from(d.action), first);
        assert_eq!(d.policy[first], 1. / budget as f64);
    }
}

#[test]
fn exactly_on_the_first_and_last_midpoint() {
    let x = 2f32.powi(-64);
    let y = 2f32.powi(-40);
    let z = 2f32.powi(-16);
    let mut row = [(0, x), (1, y - x), (2, z - y), (3, 1. - z)];
    let pick = |row: &[(Move, f32)], odd| {
        let mut hit = vec![];
        split(row, 1, odd, |a, _, _, k| hit.push((a, k)));
        hit
    };
    assert_eq!(pick(&row, 1), [(1, 1)]);
    row.reverse();
    assert_eq!(pick(&row, u64::MAX), [(0, 1)]);
}

#[test]
#[should_panic(expected = "prior span")]
fn reject_a_prior_outside_the_exact_grid() {
    split(&[(0, 1.), (1, f32::from_bits(1))], 128, 1, |_, _, _, _| {});
}
