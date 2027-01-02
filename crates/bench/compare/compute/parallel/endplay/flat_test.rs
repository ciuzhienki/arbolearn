//! Check batching against a serial rollout without interleaving paths.

use super::*;
use crate::board::PASS;
use std::collections::HashMap;

fn evaluate(board: Othello) -> Leaf {
    let mut moves = Vec::new();
    let score = if terminal(board) {
        value(board)
    } else {
        board.legal_moves(&mut moves);
        (f64::from(board.black_lead()) + 0.125) / 71.
    };
    Leaf {
        board,
        value: score,
        legal: moves
            .into_iter()
            .map(|a| (a, 1. + f32::from(a % 7)))
            .collect(),
    }
}

#[derive(Default)]
struct Recorder {
    calls: Vec<Vec<Othello>>,
    override_value: HashMap<Othello, f64>,
}

impl Predict for Recorder {
    fn batch(&mut self, boards: &[Othello]) -> Vec<Leaf> {
        assert!(!boards.is_empty());
        self.calls.push(boards.to_vec());
        boards
            .iter()
            .map(|&b| {
                let mut leaf = evaluate(b);
                if let Some(q) = self.override_value.get(&b) {
                    leaf.value = *q;
                }
                leaf
            })
            .collect()
    }
}

fn opening() -> Leaf {
    let mut root = evaluate(Othello::new());
    root.legal = vec![(19, 1.), (26, 4.), (37, 4.), (44, 1.)];
    root.value = -0.375;
    root
}

#[test]
fn policy_prior_and_one_step_use_black_values_and_physical_slots() {
    let black = opening();
    let white = evaluate(black.play(19));
    let mut provider = Recorder::default();
    let [z] = &decide(&mut provider, std::slice::from_ref(&black), &[7], "Z", 0, 1)[..] else {
        unreachable!()
    };
    assert_eq!(
        (z.action, z.value, z.transitions, z.depth),
        (26, -0.375, 0, 0)
    );
    assert_eq!(z.counts, [0; 65]);
    assert_eq!([19, 26, 37, 44].map(|i| z.policy[i]), [0.1, 0.4, 0.4, 0.1]);
    assert!(provider.calls.is_empty());
    let scores = [0.25, 0.25, 0.25, -0.5];
    for (&(a, _), q) in black.legal.iter().zip(scores) {
        provider.override_value.insert(black.play(a), q);
    }
    let best = white.legal[0].0;
    provider.override_value.insert(white.play(best), -0.875);
    let roots = [black, white];
    let decisions = decide(&mut provider, &roots, &[8, 9], "A", 32, 1);
    for cap in [8, 128] {
        assert_eq!(
            decisions,
            decide(&mut provider, &roots, &[8, 9], "A", 32, cap)
        );
    }
    assert_eq!((decisions[0].action, decisions[0].value), (26, 0.25));
    assert_eq!((decisions[1].action, decisions[1].value), (best, -0.875));
    assert_eq!((decisions[0].transitions, decisions[0].depth), (4, 1));
    assert_eq!(decisions[0].policy[26], 1.);
    assert_eq!(decisions[0].policy.iter().sum::<f64>(), 1.);
    assert_eq!(decisions[0].counts.iter().sum::<u32>(), 4);
    assert_eq!(provider.calls[0].len(), 2);
}

fn pass() -> Leaf {
    evaluate(Othello {
        own: 2,
        opp: 1,
        to_move: 0,
        passes: 0,
    })
}

#[test]
fn a_pass_uses_a_step_and_a_terminal_cannot_spend_unused_steps() {
    let mut provider = Recorder::default();
    let roots = [pass(), evaluate(pass().play(PASS))];
    let out = decide(&mut provider, &roots, &[0, 1], "F8", 32, 8);
    assert_eq!((out[0].action, out[0].value, out[0].depth), (PASS, -1., 2));
    assert_eq!((out[1].action, out[1].value, out[1].depth), (2, -1., 1));
    assert_eq!((out[0].counts[64], out[0].policy[64]), (4, 1.));
    assert_eq!((out[0].transitions, out[1].transitions), (8, 4));
    assert_eq!(
        provider.calls.iter().map(Vec::len).collect::<Vec<_>>(),
        [8, 4]
    );
    assert!(provider.calls[1].iter().all(|&b| terminal(b)));
}

fn replay(
    root: &Leaf,
    seed: u64,
    h: u32,
    visits: u32,
    requests: &mut HashMap<Othello, usize>,
) -> Decision {
    let mut stream = Rng::new(seed);
    let mut ranked = root.legal.clone();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut returns = [0.; 65];
    let mut counts = [0; 65];
    let (mut transitions, mut depth) = (0, 0);
    for &(a, _) in ranked.iter().cycle().take((visits / h) as usize) {
        let mut rng = Rng::new(stream.next_u64());
        let mut leaf = root.clone();
        let mut step = a;
        for k in 1..=h {
            let child = leaf.play(step);
            *requests.entry(child).or_default() += 1;
            leaf = evaluate(child);
            transitions += 1;
            depth = depth.max(k);
            if terminal(child) || k == h {
                returns[a as usize] += leaf.value;
                counts[a as usize] += 1;
                break;
            }
            let index = rng
                .weighted_index(leaf.legal.iter().map(|&(_, p)| p as f64))
                .unwrap();
            step = leaf.legal[index].0;
        }
    }
    let sign = if root.board.to_move == 0 { 1. } else { -1. };
    let mean = |i: Move| returns[i as usize] / f64::from(counts[i as usize]);
    let action = ranked
        .iter()
        .map(|x| x.0)
        .filter(|&a| counts[a as usize] > 0)
        .reduce(|a, b| {
            if sign * mean(b) > sign * mean(a) {
                b
            } else {
                a
            }
        })
        .unwrap();
    let mut policy = [0.; 65];
    policy[action as usize] = 1.;
    Decision {
        action,
        value: mean(action),
        policy,
        counts,
        transitions,
        depth,
    }
}

#[test]
fn batch_caps_preserve_draws_requests_and_mean_order() {
    let black = opening();
    let white = evaluate(black.play(19));
    // After 55 legal moves from seed zero, different paths take five to seven more steps.
    let late = evaluate(Othello {
        own: 0x291f_3d0a_0d1b_0907,
        opp: 0x40c0_c2f5_f2e4_f6f8,
        to_move: 1,
        passes: 0,
    });
    let roots = [black, white, pass(), late];
    let seeds = [35, 98, 123, 731];
    for (method, depth, budget) in [("F4", 4, 24), ("F8", 8, 16), ("F8", 8, 128)] {
        let mut requests = HashMap::new();
        let expected: Vec<_> = roots
            .iter()
            .zip(seeds)
            .map(|(r, seed)| replay(r, seed, depth, budget, &mut requests))
            .collect();
        assert_ne!(expected[0].value, 0.);
        if budget == 24 {
            assert_eq!(
                [19, 26, 37, 44].map(|a| expected[0].counts[a]),
                [1, 2, 2, 1]
            );
        }
        if budget == 128 {
            assert!(expected[3].transitions < expected[3].depth * 16);
            assert!((6..=7).contains(&expected[3].depth));
        }
        for cap in [1, 8, 128] {
            let mut provider = Recorder::default();
            let decisions = decide(&mut provider, &roots, &seeds, method, budget as usize, cap);
            assert_eq!(decisions, expected);
            assert_eq!(
                provider.calls[0].len(),
                roots.len() * cap.min((budget / depth) as usize)
            );
            let mut observed = HashMap::new();
            for batch in provider.calls {
                assert!(batch.len() <= roots.len() * cap);
                for b in batch {
                    *observed.entry(b).or_default() += 1;
                }
            }
            assert_eq!(requests, observed);
        }
    }
}
