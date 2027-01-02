//! Standalone tests for the flat Monte Carlo reference. No device is required.

mod flat;
#[allow(dead_code)]
#[path = "../segments/kernel.rs"]
mod kernel;
#[allow(dead_code)]
#[path = "../segments/layout.rs"]
mod layout;

use flat::cpu;
use layout::Table;

#[cfg(feature = "cuda")]
#[test]
fn device_interface() {
    use flat::Flat;
    assert_eq!(Flat::launches(), 3);
    type Build = fn(&Table, &[(u32, u32)], usize, usize) -> Flat;
    let _: Build = Flat::new;
    let _: fn(&Flat) -> usize = Flat::bytes;
    let _: fn(&mut Flat) -> Vec<u32> = Flat::run;
}

#[test]
fn actor_coordinate_and_bootstrap() {
    let mut t = Table::new(4, 2);
    t.row(0, 0, 0., &[(1, 2, 2.), (1, 3, 0.)]);
    t.row(1, 1, 0., &[(1, 2, 2.), (1, 3, 0.)]);
    t.row(2, 1, -3., &[(1, 2, 0.); 2]);
    t.row(3, 0, 0., &[(1, 3, 0.); 2]);
    assert_eq!(cpu(&t, &[(0, 0), (1, 0)], 2, 1), [1, 0]);
}

#[allow(dead_code)]
mod world;

#[test]
fn balanced_remainder_mean_and_ties() {
    let mut t = Table::new(2, 2);
    t.row(0, 0, 0., &[(2, 1, 2.), (1, 1, 3.)]);
    t.row(1, 0, 0., &[(1, 1, 0.); 2]);
    // Action zero gets two of the three paths. Its sum wins but its mean loses.
    assert_eq!(cpu(&t, &[(0, 0)], 3, 1), [1]);

    let mut t = Table::new(2, 4);
    t.row(
        0,
        0,
        0.,
        &[(1, 1, -5.), (5, 1, -5.), (6, 1, -5.), (2, 1, -5.)],
    );
    t.row(1, 0, 0., &[(1, 1, 0.); 4]);
    let starts = [(0, 0), (0, 1), (0, u32::MAX)];
    // Prior order starts 2, 1, 3. The untried action zero cannot win.
    for (budget, expected) in [(1, 2), (2, 1), (3, 1), (4, 0), (6, 0)] {
        assert_eq!(cpu(&t, &starts, budget, 1), [expected; 3]);
    }
}

#[test]
fn repeated_states_still_pay_every_transition() {
    let mut t = Table::new(3, 2);
    t.row(0, 0, 0., &[(1, 1, 3.), (1, 2, 1.)]);
    t.row(1, 1, 0., &[(1, 1, -1.); 2]);
    t.row(2, 0, 0., &[(1, 2, 0.); 2]);
    // 3−(H−1) versus 1. Cutting the repeated state early changes H = 4.
    for (depth, expected) in [(1, 0), (2, 0), (3, 0), (4, 1), (8, 1)] {
        assert_eq!(cpu(&t, &[(0, 9)], 2 * depth, depth), [expected]);
    }
}

#[test]
fn rejection_and_full_weight_range() {
    let mut t = Table::new(1, 5);
    t.row(0, 0, 0., &[(1, 0, 0.); 5]);
    // The first word is zero. The accepted retry is 0x58f54975, residue 3.
    assert_eq!(cpu(&t, &[(0, 0x3b26_900a)], 1, 1), [3]);
    let mut t = Table::new(1, 256);
    t.row(0, 0, 0., &[(32767, 0, 0.); 256]);
    assert_eq!(cpu(&t, &[(0, u32::MAX)], 768, 3), [0]);
}

#[test]
fn invalid_dimensions() {
    let t = Table::new(1, 2);
    for (budget, depth) in [(0, 1), (32, 0), (31, 4), (1, 2)] {
        assert!(std::panic::catch_unwind(|| cpu(&t, &[(0, 0)], budget, depth)).is_err());
    }
    assert!(std::panic::catch_unwind(|| cpu(&t, &[(1, 0)], 32, 4)).is_err());
    assert!(std::panic::catch_unwind(|| cpu(&t, &[], 32, 4)).is_err());
}

// Independent replay uses explicit ticket lists, wrapping multiplication,
// ordinary row-local vectors and division of sums in original action order.
fn sample(seed: u32, index: usize, n: usize) -> usize {
    let mix = |x: u32| {
        let m = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
        let m = (m ^ (m >> 15)).wrapping_mul(0x846c_a68b);
        m ^ (m >> 16)
    };
    let key = seed ^ 0xa511_e9b3 ^ (index as u32 + 1).wrapping_mul(0x9e37_79b9);
    for attempt in 0..n as u32 {
        let x = u64::from(mix(key ^ mix(attempt)));
        if x >= (1u64 << 32) % n as u64 {
            return x as usize % n;
        }
    }
    unreachable!()
}

fn replay(t: &Table, root: u32, seed: u32, budget: usize, depth: usize) -> u32 {
    let w = t.width;
    let weight = |s: usize, a: usize| t.table[t.edges + s * w + a];
    let mut order = (0..w).collect::<Vec<_>>();
    let paths = budget / depth;
    for j in 0..paths % w {
        let peak = order[j..]
            .iter()
            .map(|&a| weight(root as usize, a))
            .max()
            .unwrap();
        let ties = (j..w)
            .filter(|&k| weight(root as usize, order[k]) == peak)
            .collect::<Vec<_>>();
        order.swap(j, ties[sample(seed, j * depth, ties.len())]);
    }
    let mut sums = vec![0.; w];
    let mut counts = vec![0usize; w];
    for (i, &first) in order.iter().cycle().take(paths).enumerate() {
        let mut state = root as usize;
        counts[first] += 1;
        for step in 0..depth {
            let a = if step == 0 {
                first
            } else {
                let urn = (0..w)
                    .flat_map(|a| std::iter::repeat_n(a, weight(state, a) as usize))
                    .collect::<Vec<_>>();
                urn[sample(seed, i * depth + step, urn.len())]
            };
            let e = state * w + a;
            sums[first] += t.data[e];
            state = t.table[e] as usize;
        }
        sums[first] += t.data[t.edges + state];
    }
    let sign = if t.table[2 * t.edges + root as usize] == 1 {
        -1.
    } else {
        1.
    };
    let mut best = f64::NEG_INFINITY;
    let mut winner = 0;
    for a in 0..w {
        if counts[a] > 0 {
            let mean = sign * sums[a] / counts[a] as f64;
            if mean > best {
                best = mean;
                winner = a;
            }
        }
    }
    winner as u32
}

#[test]
fn both_worlds_match_independent_replay_across_lane_orders() {
    for width in [4, 32] {
        let game = world::build(width, 0);
        let t = &game.table;
        let mut starts = vec![
            (0, 0),
            (0, u32::MAX),
            (33, 0x3b26_900a),
            (game.roots as u32 - 1, 7),
        ];
        if width == 4 {
            starts.push((game.roots as u32 + 91, 47)); // player one
        }
        for (budget, depth) in [(32, 4), (32, 8), (128, 4), (128, 8), (105, 3), (11, 1)] {
            let mut expected = starts
                .iter()
                .map(|&(s, k)| replay(t, s, k, budget, depth))
                .collect::<Vec<_>>();
            assert_eq!(cpu(t, &starts, budget, depth), expected);
            starts.reverse();
            expected.reverse();
            assert_eq!(cpu(t, &starts, budget, depth), expected);
            assert_eq!(cpu(t, &starts[..1], budget, depth), expected[..1]);
        }
    }
}
