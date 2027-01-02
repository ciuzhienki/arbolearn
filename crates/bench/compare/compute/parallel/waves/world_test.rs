//! Standalone CPU checks. The independent recursion uses the mover's perspective.

mod bounds;
#[path = "../segments/kernel.rs"]
mod kernel;
#[path = "../segments/layout.rs"]
mod layout;
mod world;

use world::{World, build};

// Tiny fingerprints of the public maps for two test seeds, generated separately.
fn fingerprint(values: &[i32]) -> u64 {
    values
        .iter()
        .fold(0u64, |h, &v| h.wrapping_mul(257).wrapping_add(v as u64))
}

// Derive an edge in ticks directly from game geometry. Check the signs, weights,
// heuristic value and all root action values without using table continuations.
fn visit(
    game: &World,
    s: usize,
    memo: &mut [Option<i32>],
    rule: &impl Fn(usize, usize) -> (usize, i32, i32),
) -> i32 {
    if let Some(v) = memo[s] {
        return v;
    }
    let t = &game.table;
    let w = t.width;
    let player = usize::from(w == 4 && (s / game.roots) % 2 == 1);
    assert_eq!(t.table[2 * t.edges + s], player as u32);
    let sign = if player == 0 { 1 } else { -1 };
    let mut best = i32::MIN;
    let mut scores = Vec::with_capacity(w);
    for a in 0..w {
        let e = s * w + a;
        let (child, gain, score) = rule(s, a);
        assert_eq!(t.table[e] as usize, child);
        assert_eq!(t.data[e] * 32., f64::from(sign * gain));
        let future = visit(game, child, memo, rule);
        let value = gain + if w == 4 { -future } else { future };
        if s < game.roots {
            assert_eq!(game.q[e] * 32., f64::from(value));
        }
        best = best.max(value);
        scores.push(score);
    }
    let mut order = scores.clone();
    order.sort_unstable_by(|a, b| b.cmp(a));
    assert_eq!(t.data[t.edges + s] * 32., f64::from(sign * order[0]));
    for (a, score) in scores.iter().enumerate() {
        let rank = order.iter().position(|v| v == score).unwrap();
        let weight = if w == 4 {
            [6, 3, 2, 1][rank]
        } else {
            [32, 16, 8, 4, 2, 1][rank.min(5)]
        };
        assert_eq!(t.table[t.edges + s * w + a], weight);
    }
    memo[s] = Some(best);
    best
}

fn check(game: &World, rule: impl Fn(usize, usize) -> (usize, i32, i32)) {
    let t = &game.table;
    let w = t.width;
    let end = t.edges / w - 1;
    assert_eq!(
        (game.roots, end),
        if w == 4 { (2352, 14112) } else { (1024, 8192) }
    );
    assert_eq!(game.q.len(), game.roots * w);
    assert_eq!(game.dp_edges, end * w);
    assert!(game.dp_bytes >= 4 * (end + 1) + 8 * game.q.len());
    assert_eq!(t.table[2 * t.edges + end], 0);
    assert_eq!(t.data[t.edges + end], 0.);
    for e in end * w..t.edges {
        assert_eq!(
            (t.table[e], t.table[t.edges + e], t.data[e]),
            (end as u32, 1, 0.)
        );
    }
    for row in t.table[t.edges..2 * t.edges].chunks_exact(w) {
        assert!(row.iter().all(|&w| w > 0));
        assert!(2 * row.iter().max().unwrap() <= row.iter().sum::<u32>());
    }
    let mut memo = vec![None; end + 1];
    memo[end] = Some(0);
    for root in 0..game.roots {
        visit(game, root, &mut memo, &rule);
    }
    assert!(memo.iter().all(Option::is_some));
    eprintln!(
        "width={w} table_ns={} dp_ns={} dp_edges={} dp_bytes={}",
        game.table_ns, game.dp_ns, game.dp_edges, game.dp_bytes
    );
}

#[test]
fn tag_matches_independent_negamax() {
    // Explicit ordered pairs avoid relying on the generator's diagonal skip.
    let mut pairs = vec![];
    let mut code = [[usize::MAX; 49]; 49];
    for (i, row) in code.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            if i != j {
                *cell = pairs.len();
                pairs.push((i, j));
            }
        }
    }
    let next = |p: usize, a: usize| {
        let (dx, dy) = [(0, -1), (1, 0), (0, 1), (-1, 0)][a];
        let x = (p as i32 % 7 + dx).rem_euclid(7);
        let y = (p as i32 / 7 + dy).rem_euclid(7);
        (7 * y + x) as usize
    };
    for (seed, id) in [
        (0, 0xa5df_b537_3d10_8abf),
        (u32::MAX, 0x4781_fa0f_13ba_f2a0),
    ] {
        let game = build(4, seed);
        // Recover each tile from one westward non-capture.
        let land: Vec<_> = (0..49)
            .map(|p| {
                let root = code[next(p, 1)][next(p, 2)];
                (32. * game.table.data[4 * root + 3]) as i32
            })
            .collect();
        assert_eq!(fingerprint(&land), id);
        check(&game, |s, a| {
            let turn = s / pairs.len();
            let (mover, other) = pairs[s % pairs.len()];
            let p = next(mover, a);
            let gain = land[p] + 16 * i32::from(p == other);
            if p == other || turn == 5 {
                return (14112, gain, gain);
            }
            let reply = if (0..4).any(|b| next(other, b) == p) {
                land[p] + 16
            } else {
                6 * i32::from((5 - turn) % 2 == 1)
            };
            (
                (turn + 1) * pairs.len() + code[other][p],
                gain,
                gain - reply,
            )
        });
    }
}

#[test]
fn stations_matches_independent_optimal_route() {
    // Enumerate copies of the destination in a nine-board tiling.
    let mut dist = [[0i32; 32]; 32];
    for (i, row) in dist.iter_mut().enumerate() {
        for (j, d) in row.iter_mut().enumerate() {
            let x = i as i32 % 8 - j as i32 % 8;
            let y = i as i32 / 8 - j as i32 / 8;
            *d = 99;
            for u in [-8, 0, 8] {
                for v in [-4, 0, 4] {
                    *d = (*d).min((x + u).abs() + (y + v).abs());
                }
            }
        }
    }
    for (seed, id) in [
        (0, 0xc34d_5dd4_173f_a7e6),
        (u32::MAX, 0x6171_928a_2558_1ce5),
    ] {
        let game = build(32, seed);
        // Recover fares on trips of distance one with zero revisit charge.
        let fares: Vec<_> = (0..256)
            .map(|i| {
                let dest = i % 32;
                let s = (i / 32) * 1024 + (dest ^ 4) * 32 + (dest ^ 1);
                (32. * game.table.data[s * 32 + dest]) as i32 + 10
            })
            .collect();
        assert_eq!(fingerprint(&fares), id);
        check(&game, |s, a| {
            let t = s >> 10;
            let from = s & 31;
            let old = (s >> 5) & 31;
            let charge = [6, 4, 2, 0, 0, 0, 0][dist[old][a] as usize];
            let fee = 8 + charge + 4 * i32::from(a == from) + 2 * dist[from][a];
            let gain = fares[t * 32 + a] - fee;
            let child = if t == 7 {
                8192
            } else {
                ((t + 1) << 10) | (from << 5) | a
            };
            (child, gain, gain)
        });
    }
}

#[test]
fn bounded_smoke_with_distinct_roots() {
    for width in [4, 32] {
        let game = build(width, 0);
        let t = &game.table;
        let starts = [
            (0, 1),
            (game.roots as u32 / 2, 2),
            (game.roots as u32 - 1, 3),
        ];
        for (budget, limit) in [(32, 5), (128, 7)] {
            let height = bounds::height(t, budget);
            assert!(height <= limit);
            let mut buf = layout::Buffer::new(width, budget, &starts);
            buf.cpu(t, 1.);
            for lane in 0..starts.len() {
                let out = buf.output(t, lane);
                assert!(out.depth <= height);
                assert!(out.value.is_finite());
                assert_eq!(out.counts.iter().sum::<u32>(), budget as u32);
                assert!(out.policy[out.action] > 0.);
            }
        }
    }
}
