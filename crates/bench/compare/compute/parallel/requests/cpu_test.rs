use super::*;

// Independent fixtures from waves/oracle.py on map 817. Hash every integer score and the first maximizing actions in root order with 64-bit FNV-1a.
fn digest(items: impl IntoIterator<Item = i32>) -> u64 {
    items
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .fold(0xcbf29ce484222325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
}

#[test]
fn public_scores_and_first_maxima() {
    for (width, q_hash, best_hash, local_hash, one_hash) in [
        (
            4,
            0xc6a2a37255716775,
            0x3a47d0a64bb31107,
            0x817764e87415d3e5,
            0xb14d8d9756dd76d7,
        ),
        (
            32,
            0x8518f25c66d128d6,
            0xdd5b96e143f97cef,
            0x93341c9dc32cd87d,
            0x906d81b943950f87,
        ),
    ] {
        let t = generate(width, 817);
        let (roots, _) = shape(width);
        let starts: Vec<_> = (0..roots as u32).map(|s| (s, 0)).collect();
        let mut scores = vec![0; width * roots];
        let best = backward(&t, |i, v| scores[i] = v);
        assert_eq!(digest(scores), q_hash);
        assert_eq!(digest(best.into_iter().map(|v| v as i32)), best_hash);
        assert_eq!(
            digest((0..width * roots).map(|e| (32. * estimate(&t, e)) as i32)),
            local_hash
        );
        assert_eq!(
            digest(one(&t, &starts).into_iter().map(|a| a as i32)),
            one_hash
        );
        assert_eq!(table_bytes(width), 4 * t.table.len() + 8 * t.data.len());
        assert_eq!(exact_bytes(width), 4 * (t.edges / width + roots));
    }
}

#[test]
fn all_forced_actions_match_reference() {
    for seed in [0, 817, u32::MAX] {
        for width in [4, 32] {
            let t = generate(width, seed);
            let reference = world::build(width, seed);
            assert_eq!(reference.table.table, t.table);
            assert!(
                reference
                    .table
                    .data
                    .iter()
                    .zip(&t.data)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
            let mut scores = vec![i32::MIN; reference.q.len()];
            let result = backward(&t, |i, v| scores[i] = v);
            assert_eq!(result, exact(&t));
            assert!(
                reference
                    .q
                    .iter()
                    .zip(scores)
                    .all(|(&x, y)| x * 32. == f64::from(y))
            );
            if width == 32 {
                let mut checked = 0;
                let all = fares(seed, &[true; 32], 0..1024, |i, v| {
                    assert_eq!(i, checked);
                    assert_eq!(f64::from(v), 32. * reference.q[i]);
                    checked += 1;
                });
                assert_eq!(checked, reference.q.len());
                assert_eq!(all, result);
                assert_eq!(all, lazy(seed));
                for n in [1, 64, 1024] {
                    let rows = request(width, n, seed, 3);
                    assert_eq!(subset(seed, &rows), choose(&all, &rows));
                }
            }
        }
    }
}

// The recursive reference places individual quota points and uses bisection.
#[test]
fn fresh_and_resident_match_both_request_streams() {
    for (width, budget, roots, expected) in [
        (
            4,
            32,
            [1129, 224],
            [
                (2, 0.022125727429292457, 0.88875519265567),
                (2, -0.04393792187248044, 0.5180083775768063),
            ],
        ),
        (
            4,
            128,
            [1129, 224],
            [
                (2, 0.022584258602299363, 0.9136005435065115),
                (3, -0.03344178108592054, 0.49091466442770676),
            ],
        ),
        (
            32,
            32,
            [491, 97],
            [
                (18, 0.17803920189521866, 0.5951195893922729),
                (7, 0.18160669343659977, 0.8374864388642363),
            ],
        ),
        (
            32,
            128,
            [491, 97],
            [
                (28, 0.21957483383225812, 0.7953328559254427),
                (7, 0.24974671139618257, 0.9388061168058047),
            ],
        ),
    ] {
        let t = generate(width, 817);
        let mut tree = Tree::new(width, 64, budget);
        for group in [0, 1, 0] {
            let starts = request(width, 64, 817, group);
            assert_eq!(starts[0], (roots[group], [1393184920, 3553707272][group]));
            let out = tree.run(&t, &starts);
            assert_eq!(out, k(&t, &starts, budget));
            let fresh = solve(&t, &starts, budget);
            assert_eq!(tree.0.roots, fresh.roots);
            assert_eq!(tree.0.tree, fresh.tree);
            assert_eq!(tree.0.values, fresh.values);
            assert_eq!(tree.0.policies, fresh.policies);
            for (lane, &action) in out.iter().enumerate() {
                assert_eq!(action as usize, fresh.output(&t, lane).action);
            }
            let (a, v, prob) = expected[group];
            assert_eq!(out[0], a);
            assert!((fresh.values[0] - v).abs() < 1e-12);
            assert!((fresh.policies[a as usize * 64] - prob).abs() < 1e-12);
            let bytes = 4 * (fresh.roots.len() + fresh.tree.len())
                + 8 * (fresh.values.len() + fresh.policies.len());
            assert_eq!(bytes, k_bytes(width, budget, 64));
        }
    }
}
