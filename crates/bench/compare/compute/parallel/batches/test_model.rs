//! Development checks on small graphs with public constants.
mod direct;
mod model;
#[path = "../factor/packed.rs"]
#[allow(dead_code)]
mod packed;

use direct::{Direct, Scan, denominator};
use model::{Model, Spec, Variant};
use packed::Rule;

fn sample(roots: usize, width: usize, horizon: usize, variant: Variant) -> Spec {
    Spec {
        roots,
        width,
        horizon,
        seed: 0x1357_2468_1234_abcd,
        variant,
    }
}

fn certify(spec: Spec) {
    let g = Model::new(spec).unwrap();
    let rows = g.rows();
    let packed = rows.pack().unwrap();
    let result = packed.solve(Rule::Max).unwrap();
    let mut full = Direct::new(&g);
    full.solve(&g, Scan::Full);
    assert_eq!(full.actions, rows.actions.len());
    assert_eq!(full.branches, rows.outcomes.len());
    let mut sparse = Direct::new(&g);
    sparse.values.fill(i64::MAX);
    sparse.solve(&g, Scan::Breakpoints);
    assert_eq!(full.values, sparse.values);
    assert_eq!(full.slots, sparse.slots);
    let reduced = sparse.actions - (full.actions - spec.roots * spec.width);
    let cap = if spec.horizon == 1 { 4 } else { 32 };
    assert!(reduced <= cap * spec.roots);
    assert!(sparse.branches < full.branches);
    let mut reachable = vec![false; rows.states.len()];
    reachable[..spec.roots].fill(true);
    let mut a = 0;
    let mut e = 0;
    for (depth, pair) in g.levels.windows(2).enumerate() {
        let scale = denominator(&g, spec.horizon - depth) as f64;
        for i in pair[0]..pair[1] {
            assert!(reachable[i]);
            assert_eq!(full.values[i] as f64, result.values[i] * scale);
            assert_eq!(full.slots[i] as isize, result.best[i]);
            let first = a;
            while a < rows.states[i].3 {
                assert!(rows.actions[a].0 >= 1.);
                assert_eq!(
                    full.action_q(&g, depth, i, a - first) as f64,
                    result.q[a] * scale
                );
                let mut mass = 0.;
                while e < rows.actions[a].1 {
                    let (weight, reward, discount, j) = rows.outcomes[e];
                    assert!(weight > 0. && reward.abs() <= 0.75);
                    assert_eq!(discount, if depth + 1 == spec.horizon { 0. } else { 0.875 });
                    mass += weight;
                    reachable[j] = true;
                    e += 1;
                }
                assert_eq!(mass, 4.);
                a += 1;
            }
        }
    }
    assert!(reachable.iter().all(|&x| x));
    assert_eq!(e, rows.outcomes.len());
}

#[test]
fn exact_and_pruned_solutions() {
    for roots in [1, 7, 64] {
        for width in [65, 257] {
            for horizon in [1, 3, 8] {
                for variant in [Variant::Base, Variant::Mirror] {
                    certify(sample(roots, width, horizon, variant));
                }
            }
        }
    }
}

#[test]
fn breakpoint_boundaries() {
    for seed in 0..32 {
        for width in [65, 257] {
            for variant in [Variant::Base, Variant::Mirror] {
                let mut spec = sample(5, width, 4, variant);
                spec.seed = 64 * seed;
                certify(spec);
            }
        }
    }
}

#[test]
fn independent_controls() {
    let geometry = |v| sample(11, 257, 8, v);
    let rows = |v| Model::new(geometry(v)).unwrap().rows();
    let base = rows(Variant::Base);
    let shifted = rows(Variant::Shift);
    let split = rows(Variant::Split);
    let mirror = rows(Variant::Mirror);
    assert_eq!(base.states, shifted.states);
    assert_eq!(base.outcomes, shifted.outcomes);
    assert_eq!(base.levels, shifted.levels);
    assert_ne!(base.actions, shifted.actions);
    assert_eq!(base.states, split.states);
    assert_eq!(base.outcomes, split.outcomes);
    assert_eq!(base.actions, split.actions);
    assert!(split.levels.len() > base.levels.len());
    let original = Model::new(geometry(Variant::Base)).unwrap();
    let reversed = Model::new(geometry(Variant::Mirror)).unwrap();
    let g = base.pack().unwrap();
    for rule in [Rule::Prior, Rule::Max, Rule::Forward] {
        let x = g.solve(rule).unwrap();
        let y = shifted.pack().unwrap().solve(rule).unwrap();
        let z = split.pack().unwrap().solve(rule).unwrap();
        assert_eq!(x, z);
        if rule == Rule::Max {
            assert_eq!(x, y);
        } else {
            assert_ne!(x.policy, y.policy);
        }
        let backwards = mirror.pack().unwrap().solve(rule).unwrap();
        let mut start = 0;
        for (i, &(_, _, _, end)) in base.states.iter().enumerate() {
            assert!((x.values[i] - backwards.values[i]).abs() <= 1e-14);
            for (v, w) in x.q[start..end]
                .iter()
                .zip(backwards.q[start..end].iter().rev())
            {
                assert!((v - w).abs() <= 1e-14);
            }
            if start < end {
                let n = end - start;
                let k = x.best[i] as usize;
                let j = backwards.best[i] as usize;
                let a = x.mode[i] as usize;
                let b = backwards.mode[i] as usize;
                for (ids, values) in [
                    (x.best[i], &x.q),
                    (backwards.best[i], &backwards.q),
                    (x.mode[i], &x.policy),
                    (backwards.mode[i], &backwards.policy),
                ] {
                    let row = &values[start..end];
                    let peak = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    assert_eq!(ids as usize, row.iter().position(|&z| z == peak).unwrap());
                }
                for slot in 0..n {
                    assert_eq!(original.target(i, slot), reversed.target(i, n - 1 - slot));
                }
                let tied = k != n - 1 - j;
                if tied {
                    assert!((x.q[start + k] - x.q[end - 1 - j]).abs() <= 1e-14);
                }
                if rule == Rule::Max && tied {
                    assert_eq!((a, b), (k, j));
                    assert_eq!(x.q[start + k], x.q[end - 1 - j]);
                } else {
                    for z in 0..n {
                        assert!(
                            (x.policy[start + z] - backwards.policy[end - 1 - z]).abs() <= 1e-14
                        );
                    }
                    assert!((x.policy[start + a] - x.policy[end - 1 - b]).abs() <= 1e-14);
                }
            }
            start = end;
        }
    }
}

#[test]
fn input_domain() {
    for (n, w, h) in [
        (0, 65, 1),
        (1, 66, 1),
        (3, 257, 0),
        (3, 65, 9),
        (4097, 65, 1),
    ] {
        assert!(Model::new(sample(n, w, h, Variant::Base)).is_err());
    }
}

#[test]
fn flat_interval_has_two_correct_first_actions() {
    for (variant, quantity) in [(Variant::Base, 10), (Variant::Mirror, 50)] {
        let mut model = Model::new(sample(1, 65, 1, variant)).unwrap();
        let store = &mut model.stores[0];
        store.price = 9;
        store.cost = 5;
        for (event, demand) in store.demand.iter_mut().zip([10, 50]) {
            event.mass = 2;
            event.amount = demand;
        }
        let mut direct = Direct::new(&model);
        direct.solve(&model, Scan::Breakpoints);
        assert_eq!(model.target(0, direct.slots[0]), quantity);
        let row = model.rows().pack().unwrap().solve(Rule::Max).unwrap();
        assert_eq!(row.best[0], direct.slots[0] as isize);
        assert_eq!(row.q.iter().filter(|&&x| x == row.values[0]).count(), 41);
    }
}

#[test]
fn two_days_by_hand() {
    let mut spec = sample(1, 65, 2, Variant::Base);
    spec.seed = 0;
    let mut g = Model::new(spec).unwrap();
    assert_eq!(g.levels, [0, 1, 9]);
    let first = g.stores[0];
    assert_eq!((first.price, first.cost), (9, 3));
    assert_eq!((first.demand[0].mass, first.demand[0].amount), (4, 4));
    assert_eq!(first.demand[0].regime, 1);
    for b in 0..8 {
        let store = &mut g.stores[1 + b];
        assert_eq!(store.stock, 8 * b);
        assert_eq!(g.lookup[1][8 + b], 1 + b);
        store.price = 9;
        store.cost = 3;
        store.demand[0].mass = 4;
        store.demand[0].amount = 8;
        store.demand[1].mass = 0;
    }
    let rows = g.rows();
    assert_eq!(rows.outcomes[4], (4., 24. / 1024., 0.875, 1));
    assert_eq!(rows.outcomes[12], (4., -8. / 1024., 0.875, 2));
    let r = rows.pack().unwrap().solve(Rule::Max).unwrap();
    assert_eq!(r.values[1], 48. / 1024.);
    assert_eq!(r.values[2], 72. / 1024.);
    assert_eq!(r.q[12], 55. / 1024.);
    assert_eq!(r.best[0], 4);
    assert_eq!(r.values[0], 66. / 1024.);
    for scan in [Scan::Full, Scan::Breakpoints] {
        let mut dp = Direct::new(&g);
        dp.solve(&g, scan);
        assert_eq!((dp.values[0], dp.slots[0]), (8448, 4));
    }
}
