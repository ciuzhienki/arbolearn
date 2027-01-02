//! Exhaust the small integer choices and compare the new and old endpoints.

use super::{Pair, Plan, product};
use arbolearn::rng::Rng;

fn all(mut k: u64, bound: u64) -> [u64; 3] {
    std::array::from_fn(|_| {
        let i = 1 + k % bound;
        k /= bound;
        i
    })
}

#[test]
fn every_transfer_preserves_the_posterior_and_reduces_paired_error() {
    for code in 0..4u64.pow(3) {
        let m = all(code, 4);
        for prior in 0..3u64.pow(3) {
            let p = all(prior, 3);
            let total: u64 = p.iter().sum();
            let z: u128 = p.iter().zip(&m).map(|(&a, &b)| product(a, b)).sum();
            let mut result = [0; 3];
            let q = [0.5, -1., 0.75];
            let mut mean = 0.;
            let mut second = [0.; 4];
            for i in 0..3 {
                for j in 0..3 {
                    let pair = Pair::new(i, j, &m, 4).unwrap();
                    let mass = product(p[i], p[j]) * pair.forward
                        + if i == j { product(p[i], m[i]) * z } else { 0 };
                    if mass == 0 {
                        continue;
                    }
                    let bound = if pair.forward > pair.reverse && pair.reverse != 0 {
                        pair.forward
                    } else {
                        1
                    };
                    let mut counts = [0; 3];
                    let mut transferred = 0.;
                    assert_eq!(mass % bound, 0);
                    for digit in 0..bound {
                        let k = pair.sample(&mut |limit| {
                            assert_eq!(limit, bound);
                            digit
                        });
                        assert!(m[k] >= m[i]);
                        result[k] += mass / bound;
                        counts[k] += 1;
                        let change = q[k] - q[i];
                        transferred += change / bound as f64;
                        second[1] += change * change * (mass / bound) as f64;
                    }
                    for (k, n) in counts.into_iter().enumerate() {
                        assert_eq!(pair.probability(k), n as f64 / bound as f64);
                    }
                    let gain = pair.gain(&q).unwrap();
                    mean += gain * mass as f64;
                    second[0] += (q[j] - q[i]).powi(2) * mass as f64;
                    second[2] += transferred.powi(2) * mass as f64;
                    second[3] += gain.powi(2) * mass as f64;
                }
            }
            let mut wanted = 0.;
            for i in 0..3 {
                assert_eq!(result[i], product(p[i], m[i]) * product(total, 4));
                wanted +=
                    q[i] * (product(p[i], m[i]) as f64 / z as f64 - p[i] as f64 / total as f64);
            }
            assert!((mean / (product(total, 4) * z) as f64 - wanted).abs() < 1e-14);
            assert!(second.windows(2).all(|v| v[0] + 1e-10 >= v[1]));
        }
    }
}

#[test]
fn every_paid_subset_preserves_its_mass() {
    for code in 0..4u64.pow(3) {
        let m = all(code, 4);
        for prior in 0..3u64.pow(3) {
            let p = all(prior, 3);
            let total: u64 = p.iter().sum();
            for subset in 1..8 {
                let ids: Vec<_> = (0..3).filter(|i| subset & (1 << i) != 0).collect();
                let plan = Plan {
                    size: 3,
                    total,
                    prior: ids.iter().map(|&i| p[i]).collect(),
                    needs: ids,
                    rows: Vec::new(),
                    low: 1,
                    high: 4,
                };
                let paid = plan.needs().iter().map(|&i| m[i]).collect::<Vec<_>>();
                let policy = plan.redistribute(&p, &paid).unwrap();
                let mut counts = [0; 3];
                for first in 0..u128::from(total) {
                    for rank in 0..policy.weight {
                        let mut tape = vec![(policy.weight, rank), (u128::from(total), first)];
                        let (i, k) = policy
                            .sample(&mut |bound| {
                                let (expected, digit) = tape.pop().unwrap();
                                assert_eq!(bound, expected);
                                digit
                            })
                            .unwrap();
                        assert!(m[k] >= m[i]);
                        assert_eq!(tape.is_empty(), plan.needs().contains(&i));
                        if !tape.is_empty() {
                            assert_eq!(i, k);
                        }
                        counts[k] += 1;
                    }
                }
                for i in 0..3 {
                    let expected = if plan.needs().contains(&i) {
                        product(p[i], m[i]) * u128::from(policy.count)
                    } else {
                        u128::from(p[i]) * policy.weight
                    };
                    assert_eq!(counts[i], expected);
                    let observed = counts[i] as f64 / (policy.weight * u128::from(total)) as f64;
                    assert!((policy.probability(i).unwrap() - observed).abs() < 2e-16);
                }
                assert_eq!(policy.probability(3), None);
            }
        }
    }
}

#[test]
fn zero_support_and_extreme_products_stay_distinct() {
    let top = u64::MAX;
    let k = top / 2;
    for m in [
        [top, top],
        [1, top],
        [k, k + 1],
        [k + 1, k],
        [top - 2, top - 1],
        [1, 1],
    ] {
        let pair = Pair::new(0, 1, &m, top).unwrap();
        assert!(pair.forward + pair.reverse <= product(top, top));
        let probs = [pair.probability(0), pair.probability(1)];
        assert_eq!(probs[1] > 0., m[1] > m[0]);
        assert_eq!(probs[0] == 0., m[1] == top && m[1] > m[0]);
        assert!((probs[0] + probs[1] - 1.).abs() < 1e-15);
        assert_eq!(pair.probability(2), 0.);
        assert_eq!(pair.gain(&[0.]), None);
        assert_eq!(pair.gain(&[0., f64::NAN]), None);
        let calc = pair.gain(&[-1., 1.]).unwrap();
        assert_eq!(calc > 0., m[1] > m[0]);
        assert_eq!(calc < 0., m[1] < m[0]);
    }
}

#[test]
fn pairing_keeps_all_ordinary_winners_and_the_stream() {
    let top = u64::MAX;
    for (p, high) in [
        (vec![1, 2, 3], 8),
        (vec![top - 7, 2, 4, 1], top),
        (vec![1; 32], top),
        (vec![33; 129], 7),
    ] {
        for seed in 0..16 {
            let mut rng = Rng::new(seed);
            let mut old = rng.clone();
            let a = Plan::draw(&p, 1, high, 4, &mut || rng.next_u64()).unwrap();
            let b = Plan::draw(&p, 1, high, 4, &mut || old.next_u64()).unwrap();
            let m = a
                .needs()
                .iter()
                .map(|&i| if i % 2 == 0 { high } else { 1 })
                .collect::<Vec<_>>();
            let first: Vec<_> = a.lists().iter().map(|row| row[0]).collect();
            let original = b.finish(&m, &mut || old.next_u64()).unwrap();
            let pairs = a.paired(&m, &mut || rng.next_u64()).unwrap();
            assert_eq!(old, rng);
            for (j, pair) in pairs.iter().enumerate() {
                assert_eq!(first[j], pair.first());
                assert_eq!(original[j], pair.winner());
                let slot = pair.play(&mut || rng.next_u64());
                assert!(pair.probability(slot) > 0.);
                assert!(m[slot] >= m[first[j]]);
            }
        }
    }
}

#[test]
fn reject_bad_inputs_before_taking_final_digits() {
    let mut rng = Rng::new(2);
    let plan = Plan::draw(&[1, 2], 1, 4, 4, &mut || rng.next_u64()).unwrap();
    let valid = vec![2; plan.needs().len()];
    assert!(plan.redistribute(&[2, 1], &valid).is_err());
    assert!(plan.redistribute(&[1, 2], &[]).is_err());
    assert!(plan.redistribute(&[1, u64::MAX], &valid).is_err());
    assert!(plan.redistribute(&[1, 2], &vec![5; valid.len()]).is_err());
    assert!(
        plan.paired(&[], &mut || panic!("unnecessary digit"))
            .is_err()
    );
}
