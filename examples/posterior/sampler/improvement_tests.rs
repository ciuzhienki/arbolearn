use super::{Group, Plan, Stages};
use arbolearn::rng::Rng;
use std::collections::BTreeSet;

fn csv<T: std::fmt::Display>(it: impl Iterator<Item = T>) -> String {
    it.map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

fn check(p: &[u64], low: u64, high: u64, m: &[u64], order: &[usize]) {
    let d = order.len();
    let plan = Plan {
        size: p.len(),
        low,
        high,
        total: p.iter().sum(),
        prior: order.iter().map(|&i| p[i]).collect(),
        needs: order.to_vec(),
        rows: Vec::new(),
    };
    let paid = order.iter().map(|&i| m[i]).collect::<Vec<_>>();
    let mut out = vec![0.; p.len()];
    for (slot, &i) in order.iter().enumerate() {
        let mut q = vec![0.; d];
        q[slot] = 1.;
        let stages = Stages::new(&plan, &paid, &q).unwrap();
        let mut bins = vec![Group::default(); stages.groups.count_ones() as usize];
        let path: Vec<_> = (0..d).collect();
        out[i] = stages
            .order(path.iter(), &mut vec![0; d], 1, &mut bins)
            .unwrap();
    }
    let l1 = out.iter().map(|x| x.abs()).sum::<f64>();
    assert!(out.iter().sum::<f64>().abs() < 1e-12);
    assert!(l1 <= 2. * (high - low) as f64 / high as f64 + 1e-12);
    if std::env::var_os("ARBOLEARN_STAGES_ORACLE").is_none() {
        return;
    }
    println!(
        "STAGES {low} {high} {} {} {} {}",
        csv(p.iter()),
        csv(m.iter()),
        csv(order.iter()),
        csv(out.iter())
    );
}

#[test]
fn conditional_increments() {
    let top = u64::MAX;
    let cases: &[(&[u64], u64, u64, &[u64])] = &[
        (&[8, 1, 10], 1, 3, &[2, 3, 1]),
        (&[1, 1, 1], 50, 100, &[50, 51, 51]),
        (&[1, 1, 1], 1, 10, &[1, 1, 10]),
        (&[4, 5, 1, 2], 2, 32, &[2, 3, 8, 17]),
        (&[1, 1, 1, top - 3], 1, top, &[top, 1, top - 1, 1]),
        (&[top - 3, 1, 1, 1], 1, top, &[1, top, top / 2, 2]),
        (
            &[2, 1, top - 4, 1],
            top - 1,
            top,
            &[top, top - 1, top, top - 1],
        ),
        (&[1, top / 2, top / 2], 1, top, &[1, top - 1, top]),
    ];
    println!();
    for &(p, l, h, m) in cases {
        let n = p.len();
        let mut tested = BTreeSet::new();
        for word in 0..n.pow(n as u32) {
            let mut digits = word;
            let mut order = Vec::new();
            for _ in 0..n {
                let i = digits % n;
                digits /= n;
                if !order.contains(&i) {
                    order.push(i);
                }
            }
            if tested.insert(order.clone()) {
                check(p, l, h, m, &order);
            }
        }
        assert_eq!(tested.len(), if n == 3 { 15 } else { 64 });
    }
}

#[test]
fn gain_validation_and_constants() {
    let mut rng = Rng::new(5);
    for k in 1..=5 {
        let plan = Plan::draw(&[3, 4, 1, 3], 2, 7, k, &mut || rng.next_u64()).unwrap();
        let d = plan.needs().len();
        let m = vec![4; d];
        let q = vec![-0.5; d];
        let result = plan.improvement(&m, &q);
        if k != 4 {
            assert!(result.is_err());
            continue;
        }
        assert_eq!(result, Ok(0.));
        for offsets in [&[][..], &[4], &[1, 1]] {
            assert!(plan.improvement_on(&m, &q, offsets).is_err());
        }
        assert!(plan.improvement(&m, &vec![f64::NAN; d]).is_err());
        assert!(plan.improvement(&m, &[]).is_err());
        assert!(plan.improvement(&vec![1; d], &q).is_err());
        assert!(plan.improvement(&vec![8; d], &q).is_err());
        assert!(plan.improvement(&[], &q).is_err());
    }
}

#[test]
fn all_bins_and_tied_values() {
    let m = (0..64).map(|k| u64::MAX >> k).collect::<Vec<_>>();
    let p = vec![1; 64];
    let mut rng = Rng::new(83);
    let plan = Plan::draw(&p, 1, u64::MAX, 4, &mut || rng.next_u64()).unwrap();
    assert_eq!(plan.needs(), (0..64).collect::<Vec<_>>());
    let q = (0..64).map(|k| 1. - k as f64 / 32.).collect::<Vec<_>>();
    assert_eq!(plan.improvement(&m, &[0.25; 64]), Ok(0.));
    assert_eq!(plan.improvement(&[27; 64], &q), Ok(0.));
    let value = plan.improvement(&m, &q).unwrap();
    assert!(value > 0. && value <= 2.);
    let down = q.iter().map(|&s| -s).collect::<Vec<_>>();
    assert_eq!(plan.improvement(&m, &down), Ok(-value));
}

#[test]
fn tiny_scores_survive_normalization_of_rare_orders() {
    let high = u64::MAX;
    let low = high - 1;
    let plan = Plan {
        size: 2,
        low,
        high,
        total: 2,
        prior: vec![1, 1],
        needs: vec![0, 1],
        rows: vec![vec![0], vec![0], vec![1], vec![1]],
    };
    // With only two labels, the singleton orders give zero. Either full order gets the whole expected gain divided by the coverage probability.
    let covered = 1. - 2. * 0.5_f64.powi(4);
    for exp in [0, -300, -820, -900] {
        let score = 2f64.powi(exp);
        let want = score / (2. * (2. * high as f64 - 1.) * covered);
        let got = plan.improvement(&[low, high], &[0., score]).unwrap();
        assert!(
            want.is_normal() && (got / want - 1.).abs() < 1e-13,
            "{got} vs {want}"
        );
    }
}

#[test]
fn opposite_orders_can_cancel_below_relative_precision() {
    let plan = Plan {
        size: 3,
        total: 3,
        low: 1,
        high: 7,
        prior: vec![1; 3],
        needs: vec![0, 1, 2],
        rows: vec![vec![0], vec![1], vec![2], vec![2]],
    };
    let q = [0., 0.5f64.next_up(), 1.];
    let value = plan.improvement(&[7, 4, 7], &q).unwrap();
    let expected = -(46_604_955. / 417_942_448.) * 2f64.powi(-53);
    println!("Opposing orders {value:e} against {expected:e}");
    assert!((value - expected).abs() < 1e-15);
}
