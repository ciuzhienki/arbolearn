use super::{Plan, Readout, Trace};
use arbolearn::rng::Rng;
use std::collections::BTreeSet;

fn line<I: std::fmt::Display>(items: impl IntoIterator<Item = I>) -> String {
    items
        .into_iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn check_order(p: &[u64], low: u64, high: u64, mult: &[u64], order: &[usize]) {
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
    let m = order.iter().map(|&i| mult[i]).collect::<Vec<_>>();
    let scores = vec![1.; d];
    let read = Readout::new(plan.total, low, high, &plan.prior, &m, &scores);
    let mut trace = Trace::new(&plan);
    let slots = (0..d).collect::<Vec<_>>();
    let mut seen = vec![0; d];
    // Trace assigns each of eight orientations one eighth of the output. Repeat one order for the rational comparison.
    for epoch in 1..=8 {
        let value = read
            .ordered(slots.iter(), &mut seen, epoch, Some(&mut trace))
            .unwrap();
        assert!((value - 1.).abs() < 1e-12);
    }
    let result = trace.target(1.);
    let mut y = p
        .iter()
        .map(|&z| z as f64 * result.factor())
        .collect::<Vec<_>>();
    for (i, x) in result.replacements() {
        y[i] = x;
    }
    assert!((y.iter().sum::<f64>() - 1.).abs() < 1e-12);
    if high == u64::MAX && p.last() == Some(&(u64::MAX - 6)) && order == [0, 1] && mult[0] == high {
        // One integer unit of allowance remains. Dropping it changes the unpaid mass by more than 0.13.
        assert!((y[3] - 31. / 38.).abs() < 1e-12);
    }
    let negative = y.iter().map(|x| (-x).max(0.)).sum::<f64>();
    assert!(negative <= (high - low) as f64 / high as f64 + 1e-12);
    if std::env::var_os("ARBOLEARN_GRADIENT_ORACLE").is_some() {
        println!(
            "SIGNED {low} {high} {} {} {} {}",
            line(p),
            line(order),
            line(m),
            line(y)
        );
    }
}

#[test]
fn signed_orders() {
    let top = u64::MAX;
    let cases: &[(&[u64], u64, u64, &[u64])] = &[
        (&[1], 1, 2, &[2]),
        (&[7, 1], 1, 2, &[2, 1]),
        (&[1, 2, 1], 1, 3, &[3, 1, 2]),
        (&[1, 1, 1, 1], 1, 3, &[3, 3, 1, 1]),
        (&[4, 1, 7, 2], 3, 19, &[19, 8, 4, 3]),
        (&[top - 4, 1, 2, 1], 1, top, &[1, top, top / 2, 1]),
        (
            &[1, 2, top - 4, 1],
            top - 1,
            top,
            &[top, top - 1, top, top - 1],
        ),
        (&[2, 1, 3, top - 6], 1, top, &[top, 2, 1, top - 1]),
        (&[2, 1, 3, top - 6], 1, top, &[top - 1, 1, 2, top / 4]),
        (&[2, 1, 4, top - 7], 1, top, &[top - 7, top - 8, 1, 5]),
        (&[1, 2, 4, 8], 1, 8, &[8, 7, 1, 3]),
    ];
    println!();
    for &(p, l, h, m) in cases {
        let mut orders = BTreeSet::new();
        let n = p.len();
        for code in 0..n.pow(n as u32) {
            let mut order = Vec::new();
            for i in 0..n {
                let slot = (code / n.pow(i as u32)) % n;
                if !order.contains(&slot) {
                    order.push(slot);
                }
            }
            if orders.insert(order.clone()) {
                check_order(p, l, h, m, &order);
            }
        }
    }
    // The last action dominates the prior but is never paid. The last discoveries exhaust the allowance.
    let mut p = [1; 17];
    p[16] = 1_000_000;
    let mut m = [1; 17];
    m[..8].fill(2);
    check_order(&p, 1, 2, &m, &(0..16).collect::<Vec<_>>());
}

#[test]
fn one_packet_keeps_the_scalar_and_stream() {
    let top = u64::MAX;
    for &(n, low, high) in &[
        (1, 4, 43),
        (13, 1, 4),
        (20, 1, top),
        (255, top - 4, top),
        (362, 6_171_993, 45_605_201),
    ] {
        let mut rng = Rng::new(3);
        for run in 0..48 {
            let mut p: Vec<_> = (0..n).map(|_| 1 + rng.next_u64() % 1000).collect();
            if run % 2 == 1 {
                p[n - 1] += top - p.iter().sum::<u64>();
            }
            let mut check = rng.clone();
            let plan = Plan::draw(&p, low, high, 4, &mut || rng.next_u64()).unwrap();
            let original = Plan::draw(&p, low, high, 4, &mut || check.next_u64()).unwrap();
            let paid = plan.needs();
            let m = paid
                .iter()
                .map(|&i| match (i + run) % 3 {
                    0 => low,
                    1 => high,
                    _ => low + (high - low) / 2,
                })
                .collect::<Vec<_>>();
            let q = paid
                .iter()
                .map(|&i| (i % 7) as f64 / 3. - 1.)
                .collect::<Vec<_>>();
            let y = plan.training(&m, &q).unwrap();
            assert_eq!(y.value.to_bits(), original.value(&m, &q).unwrap().to_bits());
            let student = vec![1. / n as f64; n];
            let g = y.logit_gradient(&p, &student).unwrap();
            assert!(g.iter().sum::<f64>().abs() < 1e-11);
            let negative = g
                .iter()
                .zip(&student)
                .map(|(a, b)| (a - b).max(0.))
                .sum::<f64>();
            assert!(negative <= (high - low) as f64 / high as f64 + 1e-11);
            assert_eq!(y.replacements().len(), paid.len());
            assert_eq!(
                plan.finish(&m, &mut || rng.next_u64()),
                original.finish(&m, &mut || check.next_u64())
            );
            assert_eq!(rng, check);
        }
    }
}

#[test]
fn logit_gradient_for_a_flat_menu_and_invalid_batches() {
    let prior = [1, 2, 3, 4];
    let mut rng = Rng::new(601);
    let plan = Plan::draw(&prior, 3, 9, 4, &mut || rng.next_u64()).unwrap();
    let k = plan.needs().len();
    let top = vec![9; k];
    let q = vec![0.; k];
    assert!(plan.training(&vec![10; k], &q).is_err());
    assert!(plan.training(&top, &vec![f64::NAN; k]).is_err());
    assert!(plan.training(&[], &q).is_err());
    let out = plan.training(&top, &q).unwrap();
    let student = [0.1, 0.2, 0.3, 0.4];
    assert!(
        out.logit_gradient(&prior, &student)
            .unwrap()
            .iter()
            .all(|g| g.abs() < 1e-14)
    );
    assert!(out.logit_gradient(&[2, 1, 4, 3], &student).is_err());
    assert!(out.logit_gradient(&[10], &[1.]).is_err());
    assert!(out.logit_gradient(&prior, &[0.; 4]).is_err());
    assert!(out.logit_gradient(&prior, &[f64::NAN; 4]).is_err());
    assert!(out.logit_gradient(&prior, &[1.]).is_err());
}
