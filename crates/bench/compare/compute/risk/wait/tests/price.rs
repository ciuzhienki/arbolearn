use super::*;
use crate::task::{Law, Task};

#[test]
fn only_pure_waits_are_anchored() {
    let mut row = Row::default();
    for _ in 0..6 {
        row.add(0);
    }
    let base = row.cost;
    anchor_wait(&mut row, 0);
    assert!(row.cost > base);
    assert_eq!(row.cost, 1. + 99. / 16.);
    for e in [64, 1] {
        let mut x = row.clone();
        x.add(e);
        let before = x.cost;
        anchor_wait(&mut x, 0);
        assert_eq!(before, x.cost);
    }
}

#[test]
fn an_unreachable_menu_cannot_displace_a_marked_probe() {
    let draw = |i: usize, _| [3, 3, 64, 1, 3, 3][i];
    let x = spend(2, 0, &[0, 1, 2, 3, 4, 5], 1, Check, draw);
    let y = spend(2, 0, &[0, 1, 2, 3, 4, 5], 1, Wide, draw);
    assert_eq!(x.trace, [0]);
    assert_eq!(y.trace, [3]);
    assert_eq!((x.probes, y.probes), (0, 1));
}

#[test]
fn checking_stops_locally_after_the_first_clean_departure() {
    let mut charges = [0; 2];
    let proof = spend(2, 0, &[0, 1], 3, Check, |k, j| {
        assert_eq!(j, charges[k]);
        charges[k] += 1;
        if k == 0 {
            64
        } else if j < 2 {
            0
        } else {
            1
        }
    });
    assert_eq!(proof.probes, 1);
    assert_eq!(proof.trace, [1, 0, 0]);
    assert_eq!(charges, [4, 3]);
    assert_eq!(proof.read(false).trace, proof.read(true).trace);
}

#[test]
fn a_shift_moves_one_hazard_and_preserves_fast_survival() {
    for level in [-0.24, 0.24] {
        let law = Law {
            task: Task::Bridge,
            level,
        };
        let mut survival = 1.;
        for s in 0..18 {
            let q = law.edges(s, 1)[0].1;
            assert_eq!(q > 0., s >= 16 || s == if level < 0. { 0 } else { 15 });
            survival *= 1. - q;
        }
        assert!((survival - 0.76_f64.powi(3)).abs() < 1e-12);
    }
}
