use crate::learn::Learner;
use crate::loss::Loss;
use crate::network::{Fit, ratio, scores};
use crate::task::{Sample, TRAIN, Task};

fn scalar(x: f64, y1: f64, y2: f64, gate: bool) -> f64 {
    let g = x - 0.5 * (y1 + y2);
    let d = if gate { (x - y1) * (x - y2) } else { g * g };
    x - ratio(d, g * g) * g
}

#[test]
fn clipping_changes_the_expected_update_under_skew() {
    let mut gate = 0.;
    let mut raw = 0.;
    let mut signal = 0.;
    let mut clipped = 0.;
    for a in [-2., 1., 1.] {
        for b in [-2., 1., 1.] {
            gate += scalar(0., a, b, true);
            raw += scalar(0., a, b, false);
            signal += a * b;
            clipped += (a * b).max(0.);
        }
    }
    assert_eq!((signal, raw, gate, clipped), (0., 0., 2., 8.));
}

#[test]
fn the_gate_traps_a_scalar_at_either_extreme() {
    for x in [-1., 0., 1.] {
        let mut s = 0.;
        let mut u = 0.;
        let mut noise = 0.;
        let mut shared = 0.;
        for a in [-1., 1.] {
            for b in [-1., 1.] {
                s += scalar(x, a, b, true).powi(2);
                u += scalar(x, a, b, false).powi(2);
                noise += a * b;
                shared += a * a;
            }
        }
        assert_eq!((noise, shared), (0., 4.));
        assert_eq!((s, u), (if x == 0. { 2. } else { 4. }, 2.));
    }
}

#[test]
fn one_disagreement_can_cancel_a_consistent_coordinate() {
    let d = 1. + 2. * -2.;
    assert_eq!(ratio(d, 1.), 0.);
}

#[test]
fn small_positive_curvature_allows_a_large_displacement() {
    // J = diag(1,e), residuals [0,2] in both halves. At e=0 the rank drops.
    assert_eq!(ratio(0., 0.), 0.);
    for e in [1e-6, 1e-10] {
        let g = e;
        let jg = e * g;
        let eta = ratio(g * g, jg * jg / 2.);
        assert!((eta * g * e - 2.).abs() < 1e-12);
        assert!(eta * g > 1e6);
    }
    let g = 1e-100;
    let jg = g * g;
    assert!(g * g > 0. && jg * jg == 0.);
    assert_eq!(ratio(g * g, jg * jg), 0.);
}

#[test]
fn a_nonlinear_step_can_increase_the_same_loss() {
    let x: f64 = 0.01;
    let g = (x * x - 1.) * 2. * x;
    let y = x - ratio(g * g, (2. * x * g).powi(2)) * g;
    assert!((y * y - 1.).abs() > (x * x - 1.).abs());
}

#[test]
fn the_halves_commute_and_identical_batches_remove_the_correction() {
    let initial = Learner::new(42, Loss::Huber).online;
    let a = Task::Dispatch.batch(12, 1);
    let b = Task::Dispatch.batch(13, 1);
    let mut x = Fit::new(initial, 0, 1.);
    let mut y = Fit::new(initial, 0, 1.);
    for step in 1..=3 {
        x.step(&[a, b], step);
        y.step(&[b, a], step);
        assert_eq!(x.m, y.m);
    }
    let mut raw = Fit::new(initial, 1, 1.);
    let mut gate = Fit::new(initial, 0, 1.);
    let mut scaled = Fit::new(initial, 18, 1.);
    raw.step(&[a, a], 1);
    let r = gate.step(&[a, a], 1);
    scaled.step(&[a, a], 1);
    assert_eq!(r.signal, r.norm2);
    assert_eq!(raw.m, gate.m);
    assert_eq!(raw.m, scaled.m);
}

#[test]
fn huber_matches_the_reference_before_its_first_copy() {
    let mut reference = Learner::new(11, Loss::Huber);
    let mut fit = Fit::new(reference.online, 14, 1.);
    for t in 1..=14 {
        let pair = [Task::Reserve.batch(35, t); 2];
        fit.step(&pair, t);
        reference.advance(&pair[0]);
        assert_eq!(fit.m, reference.online);
        for i in 0..54 {
            assert_eq!(
                scores(&fit.m, i).map(|v| v as f32),
                crate::learn::scores(&fit.m, i)
            );
        }
    }
}

#[test]
fn zero_curvature_on_constant_terminal_labels_skips_the_step() {
    let m = [0.; crate::learn::PARAMS];
    let mut fit = Fit::new(m, 0, 1.);
    let report = fit.step(
        &[[[Sample {
            next: None,
            reward: 0.,
        }; 3]; TRAIN]; 2],
        1,
    );
    assert_eq!(report.rate, 0.);
    assert_eq!(fit.m, m);
}

#[test]
#[should_panic(expected = "disqualified by step overflow")]
fn overflow_disqualifies_the_trial() {
    ratio(1., 1e-320);
}
