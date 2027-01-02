use super::*;
use std::array;

fn data() -> Vec<u8> {
    let mut buffer = vec![1, 8];
    buffer.extend([3, 0, 1, 2].repeat(11));
    buffer.extend([0; 852 * 8]);
    // state 0 has a trap, certain success, and two rows that mix outcomes
    buffer.extend([0; 8]);
    buffer.extend([12; 8]);
    buffer.extend([0, 12].repeat(4));
    buffer.extend([11, 12].repeat(4));
    buffer.extend([11; 40 * 8]);
    buffer
}

fn close(left: f64, right: f64) {
    assert!((left - right).abs() < 1e-12);
}

#[test]
fn local_repeat_and_one_step_recovery() {
    let bytes = data();
    let mut input = bytes.as_slice();
    let c = Case::read(&mut input);
    assert!(input.is_empty());
    let rows = Row::build(&c);
    assert_eq!(rows[0].leave, 0.01);
    assert_eq!(rows[2].leave, 0.505);
    let q = [0.; 44];
    let slope = |code| Learner::new(c.initial, code, 0).errors(&c, &rows, &q, 1);
    let (d, r, g) = (slope(0), slope(4), slope(5));
    close(d[0], 0.);
    close(r[0], 0.);
    close(g[0], -0.99);
    close(d[2], -0.5);
    close(r[2], -0.5 / (1. - 0.495));
    close(g[2], -0.995);
    close(g[1], -1.);
    close(g[3], d[3]);
    let (policy, _, _, _) = direct(&rows, &c.order);
    assert_eq!(policy, array::from_fn(|s| if s == 0 { 1 } else { 3 }));
}

#[test]
fn clip_before_or_after_aggregation() {
    let bytes = data();
    let c = Case::read(&mut bytes.as_slice());
    let rows = Row::build(&c);
    let mut q = [0.; 44];
    q[3] = 1.4;
    let mut d = Learner::new(c.initial, 0, 1);
    let mut i = Learner::new(c.initial, 1, 1);
    close(d.errors(&c, &rows, &q, 1)[3], 0.9);
    close(i.errors(&c, &rows, &q, 1)[3], 0.7);
    assert!(i.clipped > d.clipped);
}

#[test]
fn target_copies_only_on_period_boundaries() {
    let bytes = data();
    let c = Case::read(&mut bytes.as_slice());
    let rows = Row::build(&c);
    for (method, period) in [(2, 14), (3, 100)] {
        let mut learner = Learner::new(c.initial, method, 1);
        let mut q = [0.; 44];
        q[1] = 0.75;
        q[3] = 0.25;
        close(learner.errors(&c, &rows, &q, 1)[0], -0.99 * 0.75);
        q[3] = 0.8;
        for j in 2..=period {
            close(learner.errors(&c, &rows, &q, j)[0], -0.99 * 0.25);
        }
        close(learner.errors(&c, &rows, &q, period + 1)[0], -0.99 * 0.8);
    }
}

#[test]
#[should_panic]
fn invalid_events_fail() {
    let mut bytes = data();
    *bytes.last_mut().unwrap() = 13;
    Row::build(&Case::read(&mut bytes.as_slice()));
}

#[test]
fn two_steps_and_static_labels_on_a_chain() {
    let mut buffer = data();
    let base = buffer.len() - 44 * 8;
    for s in 0..3 {
        buffer[base + s * 32..base + (s + 1) * 32].fill(if s == 2 { 12 } else { s as u8 + 1 });
    }
    let c = Case::read(&mut buffer.as_slice());
    let rows = Row::build(&c);
    let q = [0.; 44];
    let d2 = Learner::new(c.initial, 6, 1).errors(&c, &rows, &q, 1);
    let mut solver = Learner::new(c.initial, 7, 1);
    let labels = solver.errors(&c, &rows, &q, 1);
    close(d2[0], 0.);
    close(d2[4], -0.99);
    close(labels[0], -0.99 * 0.99);
    close(labels[4], -0.99);
    close(solver.errors(&c, &rows, &[0.2; 44], 2)[0], labels[0] + 0.2);
}
