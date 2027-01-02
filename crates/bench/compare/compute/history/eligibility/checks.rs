use super::*;

fn close(left: f32, right: f64) {
    assert!((f64::from(left) - right).abs() < 2e-6, "{left} vs {right}");
}

#[test]
fn a_terminal_or_exploratory_action_credits_the_old_trace_once() {
    let mut q = Model::new(Arm::Q, 0.1, vec![0., 0.]);
    q.update(1, &[1., 0.], 0., false).unwrap();
    q.update(2, &[0., 1.], 1., true).unwrap();
    close(q.w[0], 0.0792);
    close(q.w[1], 0.1);
    assert_eq!(q.first, [0., 0.]);
    q.update(3, &[0., 1.], 1., false).unwrap();
    close(q.w[0], 0.0792);
    close(q.w[1], 0.2);
}

#[test]
fn a_retains_score_variance_after_a_reset_even_at_zero_error() {
    let mut a = Model::new(Arm::A, 0.01, vec![0.]);
    a.update(1, &[2.], 0., true).unwrap();
    close(a.first[0], 0.);
    close(a.second[0], 0.208 * 4.);
    a.update(2, &[-1.], -3., false).unwrap();
    close(
        a.w[0],
        0.01 / ((0.208_f64 * (1. + 0.792 * 4.)).sqrt() + 0.1),
    );
    let mut zero = Model::new(Arm::A0, 0.01, vec![0.]);
    zero.update(1, &[2.], 0., false).unwrap();
    zero.update(2, &[-1.], -3., false).unwrap();
    close(zero.w[0], 0.01 / 1.1);
    assert!(zero.first.is_empty() && zero.second.is_empty());
}

#[test]
fn clipping_the_error_and_bounding_the_total_step_differ() {
    for (arm, expected) in [(Arm::O, 0.5), (Arm::Q, 12.), (Arm::C, 4.)] {
        let mut m = Model::new(arm, 1., vec![0., 0.]);
        assert_eq!(m.update(1, &[-3., 1.], 3., true), Some(arm == Arm::O));
        close(-m.w[0] + m.w[1], expected);
    }
    let mut m = Model::new(Arm::O, 0.001, vec![0.]);
    assert_eq!(m.update(1, &[1.], 2., false), Some(false));
    close(m.w[0], 0.002);
}

#[test]
fn adam_copies_the_updated_parameters_after_the_hundredth_step() {
    let mut m = Model::new(Arm::H100, 0.001, vec![1., 4.]);
    for step in 1..=101 {
        m.update(step, &[1., -1.], 4., false).unwrap();
        if step == 99 {
            assert_eq!(m.target, [1., 4.]);
        }
        if step == 100 {
            assert_eq!(m.target, m.w);
        }
    }
    // Compare with exact constant-gradient Adam. Allow one single-precision unit per accumulated addition.
    for (x, initial, steps, sign) in [(m.w[0], 1., 101., 1.), (m.target[1], 4., 100., -1.)] {
        let exact = initial + sign * steps * 0.001 / 1.00001;
        assert!((f64::from(x) - exact).abs() < f64::from(f32::EPSILON) * steps * initial);
    }
    assert_ne!(m.target, m.w);
}

#[test]
fn clipping_cannot_hide_an_invalid_intermediate() {
    for arm in ARMS[..7].iter().copied() {
        let mut m = Model::new(arm, 0.01, vec![0.]);
        assert_eq!(m.update(1, &[1.], f32::NEG_INFINITY, false), None);
        assert_eq!(m.update(1, &[f32::NAN], 1., false), None);
    }
    let mut a = Model::new(Arm::A, 0.01, vec![0.]);
    assert_eq!(a.update(1, &[f32::MAX], 0., false), None);
}

fn fixture() -> World {
    let mut x = vec![vec![0.; 13]; 13];
    for (i, row) in x.iter_mut().enumerate() {
        row[i] = 1.;
    }
    let actions = 5;
    let menu = (0..13)
        .map(|s| (0..5.min(13 - s)).rev().collect())
        .collect();
    let initial = vec![0.02; (13 + 1 + actions) * WIDTH + actions];
    World {
        actions,
        menu,
        x,
        initial,
    }
}

#[test]
fn legal_order_and_the_online_winner_control_the_target() {
    let world = fixture();
    let mut m = Model::new(Arm::H100, 0.1, vec![0.; world.initial.len()]);
    let head = m.w.len() - 5;
    m.target[head..].copy_from_slice(&[2., -3., 0., 0., 99.]);
    m.w[head..].copy_from_slice(&[1., 1., 2., 3., 99.]);
    let mut scores = [0.; 5];
    assert_eq!(world.bootstrap(&m, 11, &mut scores), Some(-3.));
    assert_eq!(world.bootstrap(&m, 12, &mut scores), Some(2.));
    assert_eq!(world.outcome(12, 0, 19), (8, 280));
}

#[test]
fn score_gradient_matches_finite_differences() {
    let world = fixture();
    let (x, a, n) = (&world.x[3], 2, world.actions);
    let mut w = world.initial.clone();
    let mut g = vec![0.; w.len()];
    gradient(&w, x, &hidden(&w, x).unwrap(), a, n, &mut g);
    let value = |w: &[f32]| head(w, &hidden(w, x).unwrap(), x.len(), a, n);
    for (j, &analytic) in g.iter().enumerate() {
        let old = w[j];
        w[j] = old + 0.005;
        let up = value(&w);
        w[j] = old - 0.005;
        let down = value(&w);
        w[j] = old;
        close(analytic, f64::from((up - down) / 0.01));
    }
}

#[test]
fn continuation_keeps_the_clock_environment_and_partial_average() {
    let world = fixture();
    for arm in ARMS {
        let run = |split: bool| {
            let mut fit = Fit::new(&world, arm, 0.00046);
            let mut book = Book::default();
            let mut g = vec![0.; world.initial.len()];
            let mut snapshots = Vec::new();
            while fit.step < 120 {
                if split && [99, 100, 101, 102].contains(&fit.step) {
                    // Rebuild a fresh fit using only the declared persistent state.
                    let mut saved = Fit::new(&world, arm, 0.00046);
                    saved.model.w = fit.model.w;
                    saved.model.first = fit.model.first;
                    saved.model.second = fit.model.second;
                    saved.model.target = fit.model.target;
                    saved.state = fit.state;
                    saved.step = fit.step;
                    saved.sum = fit.sum;
                    saved.reads = fit.reads;
                    fit = saved;
                    g.fill(f32::NAN);
                }
                let t = fit.step + 1;
                let event = [if t.is_multiple_of(11) { 0 } else { 255 }, (t % 20) as u8];
                fit.advance(&world, &event, &mut g, &mut book).unwrap();
                if fit.step >= 40 && fit.step.is_multiple_of(10) {
                    fit.sample();
                    snapshots.push(fit.model.w.clone());
                }
            }
            let u = fit.export();
            for (i, &weight) in u.iter().enumerate() {
                let sum = snapshots.iter().map(|x| f64::from(x[i])).sum::<f64>();
                assert_eq!(weight.to_bits(), ((sum / 9.) as f32).to_bits());
            }
            assert!(fit.sum.iter().all(|&v| v == 0.) && fit.reads == 0);
            (fit, book, u)
        };
        assert_eq!(run(false), run(true));
    }
}

#[test]
fn uniform_draw_of_the_greedy_action_leaves_credit_until_the_next_hole() {
    let mut w = vec![0.; 21 * WIDTH + 4];
    w[21 * WIDTH + 1] = 0.4;
    w[21 * WIDTH + 2] = 0.5;
    let world = World {
        actions: 4,
        menu: (0..16)
            .map(|s| {
                if [5, 7, 11, 12, 15].contains(&s) {
                    vec![]
                } else {
                    vec![0, 1, 2, 3]
                }
            })
            .collect(),
        initial: w,
        x: vec![vec![0.; 16]; 16],
    };
    let mut fit = Fit::new(&world, Arm::Q, 0.1);
    let mut book = Book::default();
    let mut g = vec![0.; world.initial.len()];
    for pick in [2, 1, 255] {
        fit.advance(&world, &[pick, 1], &mut g, &mut book).unwrap();
        if fit.step == 2 {
            assert_eq!(fit.state, 0);
            close(
                fit.model.w[21 * WIDTH + 2],
                0.5 - 0.1 * 0.005 - 0.1 * 0.4 * 0.792,
            );
            assert!(fit.model.first.iter().all(|&x| x == 0.));
        }
    }
    assert_eq!(book.path, [18, 17, 18]);
    assert_eq!(fit.model.first[21 * WIDTH + 1], 0.);
    assert_eq!(fit.model.first[21 * WIDTH + 2], 1.);
}
