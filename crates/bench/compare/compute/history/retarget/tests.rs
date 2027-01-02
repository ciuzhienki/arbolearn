use super::*;
#[allow(dead_code)]
#[path = "../learn.rs"]
mod baseline;
#[test]
fn controls() {
    for (id, loss) in [
        (0, Loss::Huber),
        (1, Loss::Centered),
        (3, Loss::Ranking(0.125)),
        (4, Loss::Ranking(0.25)),
        (6, Loss::Ranking(1.)),
        (8, Loss::Reliable),
    ] {
        let mut a = baseline::Learner::new(11, loss);
        let mut b = Learner::new(11, Loss::Huber);
        let mut m = Method::new(3, id);
        for i in 0..84 {
            let batch = Task::Dispatch.batch(2314, i);
            a.advance(&batch);
            b.advance(&mut m, &batch);
            assert_eq!(a.online, b.online);
        }
    }
}

#[test]
fn empirical_terms_revalue_all_successors_after_target_copies() {
    let mut methods = [9, 10, 11].map(|id| Method::new(2, id));
    let mut transitions = Vec::new();
    for t in 0..75 {
        let q = [0.11, 0.2, -0.12];
        let mut obs = Task::Dispatch.batch(321, t)[1];
        obs[1] = Sample {
            reward: f64::NEG_INFINITY,
            next: None,
        };
        transitions.push(obs);
        let future = [0.125 * (t / 28) as f64, -0.25 * (t % 5) as f64];
        let value = |b: &[Sample; 3], a: usize| b[a].reward + future[b[a].next.unwrap() % 2];
        let y = [value(&obs, 0), 0., value(&obs, 2)];
        let z = [0, 1, 2].map(|a| {
            if a == 1 {
                0.
            } else {
                transitions.iter().map(|b| value(b, a)).sum::<f64>() / (t + 1) as f64
            }
        });
        for (j, method) in methods.iter_mut().enumerate() {
            let (stats, g) = method.step(1, t, q, obs, future);
            let (direct, d) = margin::gradient(
                (9 + j) as u8,
                [true, false, true],
                q,
                if j == 0 { y } else { z },
                z,
                [1.; 3],
            );
            assert!((direct.objective - stats.objective).abs() < 1e-13);
            assert_eq!(g[1], 0.);
            assert!(g.into_iter().zip(d).all(|(a, b)| (a - b).abs() < 1e-13));
        }
    }
}
#[test]
fn singleton_has_no_auxiliary_and_terminal_has_no_future() {
    let mut obs = [Sample {
        reward: f64::NEG_INFINITY,
        next: None,
    }; 3];
    obs[2].reward = 1.3;
    for id in [0, 3, 6, 8, 9, 10, 11] {
        let mut method = Method::new(1, id);
        let (cost, slope) = method.step(5, 0, [1., 2., 1.], obs, [111., 222.]);
        assert_eq!(slope, [0., 0., 1. - 1.3]);
        assert_eq!(cost.objective, cost.common);
    }
}

#[test]
fn finite_difference_checks_masked_and_complete_gradients() {
    let q = [0.2, 0.9, -2.3];
    let y = [0.71, -0.26, 0.84];
    for id in 0..12 {
        let rank = if id == 9 { [0.5, 0.5, -1.7] } else { y };
        for visible in [[true, true, true], [true, false, true], [false, true, true]] {
            let eval = |p| margin::gradient(id, visible, p, y, rank, [0.4, 1., 2.]);
            let (_, grad) = eval(q);
            for i in 0..3 {
                let mut a = q;
                let mut b = q;
                a[i] += 1e-6;
                b[i] -= 1e-6;
                let d = (eval(a).0.objective - eval(b).0.objective) / 2e-6;
                assert!((d - grad[i]).abs() < 1e-8);
            }
        }
    }
}
