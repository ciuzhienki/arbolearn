use super::*;

#[test]
fn cumulative_matches_the_original_empirical_gradient() {
    for visible in [2, 3] {
        let mut old = margin::Method::new(visible, margin::EMPIRICAL);
        let mut current = Method::new(visible, 7);
        for step in 0..90 {
            let future = [0.05 * (step / 28) as f64, -0.25 * (step % 5) as f64];
            for (i, mut row) in Task::Reserve
                .batch(123, step, step >= 37)
                .into_iter()
                .enumerate()
            {
                if visible == 2 {
                    row[i % 3] = Sample {
                        reward: f64::NEG_INFINITY,
                        next: None,
                    };
                }
                let q = [0.15, -0.02, 0.11];
                let (a, u) = old.step(i, step, q, row, future);
                let (b, v) = current.step(i, step, q, row, future);
                assert_eq!(a.objective, b.objective);
                assert_eq!(u, v);
            }
        }
    }
}

#[test]
fn direct_replay_and_prediction_are_causal() {
    let mut adaptive = Method::new(2, ADAPTIVE);
    let mut perturbed = Method::new(2, ADAPTIVE);
    let mut samples = Vec::new();
    let mut w = [0.125_f64; 8];
    for step in 0..70 {
        let hit = usize::from(step < 41 || step % 3 == 0);
        let reward = if hit == 1 { 0.25 } else { -0.25 };
        let future = [0.02 * (step / 28) as f64, -0.1];
        let mut z = 0.;
        let mut next = [0.; 8];
        for (id, x) in next.iter_mut().enumerate() {
            let decay = if id == 7 {
                1.
            } else {
                0.5_f64.powf(1. / (4 << id) as f64)
            };
            let mut mass = 0.;
            let mut successes = 0.;
            let mut total = 0.;
            for (j, &y) in samples.iter().rev().enumerate() {
                let b = decay.powi(j as i32);
                mass += b;
                if y == hit {
                    successes += b;
                }
                let r = if y == 1 { 0.25 } else { -0.25 };
                total += b * (r + future[y]);
            }
            let p = (successes + 0.5) / (mass + 1.);
            *x = w[id] * p.powi(40);
            z += w[id] * (total * decay + reward + future[hit]) / (mass * decay + 1.);
        }
        let den = next.iter().sum::<f64>();
        w = next.map(|x| ((step + 1) as f64 * x / den + 0.125) / (step + 2) as f64);
        for i in 0..TRAIN {
            let mut obs = [Sample {
                reward,
                next: (i % 6 < 4).then_some(i / 2 * 2 + 2 + hit),
            }; 3];
            obs[2] = Sample {
                reward: f64::NEG_INFINITY,
                next: None,
            };
            let (_, g) = adaptive.step(i, step, [0.; 3], obs, future);
            if i % 6 < 4 {
                assert!((g[0] + z).abs() < 1e-10);
                assert_eq!(g[0], g[1]);
                assert_eq!(g[2], 0.);
            }
            for s in &mut obs[..2] {
                s.reward += 3.;
            }
            perturbed.step(i, step, [3.; 3], obs, [-11., 9.]);
        }
        assert_eq!(perturbed.short(), adaptive.short());
        assert!((adaptive.short() - w[..4].iter().sum::<f64>()).abs() < 1e-10);
        samples.push(hit);
    }
}
