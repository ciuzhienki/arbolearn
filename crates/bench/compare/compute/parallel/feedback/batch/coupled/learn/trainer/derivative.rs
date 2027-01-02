//! Gradient signs, hidden derivatives and optimizer steps independent of any dataset.
use super::*;

#[test]
fn dense_log_score_jacobian() {
    let mut weights = Weights::new(166078);
    for (i, w) in weights.0[D * H..].iter_mut().enumerate() {
        *w = (i as f64 - 11.) / 60.;
    }
    let rows: [[f64; D]; 5] =
        std::array::from_fn(|i| std::array::from_fn(|j| ((i + 2) * (j + 1) % 11) as f64 / 11.));
    let p = [0.05, 0.19, 0.02, 0.43, 0.31];
    let teacher = [0.16, 0.23, 0.27, 0.10, 0.24];
    for beta in [1, 2] {
        let mass = |w: &Weights| -> [f64; 5] {
            std::array::from_fn(|j| p[j] * (beta as f64 * w.forward(&rows[j], beta).value).exp())
        };
        let loss = |w: &Weights| {
            let v = mass(w);
            let total = v.iter().sum::<f64>();
            v.iter()
                .zip(teacher)
                .map(|(q, t)| -t * (q / total).ln())
                .sum::<f64>()
        };
        let mut grad = Weights::default();
        let v = mass(&weights);
        let total = v.iter().sum::<f64>();
        for (j, x) in rows.iter().enumerate() {
            weights.backward(
                beta,
                x,
                &weights.forward(x, beta),
                v[j] / total - teacher[j],
                &mut grad,
            );
        }
        let step = 1e-6;
        let mut worst = 0.0_f64;
        let mut observed = weights.clone();
        for (j, &a) in weights.0.iter().enumerate() {
            observed.0[j] = a + step;
            let up = loss(&observed);
            observed.0[j] = a - step;
            let down = loss(&observed);
            observed.0[j] = a;
            let delta = ((up - down) / (2. * step) - grad.0[j]).abs();
            assert!(delta < 1e-8, "entry {j} discrepancy {delta}");
            worst = worst.max(delta);
        }
        println!("{beta} {} {worst:.6e}", weights.0.len());
        let mut stepper = Adam::default();
        stepper.step(&mut observed, &grad, 0.003);
        for (j, &v) in grad.0.iter().enumerate() {
            let g = v / 8.;
            let expected = weights.0[j] - 0.003 * g / (g.abs() + 1e-8);
            assert!((observed.0[j] - expected).abs() <= 1e-15);
        }
        assert!(loss(&observed) < loss(&weights));
    }
}
