//! Fit a small evaluator on solved positions with one through seven stones.
//! Write its weights to stdout for the Rust and JAX comparisons on larger positions.
use arbolearn_burn::{
    Mlp, MlpWeights, Network, PolicyValue, default_device,
    planning::{Position, Target},
};
use arbolearn_device::nn;
use burn::module::Module;
use burn::tensor::Tensor;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn fit() -> Result<MlpWeights> {
    let device = default_device();
    let model = Mlp::new(2, 32, 4, &device, 73)?;
    let mut learner = PolicyValue::indexed(model, 2, &device, 0.02)?;
    let positions: Vec<_> = (1..=7)
        .flat_map(|n| (0..2).map(move |p| (n, p, [n as f32 / 16.0, p as f32])))
        .collect();
    let rows: Vec<_> = positions
        .iter()
        .map(|(n, p, x)| {
            let remainder = n % 3;
            let first_wins = (remainder != 0) == (*p == 0);
            Target {
                position: Position {
                    features: x,
                    legal: if *n == 1 { &[0] } else { &[0, 1] },
                },
                policy: match remainder {
                    1 => &[1.0, 0.0],
                    2 => &[0.0, 1.0],
                    _ => &[0.5, 0.5],
                },
                value: if first_wins {
                    &[1.0, -1.0]
                } else {
                    &[-1.0, 1.0]
                },
            }
        })
        .collect();
    let batch = rows.iter().collect::<Vec<_>>();
    let initial = learner.update_indexed(&batch)?;
    let mut loss = initial;
    for _ in 1..100 {
        loss = learner.update_indexed(&batch)?;
    }
    eprintln!(
        "{} solved positions, loss {initial:.5} to {loss:.5}",
        batch.len()
    );
    if loss >= initial {
        return Err("no improvement".into());
    }
    let weights = learner.model().export()?;
    // Check every logit and both player values, including unseen inputs.
    let mut largest = 0.0_f64;
    let model = learner.model().valid();
    for n in 1..16 {
        for p in 0..2 {
            let x = [n as f32 / 16.0, p as f32];
            let reference = model
                .forward(Tensor::from_data([x], &device))
                .into_data()
                .try_into_vec::<f32>()
                .map_err(|_| "missing scores")?;
            let mut logits = [0.0; 2];
            let mut value = [0.0; 2];
            if !nn::mlp(&weights.data, &x.map(f64::from), &mut logits, &mut value) {
                return Err("invalid exported model".into());
            }
            for (actual, expected) in logits.into_iter().chain(value).zip(reference) {
                let expected = f64::from(expected);
                let error = (actual - expected).abs();
                largest = largest.max(error);
                if !expected.is_finite() || error > 0.005 * (1.0 + expected.abs()) {
                    return Err(format!("exported score {actual} differs from {expected}").into());
                }
            }
        }
    }
    eprintln!("Largest absolute score difference from Burn {largest:.8}");
    Ok(weights)
}

fn main() -> Result<()> {
    let w = fit()?;
    println!(
        "{}",
        serde_json::json!({
            "inputs":w.inputs,"hidden":w.hidden,"outputs":w.outputs,"data":w.data
        })
    );
    Ok(())
}

#[test]
fn export_matches_the_trained_network() -> Result<()> {
    let w = fit()?;
    assert_eq!((w.inputs, w.hidden, w.outputs), (2, 32, 4));
    assert_eq!(w.data.len(), 228);
    Ok(())
}
