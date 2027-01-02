//! Predict a 2 kg cart's kinetic energy from its signed velocity.
//! Run `cargo run --manifest-path crates/burn/Cargo.toml --example fit` from the project root.

use arbolearn::{
    learning::{evaluate_batches, split},
    rng::Rng,
};
use arbolearn_burn::{
    Checkpoint, Mlp, default_device,
    supervised::{Objective, Supervised},
};
use std::{fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Row = ([f32; 1], [f32; 1]);

fn test_mse(learner: &Supervised<Mlp>, test: &[&Row]) -> Result<f64> {
    let predictor = learner.predictor();
    let score = evaluate_batches(
        &predictor,
        test.iter().copied(),
        8.try_into()?,
        |model, batch| model.predict_batch(batch.iter().map(|row| row.0)),
        |(_, [target]), prediction| {
            let [estimate] = prediction else {
                return Err(arbolearn_burn::Error::Dimensions);
            };
            Ok((f64::from(*estimate) - f64::from(*target)).powi(2))
        },
    )?;
    Ok(score.value)
}

fn fit(path: &Path) -> Result<()> {
    let rows: [Row; 65] = std::array::from_fn(|i| {
        let velocity = i as f32 / 32. - 1.; // m/s
        ([velocity], [velocity * velocity]) // joules
    });
    let (train, test) = split(&rows, 13, &mut Rng::new(7)).ok_or("empty data split")?;
    let device = default_device();
    let learner = |seed| {
        let model = Mlp::new(1, 16, 1, &device, seed)?;
        Supervised::new(model, &device, Objective::MeanSquaredError, 0.02)
    };
    let mut reference = learner(11)?;
    let initial = test_mse(&reference, &test)?;
    let batch = reference.prepare(&train)?;
    for _ in 0..32 {
        reference.update_prepared(&batch)?;
    }
    reference.checkpoint()?.save(path)?;

    // Restore both weights and Adam moments into a differently seeded model.
    // The training data stays with the caller. Both runs see the same next batch.
    let mut resumed = learner(99)?;
    resumed.restore(&Checkpoint::load(path)?)?;
    for _ in 0..32 {
        reference.update_prepared(&batch)?;
        resumed.update_prepared(&batch)?;
    }
    let expected = reference.model().export()?.data;
    let actual = resumed.model().export()?.data;
    let gap = expected
        .iter()
        .zip(actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let loss = test_mse(&resumed, &test)?;
    println!("Test MSE {initial:.6} -> {loss:.6} J², max weight difference after resume {gap:.2e}");
    if !gap.is_finite() || gap > 5e-5 || loss >= initial {
        return Err("expected matching runs and lower test loss".into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("arbolearn-fit-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = fit(&dir.join("energy.bpk"));
    fs::remove_dir_all(dir)?;
    result
}

#[test]
fn resumes_training_from_disk() -> Result<()> {
    main()
}
