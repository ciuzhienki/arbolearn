//! Group unlabeled machine readings by power (W) and vibration (mm/s).
//! Run with `cargo run --no-default-features --features learning --example clustering`.

use arbolearn::{
    learning::{KMeans, Standardizer, evaluate, train_batches},
    rng::Rng,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let history = [
        [110., 0.7],
        [390., 3.4],
        [100., 0.5],
        [430., 2.9],
        [125., 0.8],
        [410., 3.2],
    ];
    // Fit the scale and clusters on history alone. Keep the scale fixed.
    let scale = Standardizer::fit(&history)?;
    let transform = |rows: &[[f64; 2]]| {
        rows.iter()
            .map(|&x| scale.transform(x))
            .collect::<Result<Vec<_>, _>>()
    };
    let rows = transform(&history)?;
    let mut model = KMeans::fit(&rows, 2, &mut Rng::new(13))?;

    let recent = [[117., 0.8], [415., 3.1], [408., 3.3]];
    let batch = transform(&recent)?;
    let report = evaluate(&model, &batch, |m, &x| m.predict(x).map(|(_, d)| d))?;
    println!("Mean squared distance before updating={:.4}", report.value);

    // Once scored, these observations can join the running means.
    for update in train_batches(&mut model, &batch, 2.try_into()?) {
        println!("Batch mean squared distance={:.4}", update?);
    }
    for (center, count) in model.clusters() {
        println!("Standardized center={center:.2?} samples={count}");
    }
    Ok(())
}
