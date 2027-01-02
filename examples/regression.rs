//! Fit a delivery time model. Distances are in km and times are in minutes.
//! Run with `cargo run --no-default-features --features learning --example regression`.

use arbolearn::learning::{FitError, evaluate, linear::Linear};
use arbolearn::utility::GeneralSum;

// Include an intercept for the time spent loading the van.
fn features(km: f64, stops: f64) -> [f64; 3] {
    [1., km, stops]
}

fn main() -> Result<(), FitError> {
    let trips = [
        (2., 1., 13.),
        (5., 1., 18.),
        (3., 4., 24.),
        (7., 3., 28.),
        (8., 5., 36.),
        (4., 2., 19.),
    ];
    let model = Linear::fit(
        trips.map(|(km, stops, minutes)| (features(km, stops), [minutes])),
        0.01,
    )?;

    // Score the frozen model on different trips. One visit per row.
    let test = [(3., 1., 14.), (7., 4., 31.), (6., 3., 26.)];
    let score = evaluate(&model, test, |m, (km, stops, minutes)| {
        let [estimate] = m.predict(features(km, stops));
        let error = estimate - minutes;
        Ok::<_, FitError>(GeneralSum([error.abs(), error * error]))
    })?;
    let GeneralSum([mae, mse]) = score.value;
    let [next] = model.predict(features(6., 2.));
    println!(
        "Test trips={} MAE={mae:.2} RMSE={:.2} minutes",
        score.visits,
        mse.sqrt()
    );
    println!("Next trip (6 km, 2 stops) takes an estimated {next:.1} minutes");
    Ok(())
}
