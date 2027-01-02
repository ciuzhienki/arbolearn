//! Learn demand from noisy readings, then decide how much stock to keep.
//! Run with `cargo run --no-default-features --features learning --example classification`.
use arbolearn::{
    learning::{FitError, Standardizer, evaluate, linear::Linear, log_loss, split},
    rng::Rng,
    root::{Error, PairedSamples, Rule, evaluate_policy, masked_argmax},
    utility::GeneralSum,
};

// The columns are actual demand (0, 1 or 2 units). A shortage costs
// three times as much per unit as leftover stock.
const RETURNS: [[f64; 3]; 3] = [[0., -3., -6.], [-1., 0., -3.], [-2., -1., 0.]];

fn stock(probabilities: &[f64; 3]) -> Result<usize, Error> {
    let mut values = [0.; 3];
    for (value, payoffs) in values.iter_mut().zip(RETURNS) {
        *value = evaluate_policy(probabilities, &payoffs)?;
    }
    Ok(masked_argmax(&values, None, None)?.0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Generate independent examples. The label is hidden at prediction time.
    let mut rng = Rng::new(23);
    let mut rows = Vec::new();
    for _ in 0..300 {
        let demand = rng.index(3).ok_or(Error::Dimensions)?;
        let [a, b] = rng.normal_pair();
        let signal = demand as f64 - 1.;
        rows.push(([signal + a, signal + b], demand));
    }
    let (train, test) = split(&rows, 100, &mut rng).ok_or(Error::Dimensions)?;
    // Fit preprocessing on training data only. A constant would vanish during centering, so add the intercept after scaling.
    let scale = Standardizer::fit(train.iter().map(|row| &row.0))?;
    let features = |x| {
        let [a, b] = scale.transform(x)?;
        Ok::<_, FitError>([1., a, b])
    };
    let labeled = train
        .into_iter()
        .map(|&(x, y)| features(x).map(|v| (v, y)))
        .collect::<Result<Vec<_>, _>>()?;
    let model = Linear::<3, 3>::fit_classifier(labeled, 1.)?;

    // One frozen model, two decisions. Report mean scores per test row.
    let mut costs = PairedSamples::new();
    let report = evaluate(&model, test, |m, &(x, y)| {
        let logits = m.predict(features(x)?);
        let class = masked_argmax(&logits, None, None)?.0;
        let mut levels = logits;
        Rule::Boltzmann(1.).normalize_scores(&mut levels)?;
        let order = stock(&levels)?;
        let cost = |a: usize| {
            RETURNS
                .get(a)
                .and_then(|r| r.get(y))
                .map(|r| -r)
                .ok_or(Error::Dimensions)
        };
        let (modal, expected) = (cost(class)?, cost(order)?);
        costs.observe(expected, modal)?;
        Ok::<_, FitError>(GeneralSum([
            log_loss(&logits, y)?,
            f64::from(class == y),
            modal,
            expected,
        ]))
    })?;
    let GeneralSum([loss, accuracy, modal, expected]) = report.value;
    println!(
        "rows={} log_loss={loss:.3} accuracy={accuracy:.3}",
        report.visits
    );
    println!("mean stock cost by most likely class={modal:.3} by expected return={expected:.3}");
    let change = costs.comparison()?;
    println!(
        "cost change={:.3} paired SE={:.3} lower={} equal={} higher={}",
        change.mean_delta,
        change.standard_error.ok_or("too few examples")?,
        change.lower,
        change.equal,
        change.higher,
    );
    Ok(())
}

#[test]
fn asymmetric_costs_change_the_decision() -> Result<(), Error> {
    let p = [0.5, 0.3, 0.2];
    assert_eq!(masked_argmax(&p, None, None)?.0, 0);
    assert_eq!(stock(&p)?, 1);
    Ok(())
}
