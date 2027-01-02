//! Fit one shuffled pass with the ordinary Burn learner. Each temporary
//! regression target is valid only at the forward pass that produced it.
use arbolearn::learning::Learner;
use arbolearn_burn::{
    Mlp, default_device,
    supervised::{Objective, Supervised},
};
use serde_json::{Value, json};
use std::time::Instant;

const D: usize = 4;
const H: usize = 8;
const B: usize = 8;

struct Root {
    features: Vec<[f32; D]>,
    prior: Vec<f64>,
    labels: Vec<Vec<f64>>,
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

impl Root {
    fn read(row: &Value) -> Self {
        let prior = numbers(&row["prior"]);
        let features = row["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| {
                let values: Vec<_> = numbers(x).into_iter().map(|t| t as f32).collect();
                values.try_into().unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(features.len(), prior.len());
        let labels: Vec<_> = row["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(numbers)
            .collect();
        for y in &labels {
            assert_eq!(y.len(), prior.len());
            assert!((y.iter().sum::<f64>() - 1.).abs() < 1e-11);
        }
        assert!(prior.iter().all(|&p| p > 0.));
        Self {
            features,
            prior,
            labels,
        }
    }

    fn probabilities(&self, values: &[f32]) -> Vec<f64> {
        let peak = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut result: Vec<_> = values
            .iter()
            .zip(&self.prior)
            .map(|(&z, p)| p * (f64::from(z) - f64::from(peak)).exp())
            .collect();
        let sum: f64 = result.iter().sum();
        result.iter_mut().for_each(|x| *x /= sum);
        result
    }
}

fn fit(
    training: &[Root],
    validation: &[Root],
    seed: u64,
    method: usize,
    rate: f64,
) -> Result<Value, Box<dyn std::error::Error>> {
    let start = Instant::now();
    let device = default_device();
    let mut init = Mlp::new(D, H, 1, &device, seed)?.export()?;
    init.data[(D + 1) * H..].fill(0.);
    let model = Mlp::from_weights(&init, &device)?;
    let mut learner = Supervised::new(model, &device, Objective::MeanSquaredError, rate)?;
    let mut max_error = 0f64;
    let mut peak = 0f64;
    let mut n = 0;
    assert!(training.len().is_multiple_of(B));
    for batch in training.chunks_exact(B) {
        let rows: Vec<_> = batch.iter().flat_map(|r| &r.features).collect();
        let total = rows.len();
        let output = learner.predictor().predict_batch(rows)?;
        let mut logits = output.as_flattened();
        let mut examples = Vec::with_capacity(total);
        for root in batch {
            let (v, next) = logits.split_at(root.prior.len());
            logits = next;
            let probs = root.probabilities(v);
            let labels = &root.labels[method];
            for i in 0..v.len() {
                let g = (probs[i] - labels[i]) / B as f64;
                let current = f64::from(v[i]);
                let target = (current - total as f64 * g / 2.) as f32;
                let actual = f64::from((v[i] - target) * 2. / total as f32);
                let error = (actual - g).abs();
                assert!(error < 2e-6);
                max_error = max_error.max(error);
                peak = peak.max(f64::from(target.abs()));
                examples.push((root.features[i], [target]));
            }
        }
        assert!(logits.is_empty());
        let inputs: Vec<_> = examples.iter().collect();
        assert!(learner.update(&inputs)?.is_finite());
        n += inputs.len();
    }
    let fit_ns = start.elapsed().as_nanos() as u64;
    let weights = learner.model().export()?;
    let valid_start = Instant::now();
    let examples: Vec<_> = validation.iter().flat_map(|r| &r.features).collect();
    let out = learner.predictor().predict_batch(examples)?;
    let mut predictions = out.as_flattened();
    let mut gains = Vec::new();
    for root in validation {
        let (logits, next) = predictions.split_at(root.prior.len());
        predictions = next;
        let prob = root.probabilities(logits);
        let gain: f64 = prob
            .iter()
            .zip(&root.prior)
            .zip(&root.labels[0])
            .map(|((q, p), y)| y * (q / p).ln())
            .sum();
        assert!(gain.is_finite());
        gains.push(gain);
    }
    assert!(predictions.is_empty());
    let valid_ns = valid_start.elapsed().as_nanos() as u64;
    Ok(json!({
        "method":method,"rate":rate,"seed":seed,"weights":weights.data,
        "fit_ns":fit_ns,"validation_ns":valid_ns,"rows":n,
        "max_error":max_error,"peak":peak,"gains":gains
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input: Value = serde_json::from_reader(std::io::stdin().lock())?;
    let roots = |k: &str| {
        input[k]
            .as_array()
            .unwrap()
            .iter()
            .map(Root::read)
            .collect::<Vec<_>>()
    };
    let train = roots("training");
    let valid = roots("validation");
    let seed = input["seed"].as_u64().unwrap();
    for method in 0..train[0].labels.len() {
        for rate in numbers(&input["rates"]) {
            println!("{}", fit(&train, &valid, seed, method, rate)?);
        }
    }
    Ok(())
}
