use super::*;
use crate::{
    Device, Mlp,
    supervised::{Objective::*, Supervised},
};

type TestResult = Result<(), Box<dyn std::error::Error>>;
const RATE: f64 = 0.003;

#[test]
fn independent_and_joint_targets_match_flex_updates() -> TestResult {
    let d = Device::flex();
    for parts in [
        &[(3, CrossEntropy)][..],
        &[(3, MeanSquaredError)],
        &[(2, CrossEntropy), (1, MeanSquaredError)],
        &[(2, MeanSquaredError), (3, CrossEntropy), (2, CrossEntropy)],
    ] {
        let c = parts.iter().map(|&(n, _)| n).sum::<usize>();
        let model = Mlp::new(3, 7, c, &d, 37)?;
        let mut fit = CpuFit::new(&model.export()?, parts, RATE)?;
        let mut learner = Supervised::with_heads(model, &d, parts, RATE)?;
        let rows = (0..5)
            .map(|i| {
                (
                    [i as f32 / 5., -0.5, 0.75],
                    (0..c).map(|j| ((i + j) % 3) as f32).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        let batches = [1, 5, 3]
            .into_iter()
            .map(|n| learner.prepare(&rows.iter().take(n).collect::<Vec<_>>()))
            .collect::<Result<Vec<_>, _>>()?;
        for _ in 0..4 {
            let observed = fit.fit(&batches)?;
            let expected = learner.fit_prepared(&batches)?;
            for (x, y) in observed.iter().zip(&expected) {
                assert!((x - y).abs() <= 2e-5 * (1. + y.abs()), "{x} {y}");
            }
            let weights = learner.model().export()?;
            for (x, y) in fit.weights().data.iter().zip(weights.data) {
                assert!((x - y).abs() < 1e-5, "{x} {y}");
            }
        }
    }
    Ok(())
}

#[test]
fn splitting_calls_or_rejecting_a_suffix_keeps_the_full_adam_clock() -> TestResult {
    let d = Device::flex();
    let model = Mlp::new(3, 9, 3, &d, 13)?;
    let heads = [(2, CrossEntropy), (1, MeanSquaredError)];
    let y = Supervised::with_heads(model.clone(), &d, &heads, RATE)?;
    let x = Supervised::new(model.clone(), &d, MeanSquaredError, RATE)?;
    let sample = ([0.25, 1., -0.75], [1., 2., -0.25]);
    let other = ([-1., 0.5, 0.25], [7., 0., 1.25]);
    let a = y.prepare(&[&sample, &other])?;
    let b = y.prepare(&[&other])?;
    let incompatible = x.prepare(&[&sample])?;
    let huge = y.prepare(&[&(sample.0, [1., 2., f32::MAX])])?;
    let base = model.export()?;
    let mut reference = CpuFit::new(&base, &heads, RATE)?;
    let expected = reference.fit([&a, &b].into_iter().cycle().take(32))?;
    let mut split = CpuFit::new(&base, &heads, RATE)?;
    let mut actual = split.fit([&a, &b].into_iter().cycle().take(16))?;
    let first = split.weights();
    assert!(matches!(split.fit([]), Err(Error::EmptyBatch)));
    assert!(matches!(
        split.fit([&b, &incompatible]),
        Err(Error::Dimensions)
    ));
    assert!(matches!(split.fit([&a, &huge]), Err(Error::NonFiniteLoss)));
    assert_eq!(first, split.weights());
    actual.extend(split.fit([&a, &b].into_iter().cycle().take(16))?);
    assert_eq!(actual, expected);
    assert_eq!(split.weights(), reference.weights());
    Ok(())
}

#[test]
fn invalid_initial_state_is_rejected_before_training() -> TestResult {
    let mut w = Mlp::new(3, 5, 2, &Device::flex(), 11)?.export()?;
    let heads = [(2, CrossEntropy)];
    assert!(matches!(
        CpuFit::new(&w, &heads, 0.),
        Err(Error::InvalidRate)
    ));
    assert!(matches!(
        CpuFit::new(&w, &[(1, MeanSquaredError)], RATE),
        Err(Error::Dimensions)
    ));
    w.data.clear();
    assert!(matches!(
        CpuFit::new(&w, &heads, RATE),
        Err(Error::Dimensions)
    ));
    Ok(())
}

#[test]
fn observed_hidden_rows_are_the_inputs_to_the_last_adjoint() -> TestResult {
    let device = Device::flex();
    let weights = MlpWeights {
        inputs: 1,
        hidden: 3,
        outputs: 1,
        data: vec![1., 0., -2., 0., 0., 1., 1., 1., -1., 0.],
    };
    let mut plan = CpuFit::new(&weights, &[(1, MeanSquaredError)], RATE)?;
    let reference = Supervised::new(
        Mlp::from_weights(&weights, &device)?,
        &device,
        MeanSquaredError,
        RATE,
    )?;
    let batch = reference.prepare(&[&([1.], [0.]), &([-1.], [0.])])?;
    assert!(matches!(
        plan.fit(std::iter::repeat(&batch)),
        Err(Error::Dimensions)
    ));
    assert_eq!(plan.weights(), weights);
    assert_eq!(plan.fit([&batch])?, [5.]);
    assert_eq!(plan.last_hidden(), [1., 0., 0., 0., 0., 3.]);
    assert_ne!(plan.weights(), weights);
    plan.fit([&batch])?;
    assert_ne!(plan.last_hidden(), [1., 0., 0., 0., 0., 3.]);
    Ok(())
}
