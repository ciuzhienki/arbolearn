use super::*;
use loss::Moment;
use task::features;

fn close(left: f64, right: f64) {
    assert!((left - right).abs() < 1e-8, "{left} versus {right}");
}

#[test]
fn numerical_gradients_include_the_mean_and_detach_labels() {
    for loss in LOSSES {
        for target in [[1., 0.2, -0.5], [3., -2., 0.], [0.2, 0.2, 0.2]] {
            let q = [-0.27, 0.52, 0.84];
            let values = |prediction| {
                let mut evidence = [Moment { mean: 1., m2: 2. }; 3];
                loss.gradient(prediction, target, &mut evidence, 4)
            };
            let (_, slopes) = values(q);
            for i in 0..3 {
                let offset = |delta| {
                    let mut shifted = q;
                    shifted[i] += delta;
                    values(shifted).0.objective
                };
                close(slopes[i], (offset(1e-6) - offset(-1e-6)) / 2e-6);
            }
        }
    }
}

#[test]
fn ranking_uses_only_past_observations() {
    let mut evidence = [Moment::default(); 3];
    for (step, y) in [[1., 0., -1.], [3., 0., -3.], [-1., -1., -1.]]
        .into_iter()
        .enumerate()
    {
        let (loss, _) = Loss::Reliable.gradient([0.; 3], y, &mut evidence, step);
        close(loss.rank_scale, if step == 2 { 2. } else { 0. });
    }
    let (baseline, _) = Loss::Warm.gradient([0.; 3], [0.; 3], &mut [Moment::default(); 3], 0);
    close(baseline.rank_scale, 3.);
}

#[test]
fn training_is_closed_under_all_sampled_transitions() {
    for task in [Task::Dispatch, Task::Reserve, Task::Service] {
        for i in 0..100 {
            for (row, actions) in task.batch(91, i).into_iter().enumerate() {
                for sample in actions {
                    if let Some(next) = sample.next {
                        assert!(next < TRAIN);
                        assert_eq!(features(row)[0], features(next)[0]);
                        assert_eq!(features(row)[1] + 1., features(next)[1]);
                    } else {
                        assert_eq!(features(row)[1], 1.);
                    }
                }
            }
        }
    }
    for i in TRAIN..STATES {
        assert!((0..TRAIN).all(|j| features(i)[0] != features(j)[0]));
    }
}

#[test]
fn every_stream_resumes_inside_a_target_period() -> io::Result<()> {
    let mut plain = Learner::new(9, Loss::Reliable);
    let mut resumed = plain.clone();
    let mut streams = BUDGETS.map(Stream::new);
    for i in 0..BUDGETS[1] {
        let batch = Task::Service.batch(71, i);
        let metrics = resumed.advance(&batch);
        assert_eq!(plain.advance(&batch), metrics);
        for stream in &mut streams {
            stream.observe(&resumed, metrics, TRAIN, false)?;
        }
        if matches!(
            resumed.step,
            27 | 28 | 29 | 112 | 299 | 335 | 336 | 337 | 671
        ) {
            interrupt(&mut resumed, &mut streams, Loss::Reliable)?;
        }
        assert_eq!(plain, resumed);
    }
    Ok(())
}

#[test]
fn online_weights_match_direct_combinations_and_reject_corruption() -> io::Result<()> {
    for (rule, expected) in [
        (Rule::Uniform, 4.),
        (Rule::Swa(2), 5.5),
        (Rule::Ema(0.25), 3.125),
        (Rule::Stable, 8.),
        (Rule::Confidence, 4.),
        (Rule::Neutral, 5.),
    ] {
        let mut avg = Average::new(rule, 3);
        for (i, (value, gap)) in [(1., 1.), (3., 1.), (8., -1.)].into_iter().enumerate() {
            avg.push(&[value, -value], &[vec![gap, 0.], vec![0.]])?;
            if i == 0 && rule == Rule::Swa(2) {
                assert_eq!(avg.weights(), None);
            }
            let mut bytes = Vec::new();
            avg.write(&mut bytes)?;
            assert_eq!(Average::read(&mut &bytes[..])?, avg);
            bytes.pop();
            assert!(Average::read(&mut &bytes[..]).is_err());
            bytes[0] ^= 1;
            assert!(Average::read(&mut &bytes[..]).is_err());
        }
        let weights = avg.weights().unwrap();
        close(weights[0], expected);
        close(weights[1], -expected);
        assert!(avg.push(&[5., 5.], &[]).is_err());
    }
    Ok(())
}

#[test]
fn invalid_inputs_never_advance_an_average() -> io::Result<()> {
    let mut avg = Average::new(Rule::Confidence, 2);
    avg.push(&[1.], &[vec![0., 1.]])?;
    let old = avg.clone();
    for (model, probe) in [
        (vec![1.], vec![0.]),
        (vec![1.], vec![0., 1., 2.]),
        (vec![1., 2.], vec![1., 0.]),
        (vec![f64::NAN], vec![0., 1.]),
        (vec![1.], vec![0., f64::INFINITY]),
    ] {
        assert!(avg.push(&model, &[probe]).is_err());
        assert_eq!(avg, old);
    }
    for rule in [Rule::Swa(0), Rule::Swa(3), Rule::Ema(0.), Rule::Ema(1.1)] {
        assert!(Average::new(rule, 2).push(&[1.], &[]).is_err());
    }
    Ok(())
}

#[test]
fn reversal_and_malformed_mass_are_observable() -> io::Result<()> {
    for rule in [Rule::Stable, Rule::Confidence, Rule::Surprise] {
        let mut model = Average::new(rule, 3);
        for _ in 0..2 {
            model.push(&[1.], &[vec![0., 1.]])?;
        }
        let weight = model.push(&[2.], &[vec![1., 0.]])?;
        close(weight, if rule == Rule::Surprise { 0.2 } else { 1. });
        if rule == Rule::Stable {
            close(model.mass(), 1.);
        }
        model.validate_for(rule, 3, 3, 1, &[2])?;
        assert!(model.validate_for(rule, 3, 2, 1, &[2]).is_err());
        assert!(model.validate_for(rule, 3, 3, 1, &[3]).is_err());
    }
    for rule in [Rule::Uniform, Rule::Ema(0.25), Rule::Swa(1)] {
        let mut model = Average::new(rule, 1);
        model.push(&[1.], &[])?;
        let mut bytes = Vec::new();
        model.write(&mut bytes)?;
        bytes[36..44].copy_from_slice(&0.5_f64.to_le_bytes());
        assert!(Average::read(&mut &bytes[..]).is_err());
        bytes[36..44].copy_from_slice(&1_f64.to_le_bytes());
        bytes[68..76].copy_from_slice(&f64::MAX.to_le_bytes());
        assert!(Average::read(&mut &bytes[..]).is_err());
    }
    Ok(())
}
