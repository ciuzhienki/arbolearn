use super::*;

#[test]
fn a_late_average_has_six_informative_intervals() -> io::Result<()> {
    let mut fit = Learner::new(913, LOSSES[0]);
    let mut plain = fit.clone();
    let mut late = Stream::new(336, Rule::Swa(7));
    let mut exponential = Stream::new(336, Rule::Ema(0.25));
    while fit.step < 336 {
        let batch = Task::Dispatch.batch(719, fit.step);
        late.observe(&batch);
        exponential.observe(&batch);
        fit.advance(&batch);
        plain.advance(&batch);
        let mut probe = None;
        late.snapshot(&fit, &mut probe, None)?;
        exponential.snapshot(&fit, &mut probe, None)?;
        if fit.step == 299 {
            late.restore_means()?;
            exponential.restore_means()?;
        }
        assert_eq!(fit, plain);
        assert_eq!(late.parameters[0], exponential.parameters[0]);
    }
    assert_eq!(late.blocks.map(|b| b.count), [0, 28, 28, 28, 28, 28, 28]);
    assert_eq!(exponential.blocks.map(|b| b.count), [28; 7]);
    Ok(())
}

#[test]
fn a_common_continuation_scores_frozen_choices() -> io::Result<()> {
    let mut stream = Stream::new(336, Rule::Ema(0.25));
    stream.seen = 2;
    let uniform = [1., 0., 0.].repeat(TRAIN);
    let fixed = [0., 1., 0.].repeat(TRAIN);
    stream.proxies[0].push(&uniform, &[])?;
    stream.proxies[1].push(&fixed, &[])?;
    stream.frozen[4] = 1.;
    let zero = Sample {
        reward: 0.,
        next: None,
    };
    let batch = [[
        zero,
        Sample {
            reward: 0.05,
            next: Some(1),
        },
        zero,
    ]; TRAIN];
    let before = stream.proxies.clone();
    stream.observe(&batch);
    assert_eq!(stream.blocks[0].mean, 1.);
    assert_eq!(before, stream.proxies);
    Ok(())
}

#[test]
fn disagreement_noise_reduces_the_fixed_fraction() {
    let mut block = Segment::default();
    block.add(0.);
    block.add(2.);
    let [weight, naive] = fractions(&[block; 6]);
    assert!((weight - 6. / 7.).abs() < 1e-12);
    assert_eq!(naive, 1.);
    assert_eq!(fraction(0., 0.), 0.);
    assert_eq!(fraction(-1., 0.), 0.);
    assert_eq!(fraction(1., 0.), 1.);
}
