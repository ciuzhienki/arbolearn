use super::*;

#[test]
fn translation_shortens_episodes_and_drops_unobserved_tails() {
    let mut rows = collect(12, 3).unwrap();
    for (i, row) in rows.iter_mut().enumerate() {
        row.next.observation.state = [0.25 * (i + 1) as f32, 0., 0., 0.];
    }
    rows[2].next.end = End::Terminated;
    rows[2].next.observation.state[0] = 2.5;
    let mut data = vec![];
    translated_samples(&rows, 2., &mut data);
    assert_eq!(
        data.iter().map(|x| x.1[0]).collect::<Vec<_>>(),
        [1., 1. + GAMMA]
    );
    translated_samples(&rows, -1., &mut data);
    assert_eq!(data.len(), 2);
    translated_samples(&rows, 0., &mut data);
    assert_eq!(data.len(), 5);
}

#[test]
fn position_swap_changes_only_the_effect_of_translation() -> Result<()> {
    let rows = collect(51, 2048)?;
    let original = Forecast::fit(&rows)?;
    let shifted = augment(&original, &rows)?;
    let exchanged = position(&original, &shifted)?;
    for sample in rows.iter().step_by(41) {
        let mut state = sample.observation.state;
        let old = quadratic(state, sample.action);
        state[0] = 0.;
        let center = quadratic(state, sample.action);
        let effect = |f: &Forecast| {
            let [a] = f.returns.predict(old);
            let [b] = f.returns.predict(center);
            a - b
        };
        assert_eq!(
            original.returns.predict(center),
            exchanged.returns.predict(center)
        );
        assert!((effect(&shifted) - effect(&exchanged)).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn controls_share_the_dynamics_and_base_scores() -> Result<()> {
    let rows = collect(17, 2048)?;
    let f = Forecast::fit(&rows)?;
    let augmented = augment(&f, &rows)?;
    assert_eq!(f.delta, augmented.delta);
    let result = play(&f, Original, 8, 927, 2, 0.2)?;
    assert_eq!(
        result.score,
        f.score(CartPole::default(), Guided(8), 927, 2)?
            .mean_reward()
    );
    assert!(result.predictions > 0);
    assert_eq!(physics(&[0.; 4], 3), Err("invalid push"));
    Ok(())
}
