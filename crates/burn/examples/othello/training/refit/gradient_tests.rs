use super::*;

#[test]
fn compare_each_layer_with_independent_loss_differences() -> Result<()> {
    let cases = dataset(2, 981)?;
    let case = cases.first().ok_or("missing test root")?;
    let config = config(2, 2);
    let weights = (0..config.parameters()?)
        .map(|i| 0.003 + (i % 13) as f32 * 0.001)
        .collect::<Vec<_>>();
    let run = |w: &[f32], flip| -> Result<Reference> {
        let mut r = Reference::new(config, w, flip)?;
        r.sample(
            0,
            &case.root.state,
            Some((&case.root, &case.target.info)),
            Some((-1., 1.)),
        )?;
        Ok(r)
    };
    let r = run(&weights, None)?;
    let gradient = r.gradient().collect::<Vec<_>>();
    assert_eq!(gradient.len(), weights.len());
    let mut start = 0;
    // Check the coefficient with the largest absolute derivative in
    // every convolution, in the policy and in the value head.
    for layer in r.filters.iter().chain([&r.policy, &r.value]) {
        let end = start + layer.len();
        let (offset, &exact) = gradient
            .get(start..end)
            .ok_or("missing gradient")?
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.abs().total_cmp(&y.abs()))
            .ok_or("empty gradient")?;
        assert!(exact.abs() > 1e-10);
        let mut w = weights.clone();
        let index = start + offset;
        let original = *w.get(index).ok_or("missing coefficient")?;
        let [a, b] = [original - 1e-5, original + 1e-5];
        *w.get_mut(index).ok_or("missing coefficient")? = a;
        let low = run(&w, None)?.loss;
        *w.get_mut(index).ok_or("missing coefficient")? = b;
        let high = run(&w, None)?.loss;
        let numeric = (high - low) / f64::from(b - a);
        assert!(
            (numeric - exact).abs() < 1e-7,
            "coefficient {index} {numeric} vs {exact}"
        );
        start = end;
    }
    let gate = Gate {
        sample: 0,
        layer: 4,
        cell: 18,
        channel: 1,
    };
    let changed = run(&weights, Some(gate))?;
    assert!(matches!(changed.probe.flips.as_slice(), [(_, Some(_))]));
    assert_eq!(changed.loss, r.loss);
    assert_eq!(changed.critic_grad, r.critic_grad);
    assert_eq!(changed.actor_grad, r.actor_grad);
    assert_ne!(changed.derivatives, r.derivatives);
    Ok(())
}

#[test]
fn mixed_loss_and_all_derivatives_interpolate_two_independent_objectives() -> Result<()> {
    let cases = dataset(2, 809)?;
    let case = cases.first().ok_or("missing root")?;
    let other = cases.last().ok_or("missing sibling")?;
    let config = config(2, 1);
    let weights = (0..config.parameters()?)
        .map(|i| 0.004 + (i % 19) as f32 * 0.001)
        .collect::<Vec<_>>();
    let label = PolicyLabel::new(Some(Rule::Boltzmann(0.5)), Some(0.25))?
        .ok_or("missing policy")?
        .targets(case)?;
    let run = |split, weight| -> Result<_> {
        let mut check = Reference::new(config, &weights, None)?;
        let policy = vec![(&case.root, &label)];
        let values = if split {
            Some(vec![(&other.root.state, ZeroSum(-0.75))])
        } else {
            None
        };
        check.batch(MiniBatch { policy, values }, weight)?;
        Ok(check)
    };
    let primary = run(false, None)?;
    let extra = run(true, None)?;
    assert!((primary.loss - extra.loss).abs() > 1e-8);
    assert!(run(false, Some(0.25)).is_err());
    for w in [0.1f32, 0.25, 0.8] {
        let mixed = run(true, Some(w))?;
        let w = f64::from(w);
        let expect = |a: f64, b: f64| w * a + (1. - w) * b;
        assert!((mixed.loss - expect(primary.loss, extra.loss)).abs() < 1e-12);
        for (g, (a, b)) in mixed
            .gradient()
            .zip(primary.gradient().zip(extra.gradient()))
        {
            assert!((g - expect(a, b)).abs() < 1e-12);
        }
        assert!(mixed.compare_derivatives(&[]).is_err());
        let mut entries = vec![0.; weights.len()];
        assert!(mixed.compare_derivatives(&entries).is_ok());
        *entries.last_mut().ok_or("empty gradient")? = f32::NAN;
        assert!(mixed.compare_derivatives(&entries).is_err());
    }
    Ok(())
}
