use super::*;

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 2e-12 * (a.abs() + b.abs() + 1.),
        "{a} vs {b}"
    );
}

fn integrator(discount: f64) -> Result<Regulator<1, 1>, Error> {
    let unit = Linear::from_weights([[1.]])?;
    Regulator::new(
        unit.clone(),
        unit,
        Quadratic::diagonal([1.])?,
        [1.],
        discount,
    )
}

#[test]
fn two_steps_equal_an_explicit_minimum() -> Result<(), Error> {
    // x² + a² + (x+a)² + b² + (x+a+b)²
    // b = -(x+a)/2, a = -3x/5, minimum = 8x²/5.
    let model = integrator(1.)?;
    let target = Quadratic::diagonal([1.])?;
    let feedback = model.plan(NonZeroU32::MIN.saturating_add(1), &target)?;
    for x in [-7., -1., 0., 1., 3.] {
        let [a] = feedback.actor().predict([x]);
        close(a, -0.6 * x);
        close(feedback.value().cost([x]), 1.6 * x * x);
        close(feedback.extra([x], [a]), 0.);
        for other in [-4., 0., 1.] {
            close(feedback.extra([x], [other]), 2.5 * (other - a).powi(2));
        }
    }
    Ok(())
}

#[test]
fn coupled_controls_preserve_the_cost_for_every_root_action() -> Result<(), Error> {
    let state = Linear::from_weights([[1., 0.4, 0.], [0., 1., 0.3], [0.1, 0.2, 0.2]])?;
    let control = Linear::from_weights([[0., 0.8, -1.], [0.2, -0.2, 1.]])?;
    let cost = Quadratic::diagonal([0., 0.25, 1.])?;
    // Coupled terminal cost of rank two with a completely unobserved output.
    let factor = Linear::from_weights([[2., -0.7, 0.], [-1., 2., 0.], [0.5, 0.1, 0.]])?;
    let target = Quadratic::from_factor(&factor);
    let model = Regulator::new(
        state.clone(),
        control.clone(),
        cost.clone(),
        [0.5, 1.5],
        0.9,
    )?;
    let root = model.backup(&target)?;
    for x in [[3., 1., -1.], [-0.5, 0., 4.], [0.; 3]] {
        let best = root.actor().predict(x);
        let optimum = root.value().cost(x);
        close(root.extra(x, best), 0.);
        for u in [best, [0., 1.], [1., 0.], [0.; 2], [-1.2, 0.1]] {
            let [a, b, c] = state.predict(x);
            let [d, e, f] = control.predict(u);
            let leaf = factor.predict([a + d, b + e, c + f]);
            let direct =
                cost.cost(x) + dot(&[0.5, 1.5], &u.map(|v| v * v)) + 0.9 * dot(&leaf, &leaf);
            assert!(root.extra(x, u) >= 0.);
            close(optimum + root.extra(x, u), direct);
        }
    }
    Ok(())
}

#[test]
fn weak_control_and_zero_discount_keep_the_state_cost() -> Result<(), Error> {
    let target = Quadratic::diagonal([1e280])?;
    let zero = integrator(0.)?.backup(&target)?;
    assert_eq!(zero.actor().predict([2.]), [0.]);
    close(zero.value().cost([2.]), 4.);
    let unit = Linear::from_weights([[1.]])?;
    let disabled = Regulator::new(
        unit,
        Linear::from_weights([[0.]])?,
        Quadratic::diagonal([0.])?,
        [0.5],
        0.25,
    )?;
    let step = disabled.backup(&target)?;
    close(step.value().cost([2.]), 1e280);
    close(step.extra([2.], [3.]), 4.5);
    // With control, subtracting the optimal improvement from 1e280
    // directly would erase the entire residual.
    let exact = integrator(1.)?.backup(&target)?;
    close(exact.value().cost([2.]), 8.);
    let [optimal] = exact.actor().predict([2.]);
    close(optimal, -2.);
    Ok(())
}

#[test]
fn invalid_costs_and_overflow_are_errors() -> Result<(), Error> {
    for bad in [-1., f64::NAN, f64::INFINITY] {
        assert!(matches!(Quadratic::diagonal([bad]), Err(Error::StateCost)));
        assert!(matches!(integrator(bad), Err(Error::Discount)));
    }
    assert!(matches!(integrator(1.001), Err(Error::Discount)));
    assert!(Quadratic::<0>::diagonal([]).is_err());
    let unit = Linear::from_weights([[1.]])?;
    let stage = Quadratic::diagonal([0.])?;
    for bad in [-1., 0., f64::NAN, f64::INFINITY] {
        assert!(matches!(
            Regulator::new(unit.clone(), unit.clone(), stage.clone(), [bad], 1.),
            Err(Error::Effort)
        ));
    }
    let explosive = Regulator::new(Linear::from_weights([[f64::MAX]])?, unit, stage, [1.], 1.)?;
    assert!(matches!(
        explosive.backup(&Quadratic::diagonal([4.])?),
        Err(Error::Linear(super::super::Error::NonFinite))
    ));
    Ok(())
}

#[cfg(feature = "search")]
#[test]
fn sampled_root_recovers_the_continuous_optimum_when_offered()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::sampled::{HalvingBudget, HalvingRoot};

    let target = Quadratic::diagonal([1.])?;
    let step = integrator(1.)?.backup(&target)?;
    let state = [2.];
    let action = step.actor().predict(state);
    let budget = HalvingBudget {
        episodes: 7,
        initial_rounds: 1,
        finalists: 1,
    };
    let mut root = HalvingRoot::new(vec![[0.], [-2.], action, [1.]], 44, budget)?;
    while let Some(request) = root.next_request() {
        let &[a] = root.actions().get(request.slot).ok_or("unknown slot")?;
        let reward = -(4. + a * a + target.cost([2. + a]));
        close(reward, -step.value().cost(state) - step.extra(state, [a]));
        root.submit(request, &vec![reward; request.episodes])?;
    }
    assert_eq!(root.finish().ok_or("incomplete")?.slots(), [2]);
    Ok(())
}

#[test]
fn tiny_pivots_preserve_large_state_components() -> Result<(), Error> {
    let d = f64::from_bits(1);
    let factor = Linear::from_weights([[d, d], [1., 1.]])?;
    let cost = Quadratic::from_factor(&factor);
    let model = Regulator::new(
        Linear::from_weights([[0.; 2]; 2])?,
        Linear::from_weights([[0.; 2]])?,
        cost.clone(),
        [1.],
        0.,
    )?;
    let step = model.backup(&cost)?;
    close(step.value().cost([0., 1.]), 2.);
    Ok(())
}

#[test]
fn a_rotation_can_contribute_even_if_its_coefficient_underflows() -> Result<(), Error> {
    let large = Linear::from_weights([[1e200]])?;
    let model = Regulator::new(
        large.clone(),
        large,
        Quadratic::diagonal([0.])?,
        [1e-100],
        1.,
    )?;
    let step = model.backup(&Quadratic::diagonal([1e200])?)?;
    // u = -x cancels the successor to working precision. Paying for
    // control still costs 1e-100 x², even though 1e-50 / 1e300 is zero.
    close(step.value().cost([1e50]), 1.);
    Ok(())
}
