use super::{
    clock::{Clock, History, ORDER},
    *,
};

fn schedule(clock: Clock) -> (usize, usize) {
    match clock {
        Clock::H7 => (7, 7),
        Clock::H14 => (14, 14),
        Clock::H28 => (28, 28),
        _ => (28, 14),
    }
}

#[test]
fn linear_and_quadratic_paths() {
    for clock in ORDER {
        let (start, period) = schedule(clock);
        let mut history = History::new(clock);
        let mut frozen = [0.; 2];
        let mut age = 0;
        for t in 1usize..=672 {
            age += t - 1 - frozen[0] as usize;
            history.after(t, &[t as f32, (t * t) as f32], &mut frozen);
            if t >= start && t.is_multiple_of(period) {
                let l = if matches!(clock, Clock::Smooth | Clock::Ends | Clock::Middle) {
                    t - 7
                } else {
                    t
                };
                let d = match clock {
                    Clock::Smooth => 98. / 3.,
                    Clock::Ends => 49.,
                    _ => 0.,
                };
                assert_eq!(frozen, [l as f32, ((l * l) as f64 + d) as f32]);
            }
            if BUDGETS.iter().any(|&n| readout::date(n, t).is_some()) {
                assert!(t >= start && t.is_multiple_of(period));
            }
            if BUDGETS.contains(&t)
                && matches!(
                    clock,
                    Clock::Smooth | Clock::Ends | Clock::Middle | Clock::H28
                )
            {
                assert_eq!(2 * age, t * 27);
            }
        }
    }
}

fn input(throughput: bool) -> Input {
    Input {
        seeds: [121, 23, 34, 56],
        throughput,
        blind: false,
        witness: false,
        rotation: 0,
        recipe: std::array::from_fn(|_| (0..7).map(|a| [a, 0]).collect()),
    }
}

#[test]
fn restore_partial_windows() -> ErrorResult<()> {
    let data = replay::generate(&input(true))?;
    let plan = data.schedule.decisions()?;
    let w = Mlp::new(3, 32, 3, &Device::flex(), 23)?.export()?;
    for clock in ORDER {
        let mut a = plan.start(&w, DecisionLoss::Huber)?;
        let mut b = plan.start(&w, DecisionLoss::Huber)?;
        let mut first = History::new(clock);
        let mut second = History::new(clock);
        for t in 1..=85 {
            assert_eq!(a.advance()?, b.advance()?);
            first.after(t, &a.state.online.weights, &mut a.state.target);
            second.after(t, &b.state.online.weights, &mut b.state.target);
            assert_eq!(a.state.online, b.state.online);
            assert_eq!(a.state.target, b.state.target);
            assert_eq!(first, second);
            if [13, 14, 20, 21, 26, 28, 35, 41, 55, 63, 70].contains(&t) {
                b = b.checkpoint().resume()?;
                second = second.clone();
            }
        }
    }
    Ok(())
}

#[test]
fn hard_copy_matches_full_fit() -> ErrorResult<()> {
    let data = replay::generate(&input(false))?;
    let plan = data.schedule.decisions()?;
    let w = Mlp::new(3, 32, 3, &Device::flex(), 23)?.export()?;
    let reference = data.schedule.fit_cpu(&w)?;
    let mut history = History::new(Clock::H28);
    let mut run = plan.start(&w, DecisionLoss::Huber)?;
    for (t, update) in reference.updates.iter().enumerate() {
        let report = run.advance()?.unwrap();
        assert_eq!(report.huber, update.loss);
        history.after(t + 1, &run.state.online.weights, &mut run.state.target);
    }
    assert_eq!(run.models()?, (reference.online, reference.target));
    Ok(())
}
