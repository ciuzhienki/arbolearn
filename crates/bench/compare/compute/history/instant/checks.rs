use super::{super::Groups, *};

fn input(throughput: bool) -> Input {
    Input {
        seeds: [121, 23, 34, 56],
        throughput,
        blind: false,
        witness: false,
        rotation: 0,
        recipe: std::array::from_fn(|_| (0..10).map(|a| [a, 0]).collect()),
    }
}

#[test]
fn unit_and_extreme_errors() -> ErrorResult<()> {
    let group = Groups(vec![]);
    let mut slopes = [0.; 4];
    let errors = [0.25, -1., 2., -3.];
    let huber = group.differentiate(DecisionLoss::Huber, &errors, &[0.; 4], &mut slopes)?;
    assert_eq!(slopes, [0.0625, -0.25, 0.25, -0.25]);
    let square = group.differentiate(DecisionLoss::Squared, &errors, &[0.; 4], &mut slopes)?;
    assert_eq!(slopes, [0.0625, -0.25, 0.5, -0.75]);
    assert_eq!(square.huber, huber.objective);
    assert_eq!(square.objective, 14.0625 / 8.);
    Ok(())
}

#[test]
fn optimizer_is_identical_to_copying_every_step() -> ErrorResult<()> {
    for throughput in [false, true] {
        let data = replay::generate(&input(throughput))?;
        let w = Mlp::new(3, 32, 3, &Device::flex(), 23)?.export()?;
        let plan = data.schedule.decisions()?;
        for loss in [DecisionLoss::Huber, DecisionLoss::Squared] {
            let mut direct = plan.start(&w, loss)?;
            let mut copied = plan.start(&w, loss)?;
            let mut probe = clock::History::new(1);
            probe.activate(&mut direct);
            for t in 1..=672 {
                let report = direct.advance()?.expect("step");
                assert_eq!(Some(report), copied.advance()?);
                assert_eq!(direct.state.online, copied.state.online);
                assert_eq!(direct.work.targets, copied.work.targets);
                assert_eq!(direct.work.lag_choices, copied.work.lag_choices);
                assert_eq!(direct.grad, copied.grad);
                assert!(direct.state.target.is_empty());
                probe.observe(&direct, report.objective);
                copied.sync();
                if [1, 13, 14, 28, 335, 336, 671].contains(&t) {
                    direct = direct.checkpoint().resume()?;
                }
            }
            assert!(direct.advance()?.is_none());
        }
    }
    Ok(())
}

#[test]
fn fixed_reference() -> ErrorResult<()> {
    let mut data = replay::generate(&input(false))?;
    let w = Mlp::new(3, 32, 3, &Device::flex(), 23)?.export()?;
    for period in [7, 14, 28] {
        data.schedule.config.sync_every = period;
        let expected = data.schedule.fit_cpu(&w)?;
        let plan = data.schedule.decisions()?;
        let mut run = plan.start(&w, DecisionLoss::Huber)?;
        let mut clock = clock::History::new(usize::try_from(period)?);
        for (i, step) in expected.updates.iter().enumerate() {
            assert_eq!(run.advance()?.expect("step").huber, step.loss);
            clock.after(i + 1, &run.state.online.weights, &mut run.state.target);
        }
        assert_eq!(run.models()?, (expected.online, expected.target));
    }
    Ok(())
}
