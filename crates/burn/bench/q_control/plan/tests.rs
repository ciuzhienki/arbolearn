use super::super::plan::MlpSchedule;
use super::*;
use crate::MlpWeights;

use super::_fits::check_fit;

#[test]
fn fixed_schedules_match_incremental_updates_for_both_selectors() -> Result<(), Error> {
    let dev = device();
    for &(inputs, hidden, outputs) in &[(1, 1, 3), (3, 13, 5), (8, 17, 9), (5, 36, 3)] {
        let mut a = row();
        a.observation.state = (0..inputs).map(|i| 0.15 * (i as f32 - 1.)).collect();
        a.next.observation.state = vec![0.7; inputs];
        let mut b = a.clone();
        b.observation.state = vec![-0.4; inputs];
        b.action = 1;
        b.next.observation.actions = (0..outputs).rev().collect();
        b.next.discount = 0.7;
        b.next.reward = -1.5;
        let mut closed = a.clone();
        closed.next = Step::terminal(Discrete::new(vec![], []), 2.);
        let mut zero = a.clone();
        zero.next.observation = Discrete::new(vec![], []);
        zero.next.discount = 0.;
        let batch = [&a, &closed, &b, &zero, &a];
        for rule in [Rule::Double, Rule::Dqn] {
            let cfg = DqnConfig {
                rule,
                gamma: 0.75,
                sync_every: 3,
                learning_rate: 0.003,
            };
            let model = Mlp::new(inputs, hidden, outputs, &dev, 146)?;
            let initial = model.export()?;
            let mut agent = Dqn::new(model, &dev, cfg)?;
            let mut program = MlpSchedule::new(inputs, outputs, cfg)?;
            let mut reference = vec![];
            for step in 0..8 {
                let rows: &[_] = match step % 3 {
                    0 => &batch,
                    1 => &[&closed],
                    _ => &[&b, &a],
                };
                if step == 2 || step == 5 {
                    let returns = [-3., 0.125];
                    program.push_returns(rows, &returns)?;
                    reference.push(agent.update_returns(rows, &returns)?);
                } else {
                    program.push(rows)?;
                    reference.push(agent.update(rows)?);
                }
            }
            #[cfg(feature = "cpu-fast")]
            let run = || program.fit_cpu(&initial);
            #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
            let mut graph = program.prepare_cuda(0, hidden)?;
            #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
            let mut run = || graph.fit(&initial);
            let fit = run()?;
            assert_eq!(run()?, fit);
            check_fit(&fit.updates, &fit.online, &fit.target, &reference, &agent)?;
            #[cfg(feature = "cpu-fast")]
            for width in [1, 2, 4] {
                let mut expected = fit.updates.chunks_exact(width);
                let grouped = program.fit_cpu_groups(&initial, width, |reports| {
                    assert_eq!(Some(reports), expected.next());
                    Ok(())
                })?;
                assert_eq!(expected.next(), None);
                assert_eq!(grouped, fit);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cpu-fast")]
#[test]
fn rejected_batches_and_fits_do_not_change_a_reusable_schedule() -> Result<(), Error> {
    let good = row();
    let initial = Mlp::new(1, 7, 3, &device(), 5)?.export()?;
    let mut program = MlpSchedule::new(1, 3, DqnConfig::default())?;
    assert_eq!(program.fit_cpu(&initial), Err(Error::EmptyBatch));
    program.push(&[&good])?;
    let expected = program.fit_cpu(&initial)?;
    assert_eq!(expected.target, initial);
    let mut invalid = row();
    invalid.next.observation.actions.push(3);
    assert_eq!(program.push(&[&good, &invalid]), Err(Error::ActionSlot));
    assert_eq!(
        program.push_returns(&[&good], &[f64::NAN]),
        Err(Error::ValueTarget)
    );
    let mut bad = initial.clone();
    bad.outputs = 1;
    assert_eq!(program.fit_cpu(&bad), Err(Error::Dimensions));
    bad = initial.clone();
    bad.data.fill(f64::INFINITY);
    assert_eq!(program.fit_cpu(&bad), Err(Error::Output));
    bad.data.fill(f64::from(f32::MAX));
    assert!(program.fit_cpu(&bad).is_err());
    assert_eq!(program.fit_cpu(&initial)?, expected);
    program.push(&[&good])?;
    let expected = program.fit_cpu(&initial)?;
    for width in [0, 3] {
        assert_eq!(
            program.fit_cpu_groups(&initial, width, |_| Err(Error::Output)),
            Err(Error::InvalidInterval)
        );
    }
    let mut seen = 0;
    let result = program.fit_cpu_groups(&initial, 1, |group| {
        seen += group.len();
        Err(Error::Output)
    });
    assert_eq!(result, Err(Error::Output));
    assert_eq!(seen, 1);
    assert_eq!(program.fit_cpu(&initial)?, expected);
    Ok(())
}

#[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
#[test]
fn cuda_reuses_the_same_graph_after_failed_and_changing_fits() -> Result<(), Error> {
    let dev = device();
    let a = Mlp::new(1, 5, 3, &dev, 21)?.export()?;
    let b = Mlp::new(1, 5, 3, &dev, 94)?.export()?;
    let mut program = MlpSchedule::new(1, 3, DqnConfig::default())?;
    assert!(matches!(program.prepare_cuda(0, 5), Err(Error::EmptyBatch)));
    program.push_returns(&[&row()], &[4.])?;
    assert!(matches!(program.prepare_cuda(0, 0), Err(Error::Dimensions)));
    let mut graph = program.prepare_cuda(0, 5)?;
    let expected = graph.fit(&a)?;
    assert_eq!(expected.target, a);
    let mut broken = a.clone();
    broken.data.fill(f64::from(f32::MAX));
    assert_eq!(graph.fit(&broken), Err(Error::NonFiniteLoss));
    broken.data.pop();
    assert_eq!(graph.fit(&broken), Err(Error::Dimensions));
    assert_eq!(graph.fit(&b)?.target, b);
    assert_eq!(graph.fit(&a)?, expected);
    Ok(())
}

#[cfg(feature = "cpu-fast")]
#[test]
fn an_overflowing_gradient_never_reaches_the_group_reader() -> Result<(), Error> {
    let initial = MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 1,
        data: vec![1., 0., 0., 0.],
    };
    let mut program = MlpSchedule::new(1, 1, DqnConfig::default())?;
    let mut sample = row();
    sample.action = 0;
    sample.observation = Discrete::new(vec![0.], [0]);
    program.push_returns(&[&sample], &[0.])?;
    // The output remains zero, so the loss is 1.5. The head gradient
    // is -1e20 and its square overflows before the second Adam update.
    sample.observation = Discrete::new(vec![1e20], [0]);
    program.push_returns(&[&sample], &[2.])?;
    for (width, expected) in [(1, 1), (2, 0)] {
        let mut seen = 0;
        let result = program.fit_cpu_groups(&initial, width, |reports| {
            seen += reports.len();
            Ok(())
        });
        assert_eq!(result, Err(Error::NonFiniteLoss));
        assert_eq!(seen, expected);
    }
    Ok(())
}

#[test]
fn cancelling_head_scores_use_the_same_reduction_tree() -> Result<(), Error> {
    let mut data = vec![0.; 25];
    data[8..11].copy_from_slice(&[16777216., 1., 1.]);
    data[16..19].copy_from_slice(&[1., -16777216., 1.]);
    let weights = MlpWeights {
        inputs: 1,
        hidden: 8,
        outputs: 1,
        data,
    };
    let mut example = row();
    example.action = 0;
    example.observation = Discrete::new(vec![0.], [0]);
    example.next.observation = Discrete::new(vec![0.], [0]);
    let mut schedule = MlpSchedule::new(1, 1, DqnConfig::default())?;
    schedule.push_returns(&[&example], &[0.])?;
    #[cfg(feature = "cpu-fast")]
    let fit = schedule.fit_cpu(&weights)?;
    #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
    let fit = schedule.prepare_cuda(0, 8)?.fit(&weights)?;
    assert_eq!(fit.updates[0].loss, 0.5);
    Ok(())
}
