use super::*;

#[test]
fn returns_include_all_starts_and_only_chosen_actions() {
    let table: Batch = std::array::from_fn(|i| {
        std::array::from_fn(|a| Sample {
            reward: if a == 2 { 1. } else { 0. },
            next: (i % 6 < 4).then_some(i / 2 * 2 + 2),
        })
    });
    let expected = (3.0 + 2.0 * GAMMA + GAMMA * GAMMA) / 3.0;
    assert!((payoff(&table, &[2; TRAIN]) - expected).abs() < 1e-12);
    assert_eq!(payoff(&table, &[0; TRAIN]), 0.);
}

#[test]
fn score_ties_prefer_the_lower_action_and_uniform() {
    assert_eq!(action([1., 1., 0.]), 0);
    assert_eq!(action([0., 1., 1.]), 1);
    assert_eq!(choose(&[1., 1. + 0.5e-10, 0.]), 0);
    assert_eq!(choose(&[0., 0.8e-10, 1.6e-10]), 1);
}

#[test]
fn extension_uses_the_same_batches_without_advancing_the_learner() -> io::Result<()> {
    let mut fit = Learner::new(319, loss::LOSSES[0]);
    let source = Task::Reserve;
    let batches: [Batch; 7] = std::array::from_fn(|i| source.batch(27, i));
    let mut costs = Costs::default();
    let mut stream = History::new(336, 3, 2, false, true);
    while fit.step < 336 {
        fit.advance(&source.batch(63, fit.step));
        stream.update(&fit, &batches, &mut costs)?;
    }
    assert_eq!(fit.step, 336);
    let extended = stream.extra.as_ref().unwrap();
    let mut independent = Learner::new(319, loss::LOSSES[0]);
    let mut index = 0;
    for step in 1..=343 {
        if step <= 336 {
            independent.advance(&source.batch(63, step - 1));
        } else {
            independent.advance(&batches[step - 337]);
        }
        if step == 336 {
            assert_eq!(fit, independent);
        }
        if step == (4 + index) * 343 / 12 {
            assert_eq!(
                extended.witness.as_ref().unwrap()[index],
                independent.online
            );
            index += 1;
        }
    }
    assert_eq!(index, 9);
    Ok(())
}
