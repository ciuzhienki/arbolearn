use super::*;

#[test]
fn interrupted_training_has_the_same_model_and_averages() -> ErrorResult<()> {
    let request = Input {
        seeds: [611, 4091, 15, 213],
        throughput: false,
        blind: false,
        witness: false,
        ends: [279, 601],
        rotation: 0,
    };
    let data = replay::generate(&request)?;
    let w = Mlp::new(3, 32, 3, &Device::flex(), 4091)?.export()?;
    let plan = data.schedule.decisions()?;
    let mut first = plan.start(&w, DecisionLoss::Huber)?;
    let mut second = plan.start(&w, DecisionLoss::Huber)?;
    let mut a = KINDS.map(|k| Running::new(k, &first.state.online.weights));
    let mut b = a.clone();
    for t in 1usize..=601 {
        assert_eq!(first.advance()?, second.advance()?);
        if t.is_multiple_of(14) {
            first.sync();
            second.sync();
        }
        for (run, history) in [(&first, &mut a), (&second, &mut b)] {
            for avg in history {
                if avg.due(t) {
                    avg.push(&run.state.online.weights);
                }
                avg.at(t);
            }
        }
        assert_eq!(first.state.online, second.state.online);
        assert_eq!(first.state.target, second.state.target);
        assert_eq!(a, b);
        if [13, 14, 15, 27, 279, 280, 281, 519, 600].contains(&t) {
            second = second.checkpoint().resume()?;
            b = b.clone();
        }
    }
    let expected = data.schedule.fit_cpu(&w)?;
    assert_eq!(first.models()?, (expected.online, expected.target));
    Ok(())
}

#[test]
#[should_panic(expected = "assertion")]
fn stale_clock() {
    Running::new(running::Kind::Copy, &[0.]).at(14);
}
