use super::checkpoint::Verified;
use super::*;
use crate::{DqnConfig, dqn::Row};
use arbolearn::rl::{Discrete, Step};

#[test]
fn repeated_and_new_features_preserve_rows_or_fall_back() -> Result<()> {
    for batches in 1..=2 {
        let mut replay = MlpSchedule::new(1, 2, DqnConfig::default())?;
        for batch in 0..batches {
            let row = |value| Row {
                observation: Discrete::new([value], [0, 1]),
                action: 0,
                info: (),
                next: Step::terminal(Discrete::new([0.], []), 0.5),
            };
            let a = row(if batch == 0 { -0. } else { 1. });
            let b = row(if batch == 0 { 0. } else { 2. });
            replay.push(&[&a, &b])?;
        }
        let plan = replay.decisions()?;
        let index = Index::new(&plan);
        assert_eq!(index.is_some(), batches == 1);
        let initial = MlpWeights {
            inputs: 1,
            hidden: 1,
            outputs: 2,
            data: vec![0.7, 0.1, 0.5, -0.5, 0.2, 0.1],
        };
        let mut plain = plan.start(&initial, DecisionLoss::Huber)?;
        let mut tested = plan.start(&initial, DecisionLoss::Huber)?;
        let mut cache = index.as_ref().map(|catalog| catalog.attach(&tested));
        for _ in 0..batches {
            assert_eq!(
                loss_bits(plain.advance()?),
                loss_bits(cache::step(&mut tested, &mut cache)?)
            );
            assert_eq!(state(&plain), state(&tested));
        }
        assert_eq!(cache::step(&mut tested, &mut cache)?, None);
    }
    Ok(())
}

fn state(run: &CpuRun<'_>) -> (usize, usize, Vec<u32>) {
    let adam = &run.state.online;
    let values = adam
        .weights
        .iter()
        .chain(&adam.first)
        .chain(&adam.second)
        .chain(&run.state.target)
        .map(|v| v.to_bits())
        .collect();
    (run.completed(), adam.updates, values)
}

fn loss_bits(loss: Option<Losses>) -> Option<(u32, u32)> {
    loss.map(|x| (x.huber.to_bits(), x.objective.to_bits()))
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn activations_and_gradients_match_through_a_target_copy() -> Result<()> {
    for task in TASKS {
        let data = Case {
            task,
            seed: 901_000_003,
            steps: 36,
        }
        .data()?;
        let replay = schedule(&data)?;
        let plan = replay.decisions()?;
        let index = Index::new(&plan).ok_or("missing repeated observations")?;
        for k in 0..2 {
            let init = initial(&data, k)?;
            let mut plain = plan.start(&init, objective(k))?;
            let mut tested = plan.start(&init, objective(k))?;
            let mut cache = Some(index.attach(&tested));
            for i in 1..=data.spec.steps {
                let loss = plain.advance()?;
                assert_eq!(
                    loss_bits(loss),
                    loss_bits(cache::step(&mut tested, &mut cache)?)
                );
                assert_eq!(
                    bits(&plain.work.activations),
                    bits(&tested.work.activations)
                );
                assert_eq!(bits(&plain.work.targets), bits(&tested.work.targets));
                assert_eq!(bits(&plain.grad), bits(&tested.grad));
                assert_eq!(state(&plain), state(&tested));
                if i % PERIOD == 0 || i == 17 {
                    plain.sync();
                    tested.sync();
                }
            }
        }
    }
    Ok(())
}

#[test]
fn interrupted_replay_rejects_other_generations() -> Result<()> {
    let case = Case {
        task: Task::Inventory,
        seed: 737_313_047,
        steps: 48,
    };
    for steps in [0, 11, 40] {
        assert!(Case { steps, ..case }.data().is_err());
    }
    let data = case.data()?;
    let replay = schedule(&data)?;
    let plan = replay.decisions()?;
    let input = initial(&data, 1)?;
    let job = Job::new(&data, &input, 1)?;
    let mut actor = Actor::new(&job, &plan)?;
    let bound = Verified::new(&plan)?;
    actor.advance_to(&job, None, 28)?;
    let bytes = actor.save(&job)?;
    let hash = digest(&bytes)?;
    let restore = |saved: &[u8], hash: &str| Actor::load(&job, &bound, 28, saved, hash).map(drop);
    restore(&bytes, &hash)?;
    assert!(restore(&bytes, "bad").is_err());
    let mut other = input.clone();
    other.data[0] += 0.5;
    let changed = Job::new(&data, &other, 1)?;
    assert!(Actor::load(&changed, &bound, 28, &bytes, &hash).is_err());
    let replay = schedule(
        &Case {
            seed: case.seed + 1,
            ..case
        }
        .data()?,
    )?;
    let wrong_plan = replay.decisions()?;
    assert!(Actor::load(&job, &Verified::new(&wrong_plan)?, 28, &bytes, &hash).is_err());
    let header = 4 + 64 + 3 * 8;
    let width = input.data.len() * 4;
    for (i, replacement) in [(header, f32::NAN), (header + 2 * width, -1.)] {
        let mut wrong = bytes.clone();
        wrong[i..i + 4].copy_from_slice(&replacement.to_le_bytes());
        assert!(restore(&wrong, &digest(&wrong)?).is_err());
    }
    let mut wrong = bytes.clone();
    let reads = header + 4 * width + 4 + 3 * 8;
    wrong[reads..reads + 8].copy_from_slice(&5_u64.to_le_bytes());
    assert!(restore(&wrong, &digest(&wrong)?).is_err());
    let mut corrupt = bytes.clone();
    if let Some(end) = corrupt.last_mut() {
        *end ^= 1;
    }
    assert!(restore(&corrupt, &hash).is_err());
    let mut wrong_version = bytes.clone();
    wrong_version[3] ^= 1;
    assert!(restore(&wrong_version, &digest(&wrong_version)?).is_err());
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(restore(&longer, &digest(&longer)?).is_err());
    for n in [0, 8, bytes.len() / 2, bytes.len() - 1] {
        let part = &bytes[..n];
        assert!(restore(part, &digest(part)?).is_err());
    }
    assert!(Actor::load(&job, &bound, 29, &bytes, &hash).is_err());
    let huber = Job::new(&data, &input, 0)?;
    assert!(Actor::load(&huber, &bound, 28, &bytes, &hash).is_err());
    for other in [
        Case {
            task: Task::Cliff,
            ..case
        },
        Case { steps: 60, ..case },
        Case {
            seed: case.seed + 1,
            ..case
        },
    ] {
        let data = other.data()?;
        let replaced = Job::new(&data, &input, 1)?;
        assert!(Actor::load(&replaced, &bound, 28, &bytes, &hash).is_err());
    }
    Ok(())
}
