//! Time policy construction from the same in-memory parameters. Keep every prediction for the audit.

use arbolearn::{
    rl::{Discrete, Policy, Step, Transition, control::EpsilonGreedy},
    rng::Rng,
    root::Rule,
};
use arbolearn_burn::{Device, Dqn, DqnConfig, Mlp, MlpWeights, ScorePolicy, default_device};
use std::{fmt::Write, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type View = Discrete<Vec<f32>, usize>;
const SETTINGS: DqnConfig = DqnConfig {
    rule: arbolearn_burn::dqn::Rule::Double,
    learning_rate: 0.01,
    gamma: 0.9,
    sync_every: 7,
};

fn prepare(device: &Device, size: usize, seed: u64) -> Result<([View; 2], [MlpWeights; 2])> {
    let (inputs, hidden, outputs) = if size == 0 { (2, 16, 3) } else { (32, 128, 16) };
    let model = Mlp::new(inputs, hidden, outputs, device, seed)?;
    let mut agent = Dqn::new(model, device, SETTINGS)?;
    let state = |column, slot| {
        let mut features = vec![0.; inputs];
        features[column] = 1.;
        Discrete::new(features, [slot, 0])
    };
    let first = state(0, 1);
    let second = state(inputs - 1, outputs - 1);
    let end = |reward| Step::terminal(Discrete::new(Vec::new(), []), reward);
    let row = |view: &View, action, next| Transition {
        observation: view.clone(),
        action,
        info: (),
        next,
    };
    let rows = [
        row(&first, 0, end(0.4)),
        row(&first, 1, Step::new(second.clone(), 0.)),
        row(&second, 0, end(-0.25)),
        row(&second, outputs - 1, end(1.)),
    ];
    let batch = agent.prepare_with_rule(&rows.each_ref(), Rule::Argmax)?;
    let mut data = vec![0.; (inputs + 1) * hidden + (hidden + 1) * outputs];
    for stop in (32..=96).step_by(8) {
        while agent.updates() < stop {
            agent.update_prepared(&batch)?;
        }
        let last = agent.model().export()?;
        assert_eq!(last.data.len(), data.len());
        for (x, weight) in data.iter_mut().zip(&last.data) {
            *x += weight;
        }
        if stop == 96 {
            data.iter_mut().for_each(|x| *x /= 9.);
            assert!(
                data.iter()
                    .zip(&last.data)
                    .any(|(&x, &y)| x as f32 != y as f32)
            );
            let mean = MlpWeights {
                inputs,
                hidden,
                outputs,
                data,
            };
            return Ok(([first, second], [last, mean]));
        }
    }
    unreachable!()
}

fn deploy(
    device: &Device,
    views: &[View; 2],
    weights: &MlpWeights,
    arm: usize,
    seed: u64,
) -> Result<([u128; 4], String)> {
    let rule = EpsilonGreedy::new(0.25)?;
    let states = views.each_ref();
    let mut batches = Vec::with_capacity(17);
    let start = Instant::now();
    let model = Mlp::from_weights(weights, device)?;
    let loaded = Instant::now();
    let mut policy = if arm == 0 {
        Dqn::new(model, device, SETTINGS)?.policy(rule)
    } else {
        ScorePolicy::from_model(model, device, rule)?
    };
    let frozen = Instant::now();
    batches.push(policy.values(&states)?);
    let first = Instant::now();
    for _ in 0..16 {
        batches.push(policy.values(&states)?);
    }
    let end = Instant::now();

    let mut witness = String::new();
    for batch in batches {
        for row in batch {
            for value in row {
                write!(witness, "{:016x}", value.to_bits())?;
            }
        }
    }
    for view in views {
        for value in policy.values(&[view])?.into_iter().flatten() {
            write!(witness, "{:016x}", value.to_bits())?;
        }
    }
    let mut rng = Rng::new(seed);
    for view in views.iter().cycle().take(8) {
        let picked = policy.act(view, &mut rng)?;
        write!(
            witness,
            "{:016x}{:016x}",
            picked.action,
            picked.info.probability.to_bits()
        )?;
        for word in rng.state() {
            write!(witness, "{word:016x}")?;
        }
    }
    let times = [loaded - start, frozen - loaded, first - frozen, end - first];
    Ok((times.map(|t| t.as_nanos()), witness))
}

fn coin(seed: u64) -> usize {
    Rng::new(seed).index(2).unwrap()
}

fn main() -> Result<()> {
    let device = default_device();
    println!(
        "H {} {} {}",
        size_of::<Mlp>(),
        size_of::<Dqn<Mlp>>(),
        size_of::<ScorePolicy<Mlp, EpsilonGreedy>>()
    );
    for i in 0..36_u64 {
        for size in [i % 2, 1 - i % 2] {
            let time = Instant::now();
            let (views, weights) = prepare(&device, size as usize, 6100 + 100 * size + i)?;
            let elapsed = time.elapsed().as_nanos();
            println!("F {i} {size} {elapsed} {}", 8 * weights[0].data.len());
            let k = coin(7100 + 2 * i + size);
            for kind in [k, 1 - k] {
                let a = coin(8100 + 4 * (i / 2) + 2 * size + kind as u64) ^ (i as usize % 2);
                let mut previous = None;
                for arm in [a, 1 - a] {
                    let ([load, build, first, later], trace) =
                        deploy(&device, &views, &weights[kind], arm, 9100 + 2 * i + size)?;
                    println!("D {kind} {arm} {load} {build} {first} {later} {trace}");
                    if let Some(reference) = previous {
                        assert_eq!(reference, trace);
                    }
                    previous = Some(trace);
                }
            }
        }
    }
    Ok(())
}
