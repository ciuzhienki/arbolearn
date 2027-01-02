//! Exploratory timings in one process. Each arm keeps its learner between calls.
use super::RollingReplay;
use crate::{
    CudaUpdate, Device, Error, Mlp, PrepareCudaUpdate,
    dqn::{Dqn, DqnConfig, PreparedBatch, Row, Rule, Update},
};
use mcts::{
    rl::{Discrete, Step, mdp::Mdp},
    rng::Rng,
    root::Rule::Argmax,
};
use mcts_envs::{CliffWalking, FrozenLake};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Sample = Row<Vec<f32>, ()>;
const WARM: usize = 8;
const CALLS: usize = 64;

struct Stream {
    rows: Vec<Sample>,
    states: Vec<Discrete<Vec<f32>, usize>>,
    samples: Vec<(usize, usize, usize, f32, f32)>,
}

// Sample two resident groups from legal state-action pairs. Preserve the shuffled legal order and use the task's transition probabilities.
fn samples(model: &Mdp, seed: u64, n: usize, gamma: f64) -> Result<Stream> {
    let mut rng = Rng::new(seed);
    let mut pairs = Vec::new();
    let mut observations = Vec::new();
    for state in 0..model.states() {
        let mut actions = model.legal(state).ok_or("missing legal list")?.to_vec();
        rng.shuffle(&mut actions);
        pairs.extend(actions.iter().map(|&a| (state, a)));
        let x = (0..model.states())
            .map(|i| {
                if i == state {
                    1.
                } else {
                    (0.25 * (rng.open01() - 0.5)) as f32
                }
            })
            .collect::<Vec<_>>();
        observations.push(Discrete::new(x, actions));
    }
    assert!(!pairs.is_empty());
    let mut rows = Vec::with_capacity(n);
    let mut records = Vec::with_capacity(n);
    while rows.len() < n {
        rng.shuffle(&mut pairs);
        for &(state, action) in pairs.iter().take(n - rows.len()) {
            let outcomes = model.outcomes(state, action).ok_or("missing outcomes")?;
            let pick = rng
                .weighted_index(outcomes.iter().map(|o| o.probability))
                .ok_or("invalid probabilities")?;
            let edge = outcomes[pick];
            let child = observations[edge.next].clone();
            let next = if child.actions.is_empty() {
                Step::terminal(child, edge.reward)
            } else {
                Step {
                    discount: edge.discount,
                    ..Step::new(child, edge.reward)
                }
            };
            // Record the exact transition realized here. Consumers receive a single rounded continuation, including the terminal mask.
            records.push((
                state,
                action,
                edge.next,
                next.reward as f32,
                (gamma * next.continuation()) as f32,
            ));
            rows.push(Row {
                observation: observations[state].clone(),
                action,
                info: (),
                next,
            });
        }
    }
    Ok(Stream {
        rows,
        states: observations,
        samples: records,
    })
}

fn timed(
    f: impl FnOnce() -> std::result::Result<Vec<Update>, Error>,
) -> Result<(u64, Vec<Update>)> {
    let start = Instant::now();
    let reports = f()?;
    let elapsed = start.elapsed().as_nanos();
    Ok((elapsed.try_into()?, reports))
}

fn snapshot(gradient: &Mlp, live: &Mlp) -> Result<[Vec<f64>; 2]> {
    let a = gradient.export()?.data;
    let b = live.export()?.data;
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(&b).all(|x| x.is_finite()));
    Ok([a, b])
}

fn gap([a, b]: &[Vec<f64>; 2]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
}

fn measure(
    name: &str,
    model: Mdp,
    seed: u64,
    rule: Rule,
    (width, batch, hidden, sync): (usize, usize, usize, u64),
) -> Result<()> {
    let d = Device::cuda(0);
    assert!(crate::_cube::eager_cuda(&d));
    let cfg = DqnConfig {
        rule,
        gamma: 0.95,
        learning_rate: 0.004,
        sync_every: sync,
    };
    let weights = Mlp::new(model.states(), hidden, model.actions(), &d, seed)?.export()?;
    let stream = samples(&model, seed, 2 * width * batch, cfg.gamma)?;
    let mut base = Dqn::new(Mlp::from_weights(&weights, &d)?, &d, cfg)?;
    let mut live = Dqn::new(Mlp::from_weights(&weights, &d)?, &d, cfg)?;
    let prepare = |agent: &Dqn<Mlp>| {
        stream
            .rows
            .chunks_exact(batch)
            .map(|chunk| agent.prepare_with_rule(&chunk.iter().collect::<Vec<_>>(), Argmax))
            .collect::<std::result::Result<Vec<PreparedBatch>, Error>>()
    };
    let inputs = prepare(&base)?;
    let mut gradient = base.prepare_cuda_update(&inputs[0])?;
    let mut rolling = RollingReplay::record(&weights, &d, cfg, prepare(&live)?, width)?;
    let mut losses = Vec::with_capacity(2 + (WARM + CALLS) * width + 1);
    for input in inputs.iter().take(2) {
        let a = base.update_prepared(input)?;
        let b = live.update_prepared(input)?;
        assert_eq!(a, b);
        losses.push([a.loss, b.loss]);
    }
    let prefix_online = snapshot(base.model(), live.model())?;
    let prefix_target = snapshot(base.target(), live.target())?;
    assert_ne!(prefix_online[0], prefix_target[0]);
    assert!(gap(&prefix_online).max(gap(&prefix_target)) <= 2e-5);
    let rates = (0..2 * width)
        .map(|i| if i % 3 == 0 { 0.002 } else { 0.004 })
        .collect::<Vec<_>>();
    let updates = inputs.iter().zip(rates.iter().copied()).collect::<Vec<_>>();
    let mut samples_ns = Vec::with_capacity(CALLS);
    let mut max_loss = 0f32;
    let mut max_relative = 0f32;
    // Each publication contributes four parameter roots. Call 64 crosses the cleanup threshold, with eight more groups before ordinary Adam.
    for i in 0..WARM + CALLS {
        let group = i % 2;
        let range = group * width..(group + 1) * width;
        let first = || gradient.fit(&mut base, &updates[range.clone()]);
        let second = || rolling.advance(&mut live, group, &rates[range.clone()]);
        // ABBA balances order for each group. Each timed call includes publication of independently owned state and its one loss barrier.
        let ((a, reference), (b, actual)) = if matches!(i % 4, 0 | 3) {
            (timed(first)?, timed(second)?)
        } else {
            let y = timed(second)?;
            (timed(first)?, y)
        };
        assert_eq!((reference.len(), actual.len()), (width, width));
        for (x, y) in actual.into_iter().zip(reference) {
            assert_eq!((x.step, x.synced), (y.step, y.synced));
            let diff = (x.loss - y.loss).abs();
            assert!(diff.is_finite());
            losses.push([y.loss, x.loss]);
            max_loss = max_loss.max(diff);
            max_relative = max_relative.max(diff / (1. + y.loss.abs()));
        }
        if i >= WARM {
            samples_ns.push([a, b]);
        }
    }
    assert_eq!(live.updates(), (2 + (WARM + CALLS) * width) as u64);
    let final_online = snapshot(base.model(), live.model())?;
    let final_target = snapshot(base.target(), live.target())?;
    let online = gap(&final_online);
    let target = gap(&final_target);
    let x = live.update_prepared(&inputs[0])?;
    let y = base.update_prepared(&inputs[0])?;
    assert_eq!((x.step, x.synced), (y.step, y.synced));
    losses.push([y.loss, x.loss]);
    assert_eq!(losses.len() as u64, x.step);
    let after_online = snapshot(base.model(), live.model())?;
    let after_target = snapshot(base.target(), live.target())?;
    let next_online = gap(&after_online);
    let next_target = gap(&after_target);
    let next_loss = (x.loss - y.loss).abs();
    let close = max_relative <= 2e-5
        && next_loss <= 2e-5 * (1. + y.loss.abs())
        && online.max(target).max(next_online).max(next_target) <= 2e-5;
    let report = serde_json::json!({
        "task":name,"seed":seed,"method":format!("{rule:?}"),"width":width,"batch":batch,
        "hidden":hidden,"sync":sync,"prefix":2,"warmup_groups":WARM,"timed_groups":CALLS,
        "next_step":x.step,"gradient_live_ns":samples_ns,"max_abs_loss":max_loss,
        "max_scaled_loss":max_relative,"online":online,"target":target,
        "next_online":next_online,"next_target":next_target,"next_loss":next_loss,"close":close,
    });
    println!("MCTS_LIVE_GROUP {report}");

    // Emit every f32 value after both measurements. All pairs use the original [gradient, live] order. The last loss is ordinary Adam.
    let features = stream.states.iter().map(|s| &s.state).collect::<Vec<_>>();
    let legal = stream.states.iter().map(|s| &s.actions).collect::<Vec<_>>();
    let values = serde_json::json!({
        "task": name, "seed": seed, "method": format!("{rule:?}").to_lowercase(),
        "width": width, "batch": batch, "hidden": hidden, "sync": sync,
        "prefix": 2, "warmup_groups": WARM, "timed_groups": CALLS, "next_step": x.step,
        "gamma": cfg.gamma, "learning_rate": cfg.learning_rate, "rates": rates,
        "features": features, "legal": legal, "samples": stream.samples,
        "initial": weights.data, "losses": losses,
        "prefix_online": prefix_online, "prefix_target": prefix_target,
        "online": final_online, "target": final_target,
        "next_online": after_online, "next_target": after_target,
    });
    if let Some(path) = std::env::var_os("MCTS_LIVE_VALUES_PATH") {
        std::fs::write(path, serde_json::to_vec(&values)?)?;
    } else {
        println!("MCTS_LIVE_VALUES {values}");
    }
    assert!(
        close,
        "trajectory drift, inspect numerical evidence before comparing speed"
    );
    Ok(())
}

#[test]
#[ignore = "run in isolation on eager CUDA"]
fn live_timing_lake() -> Result<()> {
    measure(
        "lake",
        FrozenLake::default().model()?,
        41,
        Rule::Double,
        (35, 17, 31, 8),
    )
}

#[test]
#[ignore = "run in isolation on eager CUDA"]
fn live_timing_cliff() -> Result<()> {
    measure(
        "cliff",
        CliffWalking::default().model()?,
        9109,
        Rule::Dqn,
        (8, 128, 127, 7),
    )
}
