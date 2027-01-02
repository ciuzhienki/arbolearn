//! Copy to crates/burn/examples/recurrent.rs in a disposable build. Ordinary CPU
//! Trainer updates over fixed replay, with all observation packing timed.
use arbolearn::{
    rl::{Env, Replay, Transition},
    rng::Rng,
};
use arbolearn_burn::{
    default_device,
    latent::{Sample, Shape, Target, Trainer, Weights},
};
use arbolearn_envs::MountainCar;
use serde_json::{Value, json};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    num::NonZeroUsize,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Buffer = Replay<Sample<[f32; 2]>>;

fn episode(seed: u64) -> Result<Buffer> {
    let mut rng = Rng::new(seed);
    let mut env = MountainCar::default();
    let mut observation = env.reset(&mut rng)?;
    let mut rows = Vec::new();
    for _ in 0..MountainCar::LIMIT {
        // Pump in the current direction of travel.
        let action = if observation.state[1] >= 0. { 2 } else { 0 };
        let next = env.step(&action, &mut rng)?.map_reward(|r| r * 0.01);
        let done = next.end.done();
        let policy = (0..3).map(|a| f64::from(a == action)).collect();
        rows.push(Transition {
            observation: std::mem::replace(&mut observation, next.observation.clone()),
            action,
            info: Target { policy, value: 0. },
            next,
        });
        if done {
            let mut value = 0.;
            for row in rows.iter_mut().rev() {
                value = row.next.backup(0.99).apply(value);
                row.info.value = value;
            }
            let mut buffer = Replay::new(NonZeroUsize::new(rows.len()).ok_or("empty episode")?);
            for row in rows {
                buffer.push(row);
            }
            return Ok(buffer);
        }
    }
    Err("demo reached the time limit without a terminal target".into())
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|x| x.to_bits()).collect()
}

// Roll the logged actions through both the real encoder and the imagined
// dynamics on a different episode. Compare raw heads as well as aggregates.
fn predictions(model: &Weights, held: &Buffer) -> Result<Value> {
    let first = held.iter().next().ok_or("missing probe")?;
    let mut actual = model.encode(&first.observation.state, None)?;
    let mut imagined = model.encode(&first.observation.state, None)?;
    let mut heads = Vec::new();
    let mut policy_mass = 0.;
    let mut value_mse = 0.;
    let mut reward_mse = 0.;
    for row in held.iter().take(17) {
        heads.extend(bits(actual.outputs()));
        heads.extend(bits(imagined.outputs()));
        let policy = actual.policy(&row.observation.actions)?;
        policy_mass += f64::from(policy[row.action]);
        value_mse += (actual.value() - row.info.value).powi(2);
        reward_mse += (actual.outcome(row.action)?.0 - row.next.reward).powi(2);
        actual = model.encode(
            &row.next.observation.state,
            Some((&actual, row.action, row.next.reward)),
        )?;
        imagined = model.imagine(&imagined, row.action)?;
    }
    Ok(json!({
        "head_bits": heads, "demo_policy_mass": policy_mass / 17.,
        "value_mse": value_mse / 17., "reward_mse": reward_mse / 17.,
    }))
}

struct Options {
    seed: u64,
    warmup: usize,
    repeat: usize,
    inner: usize,
}

fn measure(name: &str, opt: &Options) -> Result<Value> {
    let plan: &[(usize, usize)] = match name {
        "short" => &[(1, 3)],
        "medium" => &[(4, 17); 7],
        "long" => &[(4, 63); 7],
        "mixed" => &[(0, 1), (1, 3), (4, 7), (2, 13), (8, 17), (3, 31), (9, 63)],
        _ => return Err("choose short, medium, long, mixed or all".into()),
    };
    let buffers = (0..plan.len())
        .map(|i| episode(opt.seed.wrapping_add(i as u64)))
        .collect::<Result<Vec<_>>>()?;
    let held = episode(opt.seed ^ (1 << 63))?;
    let mut sequences = Vec::new();
    let mut fingerprint = DefaultHasher::new();
    for (i, (&(past, length), rows)) in plan.iter().zip(&buffers).enumerate() {
        let free = rows
            .len()
            .checked_sub(past + length)
            .ok_or("short episode")?;
        // Spread the windows across episode phases, including a terminal step.
        let start = past + free * i / (plan.len() - 1).max(1);
        let window = rows
            .sequence(
                start,
                past,
                NonZeroUsize::new(length).ok_or("empty window")?,
            )
            .ok_or("invalid window")?;
        assert_eq!(
            (window.history().len(), window.steps().len()),
            (past, length)
        );
        (start, past, length).hash(&mut fingerprint);
        for row in window.history().chain(window.steps()) {
            row.observation
                .state
                .map(f32::to_bits)
                .hash(&mut fingerprint);
            row.action.hash(&mut fingerprint);
            row.next.reward.to_bits().hash(&mut fingerprint);
            row.next.continuation().to_bits().hash(&mut fingerprint);
            row.info.value.to_bits().hash(&mut fingerprint);
        }
        sequences.push(window);
    }
    let batch: Vec<_> = sequences.iter().collect();
    let shape = Shape::gated(2, 19, 3)?;
    let mut trainer = Trainer::new(shape, &default_device(), 0.003, opt.seed)?;
    let initial = bits(trainer.snapshot()?.parameters());
    let mut losses = Vec::with_capacity((opt.warmup + opt.repeat) * opt.inner);
    let mut elapsed_ns = Vec::with_capacity(opt.warmup + opt.repeat);
    for _ in 0..opt.warmup + opt.repeat {
        let start = Instant::now();
        for _ in 0..opt.inner {
            losses.push(trainer.update(&batch)?);
        }
        elapsed_ns.push(u64::try_from(start.elapsed().as_nanos())?);
    }
    if !losses.iter().all(|x| x.is_finite()) {
        return Err("non-finite loss".into());
    }
    let model = trainer.snapshot()?;
    let final_bits = bits(model.parameters());
    if initial == final_bits {
        return Err("training did not update the model".into());
    }
    let prediction = predictions(&model, &held)?;
    Ok(json!({
        "case": name, "windows": plan, "rows_per_update": plan.iter().map(|w| w.1).sum::<usize>(),
        "replay": format!("{:016x}", fingerprint.finish()), "parameters": final_bits.len(),
        "initial_bits": initial, "final_bits": final_bits, "prediction": prediction,
        "losses": losses, "loss_bits": bits(&losses),
        "warmup_ns": &elapsed_ns[..opt.warmup], "sample_ns": &elapsed_ns[opt.warmup..],
    }))
}

fn main() -> Result<()> {
    let mut opt = Options {
        seed: 76000,
        warmup: 2,
        repeat: 12,
        inner: 1,
    };
    let mut which = String::from("all");
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let arg = args.next().ok_or("missing value")?;
        match flag.as_str() {
            "--seed" => opt.seed = arg.parse()?,
            "--warmup" => opt.warmup = arg.parse()?,
            "--repeat" => opt.repeat = arg.parse()?,
            "--inner" => opt.inner = arg.parse()?,
            "--case" => which = arg,
            _ => return Err("unknown argument".into()),
        }
    }
    if !(1..=128).contains(&opt.inner) || !(1..=256).contains(&opt.repeat) || opt.warmup > 64 {
        return Err("invalid repetition count".into());
    }
    let names = if which == "all" {
        vec!["short", "medium", "long", "mixed"]
    } else {
        vec![which.as_str()]
    };
    let mut results = Vec::new();
    for name in names {
        eprintln!("probe_case={name}");
        results.push(measure(name, &opt)?);
    }
    let report = json!({
        "seed": opt.seed, "warmup": opt.warmup, "repeat": opt.repeat, "inner": opt.inner,
        "results": results,
    });
    serde_json::to_writer(std::io::stdout().lock(), &report)?;
    Ok(())
}
