//! CartPole with out-of-process sampling and a synchronous PPO learner.
//! Pass a device count, a rollout count, then optional TCP endpoints. With no endpoints the example creates eight workers by starting itself in worker mode.
use arbolearn::rl::{Discrete, RunnerPool, evaluate_batch};
use arbolearn::rng::Rng;
use arbolearn_burn::{CategoricalPpo, Device, Mlp, PpoConfig};
use arbolearn_envs::{
    CartPole, Task, make,
    remote::{Remote, serve},
};
use std::process::Command;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type View = Discrete<[f32; 4], usize>;
const ID: &str = "CartPole-v1";
const TIMEOUT: Duration = Duration::from_secs(30);

fn workers(addresses: &[String]) -> Result<Vec<Remote>> {
    if !addresses.is_empty() {
        return addresses
            .iter()
            .map(|a| Ok(Remote::connect(a.parse()?, TIMEOUT)?))
            .collect();
    }
    let path = std::env::current_exe()?;
    (0..8)
        .map(|_| Ok(Remote::spawn(Command::new(&path).arg("--worker"), TIMEOUT)?))
        .collect()
}

fn devices(n: usize) -> Result<Vec<Device>> {
    if n == 0 {
        return Err("expected a positive device count".into());
    }
    #[cfg(feature = "cpu")]
    if n == 1 {
        return Ok(vec![arbolearn_burn::default_device()]);
    }
    #[cfg(feature = "cuda")]
    {
        let available = arbolearn_device::cuda::device_count();
        if n > available {
            return Err(format!("requested {n} CUDA devices, found {available}").into());
        }
        Ok((0..n).map(Device::cuda).collect())
    }
    #[cfg(not(feature = "cuda"))]
    Err("enable the cuda feature for multiple devices".into())
}

fn score(learner: &CategoricalPpo<Mlp>, seed: u64) -> Result<f64> {
    Ok(evaluate_batch(CartPole::default, &mut learner.greedy(), seed, 64, 500, 64)?.mean_reward())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--worker"] {
        serve(make(ID)?, std::io::stdin().lock(), std::io::stdout().lock())?;
        return Ok(());
    }
    let mut options = args.iter();
    let count = options.next().map(|s| s.parse()).transpose()?.unwrap_or(1);
    let rounds = options
        .next()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(40);
    let devices = devices(count)?;
    let (primary, replicas) = devices.split_first().ok_or("missing device")?;
    let mut seeds = Rng::new(101);
    let mut shuffle = seeds.fork();
    let mut runners = Vec::new();
    for env in workers(options.as_slice())? {
        if env.spec() != CartPole::default().spec() {
            return Err("expected the standard CartPole-v1 specification".into());
        }
        runners.push(env.typed::<View, usize>()?.runner(seeds.next_u64()));
    }
    let mut pool = RunnerPool::new(runners)?;
    let model = Mlp::new(4, 64, 3, primary, 37)?;
    let mut learner = CategoricalPpo::new(
        model,
        primary,
        PpoConfig {
            learning_rate: 0.003,
            value_weight: 0.025,
            epochs: 4,
            batch_size: 256,
            ..Default::default()
        },
    )?;
    learner.set_replicas(replicas);

    let before = score(&learner, 27182)?;
    // Validation starts are independent of the final evaluation and training streams.
    let mut best = (0, score(&learner, 193)?, learner.checkpoint()?);
    println!(
        "{count} devices, {} workers, initial return {before:.2}",
        pool.len()
    );
    let mut lanes = Vec::new();
    let mut samples = 0;
    let mut steps = 0;
    let mut sampling = Duration::ZERO;
    let mut learning = Duration::ZERO;
    for round in 1..=rounds {
        let timer = Instant::now();
        pool.collect(&mut learner.policy(), 128, &mut lanes)?;
        sampling += timer.elapsed();
        let timer = Instant::now();
        let progress = (round - 1) as f64 / rounds as f64;
        let rate = learner.config().learning_rate * (2.0 * (1.0 - progress)).clamp(0.1, 1.0);
        let update = learner.update_with_rate(&lanes, &mut shuffle, rate)?;
        learning += timer.elapsed();
        samples += update.samples;
        steps += update.steps;
        if round.is_multiple_of(10) || round == rounds {
            let validation = score(&learner, 193)?;
            println!(
                "{samples} samples, {steps} steps, validation {validation:.2}, sampling {sampling:.2?}, learning {learning:.2?}"
            );
            if validation > best.1 {
                best = (round, validation, learner.checkpoint()?);
            }
        }
    }
    learner.restore(&best.2)?;
    let after = score(&learner, 27182)?;
    println!(
        "Selected round {}, mean return on 64 held-out episodes {before:.2} -> {after:.2}",
        best.0
    );
    Ok(())
}

#[test]
fn reject_unavailable_devices_before_starting_workers() {
    assert!(devices(0).is_err());
    #[cfg(feature = "cuda")]
    {
        let n = arbolearn_device::cuda::device_count();
        assert!(devices(n.max(1) + 1).is_err());
        if n > 0 {
            assert_eq!(devices(n).unwrap().len(), n);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        assert_eq!(devices(1).unwrap().len(), 1);
        assert!(devices(2).is_err());
    }
}
