//! Train one table from multiple processes. With no arguments, start four local Rust workers.
//! Alternatively pass --gym for Gymnasium or one loopback socket address per worker.

use arbolearn::rl::{
    Discrete, RunnerPool,
    control::{EpsilonGreedy, QTable},
    evaluate,
    training::Learner,
};
use arbolearn_envs::{
    CliffWalking, Task, make,
    remote::{Remote, serve},
};
use std::num::NonZeroUsize;
use std::process::Command;
use std::time::Duration;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type View = Discrete<usize, usize>;
const TIMEOUT: Duration = Duration::from_secs(20);
const ID: &str = "CliffWalking-v1";

fn connect(args: &[String]) -> Result<Vec<Remote>> {
    if !args.is_empty() && args != ["--gym"] {
        return args
            .iter()
            .map(|addr| Ok(Remote::connect(addr.parse()?, TIMEOUT)?))
            .collect();
    }
    (0..4)
        .map(|_| {
            let mut command = if args.is_empty() {
                let mut c = Command::new(std::env::current_exe()?);
                c.arg("--worker");
                c
            } else {
                let mut c = Command::new("python3");
                c.arg(concat!(env!("CARGO_MANIFEST_DIR"), "/python/gym_worker.py"))
                    .arg(ID);
                c
            };
            Ok(Remote::spawn(&mut command, TIMEOUT)?)
        })
        .collect()
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args == ["--worker"] {
        serve(make(ID)?, std::io::stdin().lock(), std::io::stdout().lock())?;
        return Ok(());
    }

    let limit = NonZeroUsize::new(200).ok_or("empty limit")?;
    let mut workers = Vec::new();
    for (index, remote) in connect(&args)?.into_iter().enumerate() {
        if remote.spec() != CliffWalking::default().spec() {
            return Err("expected standard CliffWalking-v1".into());
        }
        workers.push(
            remote
                .typed::<View, usize>()?
                .runner(53 + index as u64)
                .with_time_limit(limit),
        );
    }
    let mut pool = RunnerPool::new(workers)?;
    let mut table = QTable::default();
    let mut lanes = Vec::new();
    let behavior = EpsilonGreedy::new(0.15)?;
    let mut steps = 0;
    let timer = std::time::Instant::now();
    while steps < 32_000 {
        pool.collect(&mut table.policy(behavior), 8, &mut lanes)?;
        let rows: Vec<_> = lanes.iter().flatten().collect();
        steps += rows.len();
        table
            .learner(0.35, 0.98, EpsilonGreedy::GREEDY)?
            .update(&rows)?;
    }
    let elapsed = timer.elapsed();
    let mut actor = table.policy(EpsilonGreedy::GREEDY);
    let report = evaluate(CliffWalking::default(), &mut actor, 27182, 100, limit.get())?;
    println!(
        "{} workers, {steps} decisions in {elapsed:?}, mean reward {:.2}, timeouts {}/100",
        pool.len(),
        report.mean_reward(),
        report.truncated()
    );
    if report.mean_reward() != -13.0 {
        return Err("failed to learn the shortest safe path".into());
    }
    Ok(())
}
