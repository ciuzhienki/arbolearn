//! Distill a model-based teacher into a small policy and value network.
//! Eight environments play slippery FrozenLake. Pass `--local` to keep all of them in this process. The teacher searches, then we train and evaluate the network alone and with the known transition rules.
use arbolearn::rl::{Decision, Discrete, PerLane, RunnerPool, collect_batch, evaluate};
use arbolearn::rng::Rng;
use arbolearn::root::Selection;
use arbolearn_burn::{
    Mlp, PolicyValue, default_device,
    planning::{Position, Target},
};
use arbolearn_device::{Config, Root, Table};
use arbolearn_envs::{
    FrozenLake, Task, make,
    remote::{Remote, serve},
};
use std::collections::BTreeSet;
use std::process::Command;
use std::time::Duration;

#[path = "distill/audit.rs"]
mod audit;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type View = Discrete<usize, usize>;
const ID: &str = "FrozenLake-v1";
const GAMMA: f64 = 0.97;
const RUNS: usize = 512;
const SEEDS: std::ops::Range<u64> = 37..45;
const STEPS: usize = 128;

type Worker = arbolearn_envs::Typed<Remote, View, usize>;

fn workers(worker: &std::path::Path) -> Result<Vec<arbolearn::rl::Runner<Worker>>> {
    SEEDS
        .map(|seed| {
            let env = Remote::spawn(
                Command::new(worker).arg("--worker"),
                Duration::from_secs(30),
            )?;
            if env.spec() != FrozenLake::default().spec() {
                return Err("expected standard FrozenLake".into());
            }
            Ok(env.typed::<View, usize>()?.runner(seed))
        })
        .collect()
}

// Cache one deterministic decision per state so evaluation measures exactly the same starts.
fn score(actions: &[Option<usize>]) -> Result<f64> {
    let mut policy = |obs: &View, _: &mut Rng| {
        let a = actions
            .get(obs.state)
            .copied()
            .flatten()
            .ok_or("missing action")?;
        Ok::<_, &'static str>(Decision::new(a))
    };
    Ok(evaluate(FrozenLake::default(), &mut policy, 27182, RUNS, 100)?.mean_reward())
}

struct Fit {
    priors: Vec<Vec<f64>>,
    values: Vec<f64>,
    initial: f32,
    loss: f32,
}

impl Fit {
    fn direct(&self) -> Vec<Option<usize>> {
        self.priors
            .iter()
            .map(|p| Selection::mode(p.iter().copied()))
            .collect()
    }
}

fn fit(
    model: &arbolearn::rl::mdp::Mdp,
    device: &arbolearn_burn::Device,
    targets: &[&Target<'_>],
    roots: &[Root],
    positions: &[Position<'_>],
) -> Result<Fit> {
    let net = Mlp::new(model.states(), 32, model.actions() + 1, device, 42)?;
    let mut learner = PolicyValue::indexed(net, 1, device, 0.025)?;
    let initial = learner.update_indexed(targets)?;
    let mut loss = initial;
    for _ in 1..160 {
        loss = learner.update_indexed(targets)?;
    }

    let outputs = learner.evaluator().predict_indexed(positions)?;
    let mut values = vec![0.0; model.states()];
    let mut priors = vec![vec![0.0; model.actions()]; model.states()];
    for (root, output) in roots.iter().zip(outputs) {
        *values.get_mut(root.state).ok_or("missing value")? =
            *output.value.first().ok_or("missing player")?;
        *priors.get_mut(root.state).ok_or("missing prior")? = output.policy;
    }
    Ok(Fit {
        priors,
        values,
        initial,
        loss,
    })
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let (inspect, local) = match args.as_slice() {
        [arg] if arg == "--worker" => {
            serve(make(ID)?, std::io::stdin().lock(), std::io::stdout().lock())?;
            return Ok(());
        }
        [arg] if arg == "--audit" => (true, false),
        [arg] if arg == "--local" => (false, true),
        [] => (false, false),
        _ => return Err("usage: distill [--audit | --local]".into()),
    };
    let model = FrozenLake::default().model()?;
    let reference = model.value_iteration(GAMMA, 1e-11, 4000)?;
    let teacher = Table::from_mdp(&model, GAMMA, Some(&reference.values))?;
    #[cfg(feature = "cuda")]
    let teacher = teacher.cuda(0);
    // Each afterstate already holds the expected reward and discounted bootstrap.
    let config = Config {
        budget: 32,
        max_depth: Some(1),
        ..Default::default()
    };
    let features = (0..model.states())
        .map(|i| {
            (0..model.states())
                .map(|j| f32::from(i == j))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut positions = Vec::new();
    let mut roots = Vec::new();
    for (state, x) in features.iter().enumerate() {
        let legal = model.legal(state).ok_or("missing mask")?;
        if !legal.is_empty() {
            positions.push(Position { features: x, legal });
            roots.push(Root::new(state));
        }
    }

    // The teacher always executes the recommendation for the full legal list.
    // For noisy or changing decisions use teacher.planner(config) and keep
    // each row's info instead of reusing a label.
    if config.gumbel_scale != 0. {
        return Err("reusing labels requires deterministic search".into());
    }
    let labels = teacher.search(&roots, config)?;
    let mut actions = vec![None; model.states()];
    for (root, label) in roots.iter().zip(&labels) {
        *actions.get_mut(root.state).ok_or("missing decision")? = label.action;
    }
    let choose = |obs: &View, _: &mut Rng| {
        if model.legal(obs.state) != Some(obs.actions.as_slice()) {
            return Err("teacher needs the full legal action list");
        }
        actions
            .get(obs.state)
            .copied()
            .flatten()
            .map(Decision::new)
            .ok_or("missing teacher action")
    };
    let mut policy = PerLane::new(|_| choose);
    let mut lanes = Vec::new();
    if local {
        let mut runners = SEEDS
            .map(|seed| FrozenLake::default().runner(seed))
            .collect::<Vec<_>>();
        collect_batch(&mut runners, &mut policy, STEPS, &mut lanes)?;
    } else {
        let mut pool = RunnerPool::new(workers(&std::env::current_exe()?)?)?;
        pool.collect(&mut policy, STEPS, &mut lanes)?;
    }

    // Collection measures coverage. Only the first audit fit uses that subset.
    // Train once per state to avoid favoring the start. The final fit includes
    // every live state because search can ask the student about any successor.
    let seen: BTreeSet<_> = lanes
        .iter()
        .flatten()
        .map(|row| row.observation.state)
        .collect();
    let examples = positions
        .iter()
        .zip(&labels)
        .map(|(&position, label)| Target {
            position,
            policy: &label.improved,
            value: &label.policy_value,
        })
        .collect::<Vec<_>>();
    let device = default_device();
    if inspect {
        let mut observed = Vec::new();
        let mut gaps = Vec::new();
        for (root, example) in roots.iter().zip(&examples) {
            if seen.contains(&root.state) {
                observed.push(example);
            } else {
                gaps.push(root.state);
            }
        }
        let observed = fit(&model, &device, &observed, &roots, &positions)?;
        println!("Observed states, missing {gaps:?}");
        audit::compare(&model, &reference, &roots, &observed, config)?;
    }
    let targets = examples.iter().collect::<Vec<_>>();
    let fitted = fit(&model, &device, &targets, &roots, &positions)?;
    let direct = fitted.direct();
    let Fit {
        ref values,
        ref priors,
        initial,
        loss,
    } = fitted;
    let greedy = score(&direct)?;
    let guided = Table::from_mdp_with_policy(&model, GAMMA, values, priors)?;
    #[cfg(feature = "cuda")]
    let guided = guided.cuda(0);
    let mut actions = vec![None; model.states()];
    for (root, result) in roots.iter().zip(guided.search(&roots, config)?) {
        *actions.get_mut(root.state).ok_or("missing decision")? = result.action;
    }
    let planned = score(&actions)?;
    let baseline = score(&reference.actions)?;
    println!(
        "{} decisions, additional labels {}, distinct targets {}, loss {initial:.4} to {loss:.4}",
        lanes.iter().map(Vec::len).sum::<usize>(),
        targets.len() - seen.len(),
        targets.len()
    );
    println!(
        "{RUNS} episodes, value iteration {baseline:.3}, greedy network {greedy:.3}, network with search {planned:.3}"
    );
    let success = |policy: &[Option<usize>]| -> Result<f64> {
        Ok(*model
            .evaluate_policy(policy, 1., 100)?
            .get(model.start())
            .ok_or("missing start")?)
    };
    println!(
        "Exact 100-step success, value iteration {:.6}, greedy {:.6}, with search {:.6}",
        success(&reference.actions)?,
        success(&direct)?,
        success(&actions)?
    );
    if inspect {
        println!(
            "Complete coverage, {} labels, loss {:.6}",
            examples.len(),
            fitted.loss
        );
        audit::compare(&model, &reference, &roots, &fitted, config)?;
    }
    if loss >= initial || greedy < 0.5 || planned < 0.5 {
        return Err("failed to imitate teacher".into());
    }
    Ok(())
}
