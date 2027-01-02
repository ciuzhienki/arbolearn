//! Export one policy from nine snapshots of a DQN using a single running sum.
//!
//! Run `cargo run --manifest-path crates/burn/Cargo.toml --example average`. Append `-- --last` to train without extra weight reads or storage.
//!
//! The averaging schedule needs a known training budget. At each read, widen the online weights to `f64` and add them to the sum. Import the mean once for inference. The target network and Adam follow the usual training path.
//!
//! Each read needs a temporary copy and can synchronize a device. Keep the sum separate from the nine snapshots used only by the reference test.
// usage: average [--last]

use arbolearn::{
    rl::{Discrete, Step, Transition, control::EpsilonGreedy},
    rng::Rng,
    root::Rule,
};
use arbolearn_burn::{
    Checkpoint, Device, Dqn, DqnConfig, Mlp, MlpWeights,
    dqn::{PreparedBatch, QPolicy},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type View = Discrete<[f32; 2], usize>;
type Policy = QPolicy<Mlp, EpsilonGreedy>;

// This example uses a fixed budget. With `cpu-fast`, the same steps come from `TailAverage::new(9, 8)`.
const TOTAL: usize = 96;
const READS: [usize; 9] = [32, 40, 48, 56, 64, 72, 80, 88, TOTAL];

fn learner(device: &Device, seed: u64) -> Result<Dqn<Mlp>> {
    let settings = DqnConfig {
        gamma: 0.9,
        learning_rate: 0.01,
        sync_every: 7,
        ..DqnConfig::default()
    };
    Ok(Dqn::new(
        Mlp::new(2, 16, 3, device, seed)?,
        device,
        settings,
    )?)
}

// Collect 0.4 immediately or wait one step to choose between 1.0 and a loss.
fn states() -> [View; 2] {
    [
        Discrete::new([1., 0.], [1, 0]),
        Discrete::new([0., 1.], [2, 0]),
    ]
}

fn replay(agent: &Dqn<Mlp>) -> Result<PreparedBatch> {
    let [start, later] = states();
    let end = |reward| Step::terminal(Discrete::new([0., 0.], []), reward);
    let row = |observation, action, next| Transition {
        observation,
        action,
        next,
        info: (),
    };
    let rows = [
        row(start.clone(), 0, end(0.4)),
        row(start, 1, Step::new(later.clone(), 0.)),
        row(later.clone(), 0, end(-0.25)),
        row(later, 2, end(1.)),
    ];
    Ok(agent.prepare_with_rule(&rows.each_ref(), Rule::Argmax)?)
}

// A plain optimizer loop also serves the intervals between weight reads.
fn train(agent: &mut Dqn<Mlp>, batch: &PreparedBatch, until: usize) -> Result<()> {
    for _ in agent.updates()..u64::try_from(until)? {
        agent.update_prepared(batch)?;
    }
    Ok(())
}

#[derive(Default)]
struct History {
    count: usize,
    sum: Option<MlpWeights>,
}

impl History {
    fn check(&self, step: usize) -> Result<()> {
        if step > TOTAL
            || READS.partition_point(|&i| i <= step) != self.count
            || self.sum.is_some() != (self.count != 0)
        {
            return Err("learner and history are out of step".into());
        }
        Ok(())
    }

    fn advance(&mut self, agent: &mut Dqn<Mlp>, batch: &PreparedBatch, until: usize) -> Result<()> {
        let now = usize::try_from(agent.updates())?;
        self.check(now)?;
        if !(now..=TOTAL).contains(&until) {
            return Err("invalid stop point".into());
        }
        for &step in READS.iter().skip(self.count).take_while(|&&t| t <= until) {
            train(agent, batch, step)?;
            let weights = agent.model().export()?;
            if let Some(sum) = &mut self.sum {
                if (weights.inputs, weights.hidden, weights.outputs)
                    != (sum.inputs, sum.hidden, sum.outputs)
                    || weights.data.len() != sum.data.len()
                {
                    return Err("incompatible model".into());
                }
                for (x, y) in sum.data.iter_mut().zip(weights.data) {
                    *x += y;
                }
            } else {
                self.sum = Some(weights);
            }
            self.count += 1;
        }
        train(agent, batch, until)
    }

    fn finish(self) -> Result<MlpWeights> {
        if self.count != READS.len() {
            return Err("incomplete average".into());
        }
        let mut mean = self.sum.ok_or("no samples")?;
        for x in &mut mean.data {
            *x /= self.count as f64;
            if !(*x as f32).is_finite() {
                return Err("invalid mean weight".into());
            }
        }
        Ok(mean)
    }
}

// Keep the history and checkpoint from the same run together. Matching step counts alone cannot identify a run.
// The example pauses in memory. Persistent training must also save the history, replay data, and any sampling state.
struct Paused {
    checkpoint: Checkpoint,
    history: History,
}

impl Paused {
    fn save(agent: Dqn<Mlp>, history: History) -> Result<Self> {
        history.check(usize::try_from(agent.updates())?)?;
        let checkpoint = Checkpoint::from_bytes(agent.checkpoint()?.to_bytes()?)?;
        Ok(Self {
            checkpoint,
            history,
        })
    }

    fn resume(self, device: &Device) -> Result<(Dqn<Mlp>, History)> {
        let mut restored = learner(device, 99)?;
        restored.restore(&self.checkpoint)?;
        Ok((restored, self.history))
    }
}

fn device() -> Result<Device> {
    #[cfg(any(feature = "cpu", feature = "cuda"))]
    {
        Ok(arbolearn_burn::default_device())
    }
    #[cfg(not(any(feature = "cpu", feature = "cuda")))]
    {
        Err("enable the cpu or cuda feature to run this example".into())
    }
}

fn run(device: &Device, last: bool) -> Result<Policy> {
    let mut agent = learner(device, 11)?;
    let batch = replay(&agent)?;
    if last {
        train(&mut agent, &batch, TOTAL)?;
        return Ok(agent.policy(EpsilonGreedy::GREEDY));
    }

    // Pause between two reads and rebuild the batch on resume.
    let mut history = History::default();
    history.advance(&mut agent, &batch, 53)?;
    drop(batch);
    let paused = Paused::save(agent, history)?;
    let (mut agent, mut history) = paused.resume(device)?;
    let batch = replay(&agent)?;
    history.advance(&mut agent, &batch, TOTAL)?;
    from_mean(device, history.finish()?)
}

fn from_mean(device: &Device, mean: MlpWeights) -> Result<Policy> {
    let model = Mlp::from_weights(&mean, device)?;
    Ok(QPolicy::from_model(model, device, EpsilonGreedy::GREEDY)?)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let last = match (args.next().as_deref(), args.next()) {
        (None, None) => false,
        (Some("--last"), None) => true,
        _ => return Err("usage: average [--last]".into()),
    };
    let policy = run(&device()?, last)?;
    let states = states();
    let values = policy.values(&states.each_ref())?;
    let mut rng = Rng::new(7);
    for (view, q) in states.iter().zip(values) {
        let action = view
            .choose_with(&q, EpsilonGreedy::GREEDY, &mut rng)?
            .action;
        println!(
            "Legal actions {:?}, Q values {q:.5?}, selected {action}",
            view.actions
        );
    }
    Ok(())
}

#[cfg(all(test, feature = "cpu"))]
#[path = "average/tests.rs"]
mod tests;
