//! The application owns the simulator, replay and all random streams. The learner owns Adam and the frozen target.
//! Save every part at the same step boundary to continue a run without changing its results.
use arbolearn::rl::{
    Discrete, End, Env, Runner, Step, Transition,
    control::EpsilonGreedy,
    state::{ReplayState, RunnerState},
    training::{ReplayConfig, ReplayTrainer},
};
use arbolearn::rng::Rng;
use arbolearn_burn::{
    Checkpoint, Dqn, DqnConfig, Mlp, MlpWeights, Network, RecordError, default_device,
    dqn::{Row, Rule, Update},
};
use burn::{
    module::Module,
    tensor::{Bytes, Tensor},
};
use std::num::NonZeroUsize;

#[cfg(feature = "cpu")]
#[path = "resume/process.rs"]
mod process;

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

// A second task shares this model. Only the Q head receives gradients during DQN training.
#[derive(Module, Debug)]
struct Heads {
    q: Mlp,
    auxiliary: Mlp,
}

impl Network for Heads {
    fn inputs(&self) -> usize {
        self.q.inputs()
    }

    fn outputs(&self) -> usize {
        self.q.outputs()
    }

    fn forward(&self, inputs: Tensor<2>) -> Tensor<2> {
        self.q.forward(inputs)
    }
}

#[test]
fn resume_a_wrapped_replay_with_pending_updates() -> Result<()> {
    check_resume(Rule::Dqn, Rule::Double)?;
    check_resume(Rule::Double, Rule::Dqn)
}

fn check_resume(rule: Rule, other_rule: Rule) -> Result<()> {
    let device = default_device();
    let learner = |seed, rule| {
        let model = Heads {
            q: Mlp::new(1, 4, 2, &device, seed)?,
            auxiliary: Mlp::new(1, 3, 1, &device, seed + 1)?,
        };
        let config = DqnConfig {
            rule,
            sync_every: 3,
            ..DqnConfig::default()
        };
        Dqn::new(model, &device, config)
    };
    let mut reference = learner(41, rule)?;
    let auxiliary = reference.model().auxiliary.export()?;
    let mut replay = ReplayTrainer::new(
        ReplayConfig {
            capacity: 5,
            warmup: 3,
            every: 2,
            updates: 2,
            batch_size: 3,
        },
        23,
    )?;
    replay.extend((0..7).map(|i| {
        let x = i as f32 - 3.;
        let mut next = Step::new(Discrete::new([x + 0.5], [0, 1]), f64::from(x));
        if i == 6 {
            next.end = End::Truncated;
        }
        Transition {
            observation: Discrete::new([x], [0, 1]),
            action: i % 2,
            info: (),
            next,
        }
    }));
    let stale = replay.state();
    for _ in 0..2 {
        assert!(replay.update(&mut reference)?.is_some());
    }
    assert_eq!(replay.pending(), 4);

    // Save both parts at the same update boundary. Replay rows go from oldest to newest.
    let checkpoint = reference.checkpoint()?.to_bytes()?;
    let state = replay.state();
    let rows = replay.replay().iter().cloned().collect::<Vec<_>>();
    let checkpoint = Checkpoint::from_bytes(checkpoint)?;

    let mut wrong = learner(71, other_rule)?;
    let online = wrong.model().q.export()?;
    let target = wrong.target().q.export()?;
    assert!(matches!(
        wrong.restore(&checkpoint),
        Err(RecordError::Validation(_))
    ));
    assert_eq!(wrong.updates(), 0);
    assert_eq!(wrong.model().q.export()?, online);
    assert_eq!(wrong.target().q.export()?, target);

    let resume = |schedule: ReplayState| -> Result<_, Box<dyn std::error::Error>> {
        let mut agent = learner(71, rule)?;
        agent.restore(&checkpoint)?;
        // Both counters start at zero here and every successful replay call
        // makes exactly one DQN update. Other learners can take several steps.
        if agent.updates() != schedule.completed {
            return Err("replay and learner updates differ".into());
        }
        Ok((
            agent,
            ReplayTrainer::from_state(schedule, rows.iter().cloned())?,
        ))
    };
    assert!(resume(stale).is_err());
    let (mut resumed, mut restored) = resume(state)?;
    assert_eq!(resumed.model().auxiliary.export()?, auxiliary);
    assert_eq!(resumed.target().q.export()?, reference.target().q.export()?);

    for step in 3..=6 {
        let expected = replay.update(&mut reference)?.ok_or("missing update")?;
        assert_eq!(expected.step, step);
        assert_eq!(expected.synced, step % 3 == 0);
        assert_eq!(restored.update(&mut resumed)?, Some(expected));
        assert_eq!(restored.state(), replay.state());
        assert_eq!(resumed.model().q.export()?, reference.model().q.export()?);
        assert_eq!(resumed.target().q.export()?, reference.target().q.export()?);
    }
    assert_eq!(resumed.model().auxiliary.export()?, auxiliary);
    assert!(restored.update(&mut resumed)?.is_none());
    Ok(())
}

type View = Discrete<[f32; 2], usize>;

// The policy sees noisy readings of the position and speed. The wind stays hidden, so the
// environment and the pending observation cannot be reconstructed from each other.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct CartState {
    position: f64,
    velocity: f64,
    wind: f64,
}

// Deliberately not `Clone`, as with a simulator that only exposes its state.
struct Cart(CartState);

impl Cart {
    fn observe(&self, rng: &mut Rng) -> View {
        let mut read = |x: f64| (x + 0.1 * (rng.open01() - 0.5)) as f32;
        Discrete::new([read(self.0.position), read(self.0.velocity)], [0, 1, 2])
    }
}

impl Env for Cart {
    type Observation = View;
    type Action = usize;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, rng: &mut Rng) -> Result<View, Self::Error> {
        self.0 = CartState {
            position: rng.open01() - 0.5,
            velocity: 0.,
            wind: 0.2 * (rng.open01() - 0.5),
        };
        Ok(self.observe(rng))
    }

    fn step(&mut self, &action: &usize, rng: &mut Rng) -> Result<Step<View>, Self::Error> {
        if action > 2 {
            return Err("unknown thrust");
        }
        let cart = &mut self.0;
        cart.wind = 0.8 * cart.wind + 0.1 * (rng.open01() - 0.5);
        cart.velocity = 0.7 * cart.velocity + 0.2 * (action as f64 - 1.) + cart.wind;
        cart.position += cart.velocity;
        let position = cart.position.abs();
        let view = self.observe(rng);
        Ok(if position > 1. {
            Step::terminal(view, -2.)
        } else {
            Step::new(view, 0.1 - position)
        })
    }
}

/// Everything needed to continue, captured between two calls to [`Run::advance`].
#[derive(Clone)]
struct Saved {
    env: CartState,
    /// The pending observation, time limit, and the reset, dynamics and action streams.
    runner: RunnerState<View>,
    /// The sampling stream, update schedule and backlog.
    replay: ReplayState,
    /// Oldest to newest.
    rows: Vec<Row<[f32; 2]>>,
    /// Online and target weights, Adam moments and the update count.
    learner: Bytes,
}

/// The visible result of one step and all state that can be compared directly.
#[derive(Debug, PartialEq)]
struct Event {
    row: Row<[f32; 2]>,
    update: Option<Update>,
    env: CartState,
    runner: RunnerState<View>,
    replay: ReplayState,
    online: MlpWeights,
    target: MlpWeights,
}

struct Run {
    runner: Runner<Cart>,
    replay: ReplayTrainer<Row<[f32; 2]>>,
    agent: Dqn<Mlp>,
}

impl Run {
    fn learner(rule: Rule, seed: u64) -> Result<Dqn<Mlp>> {
        let device = default_device();
        let config = DqnConfig {
            rule,
            learning_rate: 0.01,
            sync_every: 7,
            ..DqnConfig::default()
        };
        Ok(Dqn::new(
            Mlp::new(2, 8, 3, &device, seed)?,
            &device,
            config,
        )?)
    }

    fn new(rule: Rule) -> Result<Self> {
        let limit = NonZeroUsize::new(8).ok_or("empty time limit")?;
        let config = ReplayConfig {
            capacity: 16,
            warmup: 6,
            every: 2,
            updates: 2,
            batch_size: 5,
        };
        Ok(Self {
            runner: Runner::new(Cart(CartState::default()), 52).with_time_limit(limit),
            replay: ReplayTrainer::new(config, 87)?,
            agent: Self::learner(rule, 19)?,
        })
    }

    /// Collect one row with the current weights, then make at most one update. Each
    /// trigger schedules two, so every other boundary leaves one pending.
    fn advance(&mut self) -> Result<Event> {
        // Each reset forks a new action stream. Explore often enough for the rest of a short
        // episode to depend on the saved one.
        let mut policy = self.agent.policy(EpsilonGreedy::new(0.8)?);
        let row = self.runner.step(&mut policy)?;
        self.replay.push(row.clone());
        let update = self.replay.update(&mut self.agent)?;
        Ok(Event {
            row,
            update,
            env: self.runner.env().0,
            runner: self.runner.state(),
            replay: self.replay.state(),
            online: self.agent.model().export()?,
            target: self.agent.target().export()?,
        })
    }

    fn save(&self) -> Result<Saved> {
        Ok(Saved {
            env: self.runner.env().0,
            runner: self.runner.state(),
            replay: self.replay.state(),
            rows: self.replay.replay().iter().cloned().collect(),
            learner: self.agent.checkpoint()?.to_bytes()?,
        })
    }

    fn resume(rule: Rule, saved: Saved) -> Result<Self> {
        // Start from other weights. The checkpoint must replace all of them.
        let mut agent = Self::learner(rule, 1907)?;
        agent.restore(&Checkpoint::from_bytes(saved.learner)?)?;
        if agent.updates() != saved.replay.completed {
            return Err("replay and learner updates differ".into());
        }
        Ok(Self {
            runner: Runner::from_state(Cart(saved.env), saved.runner)?,
            replay: ReplayTrainer::from_state(saved.replay, saved.rows)?,
            agent,
        })
    }
}

#[test]
fn resume_collection_and_training_in_a_running_simulator() -> Result<()> {
    check_collection(Rule::Dqn)?;
    check_collection(Rule::Double)
}

struct Reference {
    run: Run,
    events: Vec<Event>,
    cuts: Vec<(End, usize, Saved)>,
}

fn reference(rule: Rule) -> Result<Reference> {
    const STEPS: usize = 120;
    let mut run = Run::new(rule)?;
    let mut events = Vec::new();
    // Stop once in the middle of an episode, after a terminal, and after a time limit.
    let mut cuts: Vec<(End, usize, Saved)> = Vec::new();
    for step in 1..=STEPS {
        let event = run.advance()?;
        let end = event.row.next.end;
        // Wait for evicted rows, an update still pending, and a target behind the online network.
        let ready =
            event.replay.seen > 20 && event.replay.pending > 0 && event.online != event.target;
        // Two steps into an episode the hidden state and speed are no longer at their reset values.
        let inside = end.done() || event.runner.elapsed >= 2;
        if ready && inside && cuts.iter().all(|(kind, ..)| *kind != end) {
            assert_eq!(event.runner.observation.is_none(), end.done());
            cuts.push((end, step, run.save()?));
        }
        events.push(event);
    }
    assert_eq!(
        cuts.len(),
        3,
        "{rule:?} did not reach every kind of boundary"
    );
    Ok(Reference { run, events, cuts })
}

fn check_collection(rule: Rule) -> Result<()> {
    let Reference { run, events, cuts } = reference(rule)?;
    for (end, step, saved) in &cuts {
        let expected = events.get(*step..).ok_or("missing continuation")?;
        // The remaining run covers both resets, target copies and a full turn of the ring.
        for kind in [End::Terminated, End::Truncated] {
            assert!(expected.iter().any(|e| e.row.next.end == kind));
        }
        let copies = expected.iter().filter_map(|e| e.update);
        assert!(copies.filter(|u| u.synced).count() >= 2);
        assert!(expected.len() > saved.replay.config.capacity);

        let mut resumed = Run::resume(rule, saved.clone())?;
        for (i, event) in expected.iter().enumerate() {
            assert_eq!(
                &resumed.advance()?,
                event,
                "{rule:?} saved after {end:?} at step {step}, continued for {i} steps"
            );
        }
        assert!(
            resumed
                .replay
                .replay()
                .iter()
                .eq(run.replay.replay().iter())
        );
    }

    // Losing any one part must change the continuation. Otherwise the comparison above
    // could pass without restoring it.
    let (_, step, saved) = cuts
        .iter()
        .find(|(end, ..)| !end.done())
        .ok_or("missing cut inside an episode")?;
    let expected = events.get(*step..).ok_or("missing continuation")?;
    type Omission = (&'static str, fn(&mut Saved));
    let omissions: [Omission; 7] = [
        ("environment", |s| s.env = CartState::default()),
        ("observation", |s| s.runner.observation = None),
        ("reset stream", |s| s.runner.resets = Rng::new(1).state()),
        ("dynamics stream", |s| {
            s.runner.dynamics = Rng::new(1).state()
        }),
        ("action stream", |s| s.runner.actions = Rng::new(1).state()),
        ("sampling stream", |s| {
            s.replay.sampling = Rng::new(1).state()
        }),
        ("replay order", |s| s.rows.reverse()),
    ];
    for (part, lose) in omissions {
        let mut partial = saved.clone();
        lose(&mut partial);
        let mut resumed = Run::resume(rule, partial)?;
        let mut differs = false;
        for event in expected {
            // Compare results only. The altered state itself would differ trivially.
            let actual = resumed.advance()?;
            if actual.row != event.row || actual.online != event.online {
                differs = true;
                break;
            }
        }
        assert!(differs, "{rule:?} continued unchanged without the {part}");
    }
    Ok(())
}
