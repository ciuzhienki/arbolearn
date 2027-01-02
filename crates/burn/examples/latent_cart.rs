//! Train a recurrent planner on logged pushes. Only cart position and pole angle are visible. A model fitted to those recordings supplies the search labels.

#[path = "../../../examples/common/cart_model.rs"]
mod cart_model;
use arbolearn::rl::{
    Discrete, Env, EnvExt, Policy, Replay, Report, Transition, evaluate,
    latent::{Greedy, Weights},
    planning::{Deterministic, Measured, OneStep, Planner},
    select_by_return,
};
use arbolearn::rng::Rng;
use arbolearn::search::Noise;
use arbolearn_burn::default_device;
use arbolearn_burn::latent::{Sample, Shape, Target, Trainer, Units};
use arbolearn_envs::CartPole;
use cart_model::{Encoder, Frame, GAMMA, Memory, Visible, displacement, record, stream, task};
use std::num::{NonZeroU32, NonZeroUsize};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Input = [f32; 4];
type Buffer = Replay<Sample<Input>>;
const SCALE: f64 = 0.04;
const VISITS: u32 = 8;

#[derive(Clone, Copy, Debug)]
enum Features {
    Position,
    Change,
}

impl Features {
    fn input(self, prev: Option<Frame>, obs: &Visible) -> Discrete<Input, usize> {
        let [x, angle] = obs.state;
        let [dx, da] = match (self, prev) {
            (Self::Change, Some(last)) => displacement(last, obs.state),
            _ => [0., 0.],
        };
        Discrete::new([x, angle * 5., dx as f32, da as f32], obs.actions.clone())
    }

    fn live(
        self,
    ) -> impl Env<
        Observation = Discrete<Input, usize>,
        Action = usize,
        Reward = f64,
        Error = arbolearn_envs::Error,
    > {
        task()
            .with_memory(None, move |prev, _, obs| {
                self.input(prev.replace(obs.state), &obs)
            })
            .map_reward(|r| r * SCALE)
    }
}

fn dataset(seed: u64, n: usize) -> Result<[Buffer; 2]> {
    let rows = record(seed, n)?;
    let encoder = Encoder::fit(&rows, Memory::TwoFramesAndPush)?;
    let fit = encoder.planning_model(&rows)?;
    let model = Deterministic::new(
        GAMMA,
        |s, a| fit.step(s, a),
        |obs| 0.5 * (fit.q(obs.state, 0) + fit.q(obs.state, 1)),
    )?;
    let mut planner = Planner::new(Measured::new(model), VISITS);
    planner.spec.noise = Noise::Zero;
    let mut teacher = planner.recurrent();
    let mut rng = Rng::new(seed + 219);
    let size = NonZeroUsize::new(n).ok_or("empty dataset")?;
    let mut buffers = [(); 2].map(|()| Replay::new(size));
    for (last, row) in stream(&rows) {
        let state = encoder.encode(last, &row.observation);
        let decision = teacher.act(&state, &mut rng)?;
        let mut target = Target::from_search(2, &decision.info)?;
        target.value *= SCALE;
        for (view, rows) in [Features::Position, Features::Change]
            .into_iter()
            .zip(&mut buffers)
        {
            let obs = &row.observation;
            let prev = last.map(|(frame, _)| frame);
            rows.push(Transition {
                observation: view.input(prev, obs),
                action: row.action,
                info: target.clone(),
                next: row
                    .next
                    .clone()
                    .map_observation(|next| view.input(Some(obs.state), &next))
                    .map_reward(|r| r * SCALE),
            });
        }
    }
    println!(
        "Teacher, {seed}, {n} interactions, {} recurrent predictions",
        planner.evaluator.counts().recurrent_rows
    );
    Ok(buffers)
}

fn fit(rows: &Buffer, seed: u64, units: Units) -> Result<Weights> {
    let mut trainer = Trainer::new_with_units(
        Shape::gated(4, 24, 2)?,
        &default_device(),
        0.007,
        seed,
        units,
    )?;
    let mut rng = Rng::new(seed + 607);
    let mut loss = 0.;
    let length = NonZeroUsize::new(4).ok_or("zero length")?;
    for _ in 0..384 {
        let windows = (0..64)
            .map(|_| rows.sample_sequence(&mut rng, 8, length))
            .collect::<Option<Vec<_>>>()
            .ok_or("empty recording")?;
        loss = trainer.update(&windows.iter().collect::<Vec<_>>())?;
    }
    println!("Training, {seed}, loss {loss:.6}");
    Ok(trainer.snapshot()?)
}

#[path = "latent_cart/attribution.rs"]
mod attribution;
#[path = "latent_cart/diagnosis.rs"]
mod diagnosis;

#[derive(Clone, Copy, Debug)]
enum Method {
    Policy,
    Backup,
    Search(u32, u32),
}
fn score(
    model: &Weights,
    features: Features,
    method: Method,
    test: u64,
    trials: usize,
) -> Result<(Report, usize)> {
    let mut dynamics = Measured::new(model.model(GAMMA)?);
    let env = model.environment(features.live());
    let report = match method {
        Method::Policy => evaluate(env, &mut Greedy, test, trials, CartPole::LIMIT)?,
        Method::Backup => evaluate(
            env,
            &mut OneStep::new(&mut dynamics),
            test,
            trials,
            CartPole::LIMIT,
        )?,
        Method::Search(visits, depth) => {
            let mut planner = Planner::new(dynamics, visits);
            planner.spec.noise = Noise::Zero;
            let mut policy = planner.recurrent();
            if let Some(depth) = NonZeroU32::new(depth) {
                policy = policy.with_horizon(depth);
            }
            let report = evaluate(env, &mut policy, test, trials, CartPole::LIMIT)?;
            dynamics = planner.evaluator;
            report
        }
    };
    Ok((report, dynamics.counts().recurrent_rows))
}

// Budget selection costs extra real interactions. Restrict the choice to candidates declared before the comparison and use separate reset streams.
fn select(model: &Weights, features: Features, seed: u64, test: u64, trials: usize) -> Result<()> {
    let candidates = [
        Method::Policy,
        Method::Backup,
        Method::Search(8, 1),
        Method::Search(32, 1),
        Method::Search(8, 3),
        Method::Search(8, 0),
        Method::Search(32, 3),
        Method::Search(32, 0),
    ];
    let mut steps = 0usize;
    let mut predictions = 0;
    let best = select_by_return(candidates, |&m| {
        let (validation, calls) = score(model, features, m, 31777, 8).map_err(|e| e.to_string())?;
        steps += validation.episodes().iter().map(|e| e.steps).sum::<usize>();
        predictions += calls;
        Ok::<_, String>(validation)
    })?;
    let (report, calls) = score(model, features, best.choice, test, trials)?;
    println!(
        "Selected, {seed}, {features:?}, {:?}, {:.3}, {steps}, {predictions}, {calls}",
        best.choice,
        report.mean_length()
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut units = Units {
        reward: SCALE as f32,
        value: 1.,
    };
    let mode = args.next();
    let (first, seeds, test, trials) = match mode.as_deref() {
        None => (4000, 1, 71127, 16),
        Some("--confirm" | "--calibrate" | "--lambda" | "--attribution") => (5000, 8, 62131, 32),
        Some("--lambda-confirm") => (6000, 16, 97301, 32),
        Some("--shared-unit") => {
            units = Units::default();
            (5000, 8, 62131, 32)
        }
        _ => {
            return Err("usage: latent_cart [--confirm|--shared-unit|--calibrate|--lambda|--lambda-confirm|--attribution]".into());
        }
    };
    if args.next().is_some() {
        return Err("unexpected arguments".into());
    }
    println!("Training units {units:?}");
    for seed in first..first + seeds {
        let buffers = dataset(seed, 8192)?;
        for (features, rows) in [Features::Position, Features::Change]
            .into_iter()
            .zip(buffers)
        {
            let confirm = mode.as_deref() == Some("--lambda-confirm");
            let attribute = mode.as_deref() == Some("--attribution");
            if (confirm || attribute) && matches!(features, Features::Position) {
                continue;
            }
            let model = fit(&rows, seed, units)?;
            if attribute {
                attribution::run(&model, features, seed, test, trials)?;
                continue;
            }
            if confirm {
                diagnosis::confirm(&model, features, seed, test, trials)?;
                continue;
            }
            if mode.as_deref() == Some("--lambda") {
                diagnosis::traces(&model, features, seed, test, trials)?;
                continue;
            }
            if mode.as_deref() == Some("--calibrate") {
                diagnosis::calibrate(&model, features, seed, test, trials)?;
                continue;
            }
            select(&model, features, seed, test, trials)?;
            diagnosis::drift(&model, features, seed)?;
            let mut baseline = None;
            for method in [
                Method::Policy,
                Method::Backup,
                Method::Search(8, 1),
                Method::Search(32, 1),
                Method::Search(8, 3),
                Method::Search(32, 3),
                Method::Search(32, 8),
                Method::Search(8, 0),
                Method::Search(32, 0),
            ] {
                let (report, calls) = score(&model, features, method, test, trials)?;
                let direct = baseline.get_or_insert_with(|| report.clone());
                let delta = report.paired_rewards(direct)?.mean_delta / SCALE;
                let length = report.mean_length();
                let work = calls as f64 / (length * trials as f64);
                println!(
                    "Score, {seed}, {features:?}, {method:?}, {length:.3}, {delta:+.3}, {work:.4}"
                );
            }
            diagnosis::reward(&model, features, seed, test, trials)?;
        }
    }
    Ok(())
}

#[test]
fn replay_matches_online_features_and_keeps_the_behavior_push() -> Result<()> {
    use arbolearn::rl::{Decision, Runner};
    let buffers = dataset(23, 512)?;
    let actual = record(23, 512)?;
    for (features, rows) in [Features::Position, Features::Change]
        .into_iter()
        .zip(buffers)
    {
        let mut replay = Runner::new(features.live(), 23);
        assert_eq!(rows.len(), actual.len());
        for (logged, row) in actual.iter().zip(rows.iter()) {
            let mut fixed = |_: &Discrete<Input, usize>, _: &mut Rng| {
                Ok::<_, std::convert::Infallible>(Decision::new(logged.action))
            };
            let step = replay.step(&mut fixed)?;
            assert_eq!(step.observation, row.observation);
            assert_eq!(step.next, row.next);
            assert_eq!(step.action, row.action);
            assert_eq!(row.info.policy.len(), 2);
        }
    }
    Ok(())
}
