//! Schedule four jobs on one machine. Each decision removes a slot from the legal set.
//! The policy learns from total completion time. A shortest-first reference is used only for evaluation.

use arbolearn::rl::{Discrete, Env, Runner, Step, collect_batch, evaluate_batch_with};
use arbolearn::rng::Rng;
use arbolearn_burn::{CategoricalPpo, Mlp, PpoConfig, default_device};

#[cfg(feature = "search")]
#[path = "dispatch/search.rs"]
mod search;

#[derive(Clone, Copy, Debug)]
enum Method {
    Ppo,
    #[cfg(feature = "search")]
    OneStep,
    #[cfg(feature = "search")]
    Sampled,
    #[cfg(feature = "search")]
    Tree,
    #[cfg(feature = "search")]
    Recommended,
}

const JOBS: usize = 4;
const TRIALS: usize = 512;
type View = Discrete<[f32; JOBS], usize>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Default)]
struct Queue {
    durations: [f32; JOBS],
    original: [f32; JOBS],
}

impl Queue {
    fn view(&self) -> View {
        let pending = self
            .durations
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d > 0.0).then_some(i))
            .collect::<Vec<_>>();
        Discrete::new(self.durations, pending)
    }

    // Exchanging two adjacent jobs to put the shorter one first saves their difference in total completion time.
    fn optimum(&self) -> f64 {
        let mut times = self.original;
        times.sort_by(f32::total_cmp);
        times
            .iter()
            .rev()
            .enumerate()
            .map(|(i, &t)| (i + 1) as f64 * f64::from(t))
            .sum()
    }
}

impl Env for Queue {
    type Observation = View;
    type Action = usize;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, rng: &mut Rng) -> std::result::Result<View, Self::Error> {
        self.durations = self.durations.map(|_| (0.1 + 0.9 * rng.open01()) as f32);
        self.original = self.durations;
        Ok(self.view())
    }

    fn step(
        &mut self,
        &action: &usize,
        _: &mut Rng,
    ) -> std::result::Result<Step<View>, Self::Error> {
        self.serve(action)
    }
}

impl Queue {
    fn serve(&mut self, action: usize) -> std::result::Result<Step<View>, &'static str> {
        let slot = self
            .durations
            .get_mut(action)
            .filter(|d| **d > 0.0)
            .ok_or("job unavailable")?;
        let elapsed = std::mem::take(slot);
        let next = self.view();
        // Every job still pending at the start of this interval finishes this much later.
        let reward = -f64::from(elapsed) * (next.actions.len() + 1) as f64;
        Ok(if next.actions.is_empty() {
            Step::terminal(next, reward)
        } else {
            Step::new(next, reward)
        })
    }
}

fn score(agent: &CategoricalPpo<Mlp>) -> Result<f64> {
    let mut optimum = 0.0;
    let mut exact = 0;
    let report = evaluate_batch_with(
        Queue::default,
        &mut agent.greedy(),
        3753,
        TRIALS,
        JOBS,
        64,
        |_, env, episode, _| {
            let best = env.optimum();
            optimum += best;
            exact += usize::from(-episode.reward == best);
        },
    )?;
    let cost = -report.mean_reward();
    let gap = cost / (optimum / TRIALS as f64) - 1.0;
    println!(
        "Mean total completion time {cost:.4}, {:.3}% over optimum, {exact}/{TRIALS} optimal orders",
        100.0 * gap
    );
    Ok(gap)
}

fn experiment(seed: u64, method: Method, rounds: usize) -> Result<(f64, f64, CategoricalPpo<Mlp>)> {
    let device = default_device();
    let model = Mlp::new(JOBS, 48, JOBS + 1, &device, seed)?;
    let mut agent = CategoricalPpo::new(
        model,
        &device,
        PpoConfig {
            gamma: 1.0,
            lambda: 1.0,
            learning_rate: 0.0025,
            ..Default::default()
        },
    )?;
    let mut streams = Rng::new(seed.wrapping_add(1));
    let mut shuffle = streams.fork();
    let mut runners = (0..64)
        .map(|_| Runner::new(Queue::default(), streams.next_u64()))
        .collect::<Vec<_>>();
    let mut lanes = Vec::new();
    let before = score(&agent)?;
    #[cfg(feature = "search")]
    let mut planning = streams.fork();
    let mut simulated = 0;
    let mut steps = 0;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        collect_batch(&mut runners, &mut agent.policy(), JOBS, &mut lanes)?;
        let (report, calls) = match method {
            Method::Ppo => (agent.update(&lanes, &mut shuffle)?, 0usize),
            #[cfg(feature = "search")]
            _ => search::teach(method, &mut agent, &lanes, &mut planning, &mut shuffle)?,
        };
        simulated += calls;
        steps += report.steps;
    }
    println!(
        "{method:?} seed={seed} decisions={} model_steps={simulated} updates={steps} time={:.3}s",
        rounds * JOBS * runners.len(),
        start.elapsed().as_secs_f64()
    );
    Ok((before, score(&agent)?, agent))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next();
    let rounds = args.next().map(|x| x.parse()).transpose()?.unwrap_or(80);
    let seed = args.next().map(|x| x.parse()).transpose()?.unwrap_or(47);
    if args.next().is_some() || rounds == 0 {
        return Err("expected a positive number of rounds and an optional seed".into());
    }
    let methods: &[Method] = match mode.as_deref() {
        None | Some("--ppo") => &[Method::Ppo],
        #[cfg(feature = "search")]
        Some("--one-step") => &[Method::OneStep],
        #[cfg(feature = "search")]
        Some("--sampled") => &[Method::Sampled],
        #[cfg(feature = "search")]
        Some("--tree" | "--budget") => &[Method::Tree],
        #[cfg(feature = "search")]
        Some("--recommended") => &[Method::Recommended],
        #[cfg(feature = "search")]
        Some("--compare" | "--audit") => &[Method::Ppo, Method::OneStep, Method::Sampled, Method::Tree, Method::Recommended],
        _ => return Err("dispatch [--ppo|--one-step|--sampled|--tree|--recommended|--compare|--audit|--budget] [rounds] [seed]. Enable the search feature for planning.".into()),
    };
    for &method in methods {
        let (_, _, actor) = experiment(seed, method, rounds)?;
        #[cfg(feature = "search")]
        match mode.as_deref() {
            Some("--audit") => search::audit(&actor)?,
            Some("--budget") => search::budget(&actor)?,
            _ => {}
        }
        drop(actor);
    }
    Ok(())
}

#[test]
fn learns_to_minimize_total_completion_time_on_new_queues() -> Result<()> {
    for seed in [47, 98, 171] {
        let (before, after, _) = experiment(seed, Method::Ppo, 80)?;
        assert!(
            (0.0..0.03).contains(&after) && after < before / 3.0,
            "seed {seed}, gap {before} to {after}"
        );
    }
    Ok(())
}
