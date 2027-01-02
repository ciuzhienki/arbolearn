//! Change who controls the trajectory after each disagreement in CartPole.
use super::quality::Actor;
use arbolearn::rl::{
    Discrete, End, Env, Report, Step,
    control::{Scorer, ValuePolicy},
    evaluate_batch_with,
    planning::{Deterministic, OneStep, PriorScope, ScoreUse, Scored},
};
use arbolearn::rng::Rng;
use arbolearn::root::Rule;
use arbolearn_envs::CartPole;
use serde_json::{Value, json};

type State = [f64; 4];
type View = Discrete<[f32; 4], usize>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Error = <CartPole as Env>::Error;
const GAMMA: f64 = 0.95;

pub(crate) fn motion(state: &[f32; 4], a: usize) -> std::result::Result<Step<View>, &'static str> {
    let step = CartPole::simulate(state.map(f64::from), a).map_err(|_| "invalid pole push")?;
    let n = if step.end.done() { 0 } else { 2 };
    Ok(step.map_observation(|s| Discrete::new(s.map(|x| x as f32), (0..n).collect::<Vec<_>>())))
}

#[derive(Default)]
struct Trace {
    game: CartPole,
    path: Vec<(State, usize)>,
}

impl Env for Trace {
    type Observation = View;
    type Action = usize;
    type Reward = f64;
    type Error = Error;
    fn reset(&mut self, rng: &mut Rng) -> std::result::Result<View, Error> {
        self.path.clear();
        self.game.reset(rng)
    }
    fn step(&mut self, a: &usize, rng: &mut Rng) -> std::result::Result<Step<View>, Error> {
        let before = self.game.state();
        let step = self.game.step(a, rng)?;
        if let Some(s) = before {
            self.path.push((s, *a));
        }
        Ok(step)
    }
}

struct Handoff {
    time: usize,
    state: State,
    direct: usize,
    full: usize,
    backup_margin: f64,
    q_margin: f64,
    length: usize,
    survives: bool,
}

fn view(s: State) -> View {
    Discrete::new(s.map(|x| x as f32), [0, 1])
}

// Every suffix begins on a full-policy state and keeps the original deadline.
fn continue_direct(actor: &mut Actor, jobs: &mut [Handoff]) -> Result<usize> {
    let mut active = jobs.iter_mut().map(|j| (j.state, j)).collect::<Vec<_>>();
    let mut work = 0;
    while !active.is_empty() {
        for group in active.chunks_mut(512) {
            let states = group.iter().map(|(s, _)| view(*s)).collect::<Vec<_>>();
            let scores = actor.scores(&states.iter().collect::<Vec<_>>())?;
            if scores.len() != states.len() {
                return Err("short suffix batch".into());
            }
            for ((s, job), row) in group.iter_mut().zip(scores) {
                let action = row.greedy().ok_or("invalid direct scores")?;
                if job.length == job.time && job.direct != action {
                    return Err("first action drift".into());
                }
                let step = CartPole::simulate(*s, action)?;
                work += 1;
                job.length += 1;
                *s = step.observation;
                job.survives = !step.end.done();
            }
        }
        active.retain(|(_, j)| j.survives && j.length < CartPole::LIMIT);
    }
    Ok(work)
}

// From a live child the next angle is independent of the second push.
fn angle(job: &Handoff, a: usize) -> Result<(f64, f64)> {
    let one = CartPole::simulate(job.state, a)?;
    if one.end.done() {
        return Err("loss where both pushes terminate".into());
    }
    let two = CartPole::simulate(one.observation, 0)?;
    Ok((one.observation[2], two.observation[2]))
}

fn interventions(changes: &[Handoff], start: usize, end: usize, lost: bool) -> Result<Value> {
    if changes.first().map_or(end, |x| x.length) != start {
        return Err("direct prefix drift".into());
    }
    if !lost {
        return Ok(Value::Null);
    }
    let index = changes
        .iter()
        .rposition(|j| j.survives)
        .ok_or("missing last handoff")?;
    let job = changes.get(index).ok_or("critical handoff")?;
    let (first, d) = angle(job, job.direct)?;
    let (same, f) = angle(job, job.full)?;
    if first != same {
        return Err("immediate angle differs".into());
    }
    Ok(json!([
        index,
        job.direct,
        job.full,
        job.q_margin,
        job.backup_margin,
        first,
        d,
        f
    ]))
}

pub(crate) fn review(
    actor: &Actor,
    seed: u64,
    test: u64,
    [direct, once, full]: [&Report; 3],
) -> Result<()> {
    let lost = direct
        .episodes()
        .iter()
        .zip(full.episodes())
        .map(|(a, b)| a.end == End::Truncated && b.end == End::Terminated)
        .collect::<Vec<_>>();
    let lost_count = lost.iter().filter(|&&x| x).count();
    if lost_count == 0 {
        return Ok(());
    }
    let (mut edges, mut leaves) = (0usize, 0usize);
    let step = |state: &[f32; 4], a: usize| {
        let next = motion(state, a)?;
        edges += 1;
        leaves += usize::from(!next.end.done());
        Ok::<_, &'static str>(next)
    };
    let mut model = Scored::new(
        Deterministic::new(GAMMA, step, |_| 0.)?,
        ValuePolicy::new(actor.clone(), Rule::GREEDY),
        ScoreUse::Value,
    );
    model.scope = PriorScope::Interior;
    let mut paths = vec![Vec::new(); lost.len()];
    let report = evaluate_batch_with(
        Trace::default,
        &mut OneStep::new(&mut model),
        test,
        lost.len(),
        CartPole::LIMIT,
        32,
        |i, env, _, _| {
            if let Some(path) = paths.get_mut(i) {
                path.clone_from(&env.path);
            }
        },
    )?;
    if &report != full {
        return Err("replayed full trajectory differs".into());
    }
    let mut source = actor.clone();
    let mut jobs = Vec::new();
    let mut ranges = Vec::new();
    for path in &paths {
        let start = jobs.len();
        let states = path.iter().map(|(s, _)| view(*s)).collect::<Vec<_>>();
        let observations = states.iter().collect::<Vec<_>>();
        let raw = source.scores(&observations)?;
        let backed = OneStep::new(&mut model).values(&observations)?;
        for (t, ((&(s, b), q), p)) in path.iter().zip(raw).zip(backed).enumerate() {
            let a = q.greedy().ok_or("bad q")?;
            if p.greedy() != Some(b) {
                return Err("replayed plan differs".into());
            }
            if a != b {
                let margin = |scores: &arbolearn::rl::control::Scores<usize>, i, j| -> Result<f64> {
                    let value = |i: usize| scores.values.get(i).map(|x| x.1).ok_or("missing score");
                    Ok(value(i)? - value(j)?)
                };
                jobs.push(Handoff {
                    time: t,
                    state: s,
                    direct: a,
                    full: b,
                    backup_margin: margin(&p, b, a)?,
                    q_margin: margin(&q, a, b)?,
                    length: t,
                    survives: true,
                });
            }
        }
        ranges.push(start..jobs.len());
    }
    let suffix = continue_direct(&mut source, &mut jobs)?;
    let mut trials = Vec::new();
    for (i, range) in ranges.into_iter().enumerate() {
        let changes = jobs.get(range).ok_or("handoff range")?;
        let episode = |r: &Report| r.episodes().get(i).copied().ok_or("short reference");
        let d = episode(direct)?;
        let f = episode(full)?;
        for (k, expected) in [d, episode(once)?].into_iter().enumerate() {
            let (actual, ok) = changes
                .get(k)
                .map_or((f.steps, f.end == End::Truncated), |j| {
                    (j.length, j.survives)
                });
            if actual != expected.steps || ok != (expected.end == End::Truncated) {
                return Err("handoff mismatch".into());
            }
        }
        let critical = interventions(changes, d.steps, f.steps, *lost.get(i).ok_or("start")?)?;
        let chain = changes
            .iter()
            .map(|j| (j.time, j.length, u8::from(j.survives)))
            .collect::<Vec<_>>();
        trials.push(json!([chain, critical]));
    }
    let count = paths.iter().map(Vec::len).sum::<usize>();
    let result = json!({"seed":seed,"test":test,"trials":trials,"replayed":count,"edges":edges,"leaves":leaves,"suffix":suffix,"angles":4*lost_count});
    println!("\nHANDOFF {result}");
    Ok(())
}
