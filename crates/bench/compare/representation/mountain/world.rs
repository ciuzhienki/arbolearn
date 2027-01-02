//! Learn position changes from unlabeled transitions and rank three short action sequences.
use arbolearn::{learning::linear::Linear, rl::Env, rng::Rng};
use arbolearn_envs::MountainCar;

mod task;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const H: usize = 8;
const ORDER: [usize; 3] = [1, 0, 2]; // Prefer coasting on exact ties.

#[derive(Clone, Copy)]
struct Frame {
    x: f64,
    lag: f64,
}

impl Frame {
    fn features(self, action: usize) -> [f64; 6] {
        let x = self.x;
        [1., x, x * x, x * x * x, self.lag, action as f64 - 1.]
    }
}

struct Row {
    before: Frame,
    action: usize,
    delta: f64,
}

fn collect(
    seed: u64,
    hold: usize,
    mut inspect: impl FnMut(Frame, &MountainCar, &Rng) -> Result<()>,
) -> Result<Vec<Row>> {
    let mut env = MountainCar::default();
    let mut rng = Rng::new(seed);
    let mut actions = Rng::new(seed + 1_000_000);
    let [x, _] = env.reset(&mut rng)?.state;
    let mut before = Frame {
        x: f64::from(x),
        lag: 0.,
    };
    let mut rows = Vec::new();
    let mut action = 1;
    for t in 0..MountainCar::LIMIT {
        if t.is_multiple_of(hold) {
            action = actions.index(3).ok_or("empty menu")?;
        }
        if t.is_multiple_of(H) {
            inspect(before, &env, &rng)?;
        }
        let step = env.step(&action, &mut rng)?;
        let [x, _] = step.observation.state;
        let x = f64::from(x);
        let delta = x - before.x;
        rows.push(Row {
            before,
            action,
            delta,
        });
        before = Frame { x, lag: delta };
        if step.end.done() {
            break;
        }
    }
    Ok(rows)
}

enum Model {
    Mean([f64; 3]),
    Inertia([f64; 3]),
    Ridge(Linear<6, 1>),
}

impl Model {
    fn delta(&self, frame: Frame, action: usize) -> Result<f64> {
        Ok(match self {
            Self::Mean(values) => *values.get(action).ok_or("unknown action")?,
            Self::Inertia(values) => frame.lag + values.get(action).ok_or("unknown action")?,
            Self::Ridge(model) => {
                let [d] = model.predict(frame.features(action));
                d
            }
        })
    }

    fn choose(
        &self,
        start: Frame,
        duration: usize,
        score: fn(f64) -> f64,
    ) -> Result<(usize, [f64; 3])> {
        let mut ends = [0.; 3];
        let mut choice = 0;
        let mut best = f64::NEG_INFINITY;
        for (i, (out, action)) in ends.iter_mut().zip(ORDER).enumerate() {
            let mut frame = start;
            for _ in 0..duration {
                let lag = self.delta(frame, action)?;
                frame = Frame {
                    x: frame.x + lag,
                    lag,
                };
            }
            *out = frame.x;
            let value = score(frame.x - start.x);
            if !value.is_finite() {
                return Err("nonfinite forecast".into());
            }
            if value > best {
                best = value;
                choice = i;
            }
        }
        Ok((choice, ends))
    }
}

fn fit(rows: &[Row]) -> Result<Vec<(&'static str, Model)>> {
    use Model::{Inertia, Mean, Ridge};
    let ridge = |history: bool, action: bool| {
        let samples = rows.iter().map(|r| {
            let [b, x, x2, x3, d, a] = r.before.features(r.action);
            let lag = if history { d } else { 0. };
            let u = if action { a } else { 0. };
            ([b, x, x2, x3, lag, u], [r.delta])
        });
        Linear::fit(samples, 1e-6)
    };
    let mut means = [0.; 3];
    let mut impulses = [0.; 3];
    for (a, (mean, impulse)) in means.iter_mut().zip(&mut impulses).enumerate() {
        let mut n = 0;
        for r in rows.iter().filter(|r| r.action == a) {
            *mean += r.delta;
            *impulse += r.delta - r.before.lag;
            n += 1;
        }
        if n == 0 {
            return Err("missing action".into());
        }
        *mean /= f64::from(n);
        *impulse /= f64::from(n);
    }
    let mean = rows.iter().map(|r| r.delta).sum::<f64>() / rows.len() as f64;
    Ok(vec![
        ("mean", Mean([mean; 3])),
        ("action_mean", Mean(means)),
        ("persist", Mean([0.; 3])),
        ("lag", Inertia([0.; 3])),
        ("lag_impulse", Inertia(impulses)),
        ("single", Ridge(ridge(false, true)?)),
        ("no_action", Ridge(ridge(true, false)?)),
        ("full", Ridge(ridge(true, true)?)),
    ])
}

fn fitted<'a>(models: &'a [(&str, Model)], name: &str) -> Result<&'a Model> {
    models
        .iter()
        .find_map(|(key, model)| (*key == name).then_some(model))
        .ok_or_else(|| "missing fit".into())
}

#[derive(Default)]
struct Score {
    squared: f64,
    wall_squared: f64,
    endpoints: f64,
    regret: f64,
    all_regret: f64,
}

fn panel(block: u64, hold: usize, rows: &[Row], models: &[(&str, Model)]) -> Result<()> {
    let lo = rows
        .iter()
        .map(|r| r.before.x)
        .fold(f64::INFINITY, f64::min);
    let hi = rows
        .iter()
        .map(|r| r.before.x)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut scores = models.iter().map(|_| Score::default()).collect::<Vec<_>>();
    let (mut test, mut outside, mut exits, mut wall) = (0, 0, 0, 0);
    let (mut starts, mut all, mut early, mut cost) = (0, 0, 0, 0);
    let mut oracle = 0.;
    for i in 0..16 {
        let mut windows = Vec::new();
        let seed = 31_000_100 + 1000 * block + i;
        let episode = collect(seed, hold, |frame, env, rng| {
            // Choose before inspecting any future. Clones are used only for evaluation.
            let predictions = models
                .iter()
                .map(|(_, m)| m.choose(frame, H, |dx| -dx.abs()))
                .collect::<Result<Vec<_>>>()?;
            let mut truth = [0.; 3];
            for (out, action) in truth.iter_mut().zip(ORDER) {
                let (mut branch, mut draws) = (env.clone(), rng.clone());
                for t in 1..=H {
                    let step = branch.step(&action, &mut draws)?;
                    let [x, _] = step.observation.state;
                    *out = f64::from(x);
                    cost += 1;
                    if step.end.done() {
                        early += usize::from(t < H);
                        break;
                    }
                }
            }
            windows.push((frame.x, predictions, truth));
            Ok(())
        })?;
        exits += usize::from(episode.len() < MountainCar::LIMIT);
        test += episode.len();
        for r in &episode {
            let x = r.before.x;
            let contact = [x, x + r.delta].contains(&f64::from(-1.2_f32));
            wall += usize::from(contact);
            outside += usize::from(!(lo..=hi).contains(&x));
            for ((_, model), score) in models.iter().zip(&mut scores) {
                let error = (model.delta(r.before, r.action)? - r.delta).powi(2);
                score.squared += error;
                if contact {
                    score.wall_squared += error;
                }
            }
        }
        all += windows.len();
        starts += episode.len() / H;
        for (k, (x, predictions, truth)) in windows.into_iter().enumerate() {
            let complete = k < episode.len() / H;
            let errors = truth.map(|end| (end - x).abs());
            let best = errors.into_iter().fold(f64::INFINITY, f64::min);
            if complete {
                oracle += best;
            }
            for ((choice, ends), score) in predictions.into_iter().zip(&mut scores) {
                let regret = errors.get(choice).ok_or("missing option")? - best;
                score.all_regret += regret;
                if complete {
                    score.regret += regret;
                    for (y, z) in ends.into_iter().zip(truth) {
                        score.endpoints += (y - z).powi(2);
                    }
                }
            }
        }
    }
    if starts == 0 {
        return Err("no complete windows".into());
    }
    for ((name, _), s) in models.iter().zip(scores) {
        println!(
            "{block},{hold},{name},{},{test},{outside},{starts},{exits},{all},{early},{cost},{},{},{},{},{},{wall},{}",
            rows.len(),
            s.squared / test as f64,
            s.endpoints / (3 * starts) as f64,
            oracle / starts as f64,
            s.regret / starts as f64,
            s.all_regret / all as f64,
            s.wall_squared
        );
    }
    Ok(())
}

fn training(block: u64) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    for i in 0..16 {
        rows.extend(collect(31_000_000 + 1000 * block + i, 1, |_, _, _| Ok(()))?);
    }
    Ok(rows)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    match (args.next().as_deref(), args.next()) {
        (Some("--return"), None) => return task::run(),
        (Some("--replan"), None) => return task::replan::run(),
        (Some("--timeouts"), None) => return task::replan::timeouts(),
        (None, None) => {}
        _ => return Err("usage: mountain_world [--return|--replan|--timeouts]".into()),
    }
    println!(
        "block,hold,method,train,test,outside,starts,exits,all_starts,early_branches,diagnostic_steps,mse,endpoint_mse,oracle,regret,all_regret,wall,wall_sse"
    );
    for block in 0..8 {
        let rows = training(block)?;
        let models = fit(&rows)?;
        for hold in [1, H] {
            panel(block, hold, &rows, &models)?;
        }
    }
    Ok(())
}

#[test]
fn same_position_and_action_can_move_in_opposite_directions() -> Result<()> {
    let rows = training(0)?;
    let models = fit(&rows)?;
    let model = fitted(&models, "full")?;
    let a = collect(31_000_103, 1, |_, _, _| Ok(()))?;
    let b = collect(31_000_107, 1, |_, _, _| Ok(()))?;
    let left = a.get(11).ok_or("short first path")?;
    let right = b.get(146).ok_or("short second path")?;
    assert_eq!((left.before.x, left.action), (right.before.x, right.action));
    assert!(left.delta > 0. && right.delta < 0.);
    assert!(model.delta(left.before, left.action)? > 0.);
    assert!(model.delta(right.before, right.action)? < 0.);
    Ok(())
}

#[test]
fn displacement_can_point_outward_after_the_wall_stops_the_car() -> Result<()> {
    let models = fit(&training(4)?)?;
    let model = fitted(&models, "full")?;
    let rows = collect(31_004_106, H, |_, _, _| Ok(()))?;
    let r = rows.get(171).ok_or("short path")?;
    assert_eq!(r.before.x, f64::from(-1.2_f32));
    assert!(r.before.lag < 0. && r.delta > 0.);
    assert!(model.delta(r.before, r.action)? < 0.);
    Ok(())
}
