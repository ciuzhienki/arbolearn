//! Frozen design in `docs/performance/budget/switch.md`. Compare committing to a complete policy at reset with choosing between the same two policies at each remaining horizon.

use super::{CAP, GAMMA, Mdp, Policy, READS, Result, STEPS, TASKS, Task, freeze, tasks::SAMPLES};
use arbolearn::{
    rl::{control::ValuePolicy, mdp::Lookahead},
    root::Rule,
};

#[path = "switch/checks.rs"]
mod checks;
#[path = "switch/guard.rs"]
mod guard;
#[path = "switch/report.rs"]
mod report;
#[path = "switch/tails.rs"]
mod tails;

type Pair<'a> = [&'a Policy; 2];
type Layers = Vec<ValuePolicy<Lookahead>>;
const TOL: f64 = 1e-9;

struct Tables {
    short: Layers,
    long: Layers,
}

#[derive(Default)]
struct Work {
    sweeps: [usize; 2],
    rows: usize,
    terms: usize,
    values: usize,
    comparisons: usize,
    flags: usize,
}

impl Tables {
    fn new(model: &Mdp, [short, long]: Pair<'_>, steps: usize) -> Result<Self> {
        // Each layer contains the vector *before* taking another action. Include layer zero.
        let layers = steps.checked_add(1).ok_or("invalid horizon")?;
        let fixed = |policy: &Policy| {
            model
                .policy_union(&[policy])?
                .countdown(GAMMA, layers, Rule::GREEDY, None)
        };
        Ok(Self {
            short: fixed(short)?,
            long: fixed(long)?,
        })
    }

    fn at(&self, h: usize) -> Result<[&[f64]; 2]> {
        Ok([
            self.short
                .get(h)
                .ok_or("short horizon")?
                .source
                .continuation(),
            self.long
                .get(h)
                .ok_or("long horizon")?
                .source
                .continuation(),
        ])
    }

    fn envelope(&self, h: usize) -> Result<Vec<f64>> {
        let [a, b] = self.at(h)?;
        Ok(a.iter().zip(b).map(|(&x, &y)| x.max(y)).collect())
    }

    fn work(&self, model: &Mdp, policies: Pair<'_>) -> Result<Work> {
        let mut work = Work::default();
        let tables = [&self.short, &self.long];
        for ((table, policy), sweeps) in tables.into_iter().zip(policies).zip(&mut work.sweeps) {
            work.values += table.len() * model.states();
            // Countdown retains later vectors even after an exact fixed point stops backups.
            let mut previous = None;
            for layer in table {
                let values = layer.source.continuation();
                if let Some(earlier) = previous {
                    *sweeps += 1;
                    if earlier == values {
                        break;
                    }
                }
                previous = Some(values);
            }
            for (s, &action) in policy.iter().enumerate() {
                if let Some(a) = action {
                    work.rows += *sweeps;
                    work.terms += *sweeps * model.outcomes(s, a).ok_or("missing branch")?.len();
                }
            }
        }
        Ok(work)
    }
}

struct Choice {
    reset: [f64; 2],
    long: bool,
    // One byte per state and remaining horizon. Pop from the end to deploy.
    layers: Vec<Vec<u8>>,
    work: Work,
}

impl Choice {
    fn from_tables(
        model: &Mdp,
        [short, long]: Pair<'_>,
        tables: &Tables,
        steps: usize,
    ) -> Result<Self> {
        let mut work = tables.work(model, [short, long])?;
        let start = model.start();
        let [a, b] = tables.at(steps)?;
        let reset = [
            *a.get(start).ok_or("missing start")?,
            *b.get(start).ok_or("missing start")?,
        ];
        let mut layers = Vec::with_capacity(steps);
        for h in 1..=steps {
            let [a, b] = tables.at(h)?;
            let mut flags = Vec::with_capacity(model.states());
            for ((x, y), (&left, &right)) in short.iter().zip(long).zip(a.iter().zip(b)) {
                let different = x != y;
                work.comparisons += usize::from(different);
                flags.push(u8::from(different && right > left));
            }
            work.flags += flags.len();
            layers.push(flags);
        }
        let [left, right] = reset;
        Ok(Self {
            reset,
            long: right > left,
            layers,
            work,
        })
    }

    // Score the frozen action of D in each state. The next layer is never used to select it.
    fn score(&self, model: &Mdp, policies: Pair<'_>, check: Option<&Tables>) -> Result<f64> {
        let mut values = vec![0.; model.states()];
        let mut update = values.clone();
        for (layer, flags) in self.layers.iter().enumerate() {
            for (s, (value, &flag)) in update.iter_mut().zip(flags).enumerate() {
                *value = match action(policies, flag, s)? {
                    Some(a) => model.action_value(s, a, GAMMA, &values)?,
                    None => 0.,
                };
            }
            if let Some(tables) = check {
                let [left, right] = tables.at(layer + 1)?;
                for ((v, &a), &b) in update.iter().zip(left).zip(right) {
                    assert!(v + TOL >= a.max(b));
                }
            }
            std::mem::swap(&mut values, &mut update);
        }
        Ok(*values.get(model.start()).ok_or("missing start")?)
    }
}

fn action([short, long]: Pair<'_>, flag: u8, state: usize) -> Result<Option<usize>> {
    let policy = if flag == 0 { short } else { long };
    Ok(*policy.get(state).ok_or("missing action")?)
}

// This function has no access to true returns. Validate both horizon conventions and the same-model induction after all action flags and the reset choice have been frozen.
fn prepare(model: &Mdp, policies: Pair<'_>, steps: usize) -> Result<(Choice, f64, Tables)> {
    let tables = Tables::new(model, policies, steps)?;
    let choice = Choice::from_tables(model, policies, &tables, steps)?;
    for (expected, policy) in choice.reset.into_iter().zip(policies) {
        let values = model.evaluate_policy(policy, GAMMA, steps)?;
        assert_eq!(Some(&expected), values.get(model.start()));
    }
    let value = choice.score(model, policies, Some(&tables))?;
    Ok((choice, value, tables))
}

#[derive(Default)]
struct Trace {
    lookups: f64,
    different: f64,
    gain: f64,
    initial: f64,
    revisit: f64,
    later: f64,
    worst: Option<(f64, usize, usize)>,
}

impl Trace {
    fn loss(&self) -> f64 {
        self.initial + self.revisit + self.later
    }

    fn add(&mut self, effect: f64, start: usize, s: usize, h: usize, steps: usize) {
        if effect >= 0. {
            self.gain += effect;
            return;
        }
        let loss = -effect;
        if h == steps {
            self.initial += loss;
        } else if s == start {
            self.revisit += loss;
        } else {
            self.later += loss;
        }
        if self.worst.is_none_or(|(cost, _, _)| loss > cost) {
            self.worst = Some((loss, s, h));
        }
    }
}

// Offline only. Discounted occupancy prices a change in expected return. Ordinary occupancy prices a real decision, including revisits and steps past the effective discount horizon.
fn trace(model: &Mdp, policies: Pair<'_>, d: &Choice, truth: &Tables) -> Result<Trace> {
    let mut result = Trace::default();
    let mut mass = vec![[0., 0.]; model.states()];
    let mut next = mass.clone();
    *mass.get_mut(model.start()).ok_or("missing start")? = [1., 1.];
    let steps = d.layers.len();
    let mut envelope = truth.envelope(steps)?;
    for (layer, flags) in d.layers.iter().enumerate().rev() {
        let tail = truth.envelope(layer)?;
        next.fill([0., 0.]);
        for (s, ((&flag, &[visits, weight]), &reference)) in
            flags.iter().zip(&mass).zip(&envelope).enumerate()
        {
            if visits == 0. {
                continue;
            }
            let Some(a) = action(policies, flag, s)? else {
                continue;
            };
            result.lookups += visits;
            if a != action(policies, u8::from(d.long), s)?.ok_or("missing committed action")? {
                result.different += visits;
            }
            let q = model.action_value(s, a, GAMMA, &tail)?;
            result.add(weight * (q - reference), model.start(), s, layer + 1, steps);
            for edge in model.outcomes(s, a).ok_or("missing decision")? {
                let [count, value] = next.get_mut(edge.next).ok_or("missing successor")?;
                *count += visits * edge.probability;
                *value += weight * edge.probability * edge.discount * GAMMA;
            }
        }
        std::mem::swap(&mut mass, &mut next);
        envelope = tail;
    }
    Ok(result)
}

struct Fit {
    seed: u64,
    roots: usize,
    recurrent: [usize; 2],
    changed: usize,
    draws: usize,
    work: Work,
    forecast: Option<[f64; 3]>,
    long: bool,
    endpoints: [f64; 2],
    a: f64,
    d: f64,
    s: f64,
    u: f64,
    trace: Trace,
}

impl Fit {
    fn best(&self) -> f64 {
        let [x, y] = self.endpoints;
        x.max(y)
    }

    fn check(&self, task: Task) {
        let best = self.best();
        assert!(self.u + TOL >= self.s && self.s + TOL >= best && self.u + TOL >= self.d);
        assert!(best >= self.a);
        let accounted = self.u - best + (best - self.a) - (self.u - self.d);
        assert!((self.d - self.a - accounted).abs() < TOL);
        assert!((self.d - best - self.trace.gain + self.trace.loss()).abs() < TOL);
        if task == Task::Contracts {
            assert_eq!(self.d, self.a);
            assert_eq!(self.u, best);
            assert_eq!(self.trace.different, 0.);
        }
    }
}

fn run(task: Task, seed: u64, trust: f64) -> Result<Fit> {
    let (trial, held) = task.trial_with_verifier(seed)?;
    let [old, new] = freeze(&trial, trust)?;
    let pair = [&old.policy, &new.policy];
    let changed = old.changes(&new);
    let draws = if task == Task::Contracts {
        held.actions()
    } else {
        old.work.initial_rows * held.actions()
    } * SAMPLES as usize;
    let mut fit = Fit {
        seed,
        roots: old.work.initial_rows,
        recurrent: [old.work.recurrent_rows, new.work.recurrent_rows],
        changed,
        draws,
        work: Work::default(),
        forecast: None,
        long: false,
        endpoints: [0.; 2],
        a: 0.,
        d: 0.,
        s: 0.,
        u: 0.,
        trace: Trace::default(),
    };
    if changed == 0 {
        let values = trial.task.evaluate_policy(&old.policy, GAMMA, STEPS)?;
        let value = *values.get(trial.task.start()).ok_or("missing start")?;
        fit.endpoints = [value; 2];
        fit.a = value;
        fit.d = value;
        fit.s = value;
        fit.u = value;
    } else {
        let (choice, predicted, _) = prepare(&held, pair, STEPS)?;
        let [left, right] = choice.reset;
        fit.forecast = Some([left, right, predicted]);
        fit.long = choice.long;
        let (oracle, switched, truth) = prepare(&trial.task, pair, STEPS)?;
        fit.endpoints = oracle.reset;
        let [x, y] = fit.endpoints;
        fit.a = if choice.long { y } else { x };
        fit.d = choice.score(&trial.task, pair, None)?;
        fit.s = switched;
        let union = trial.task.policy_union(&pair)?;
        let solution = union.value_iteration(GAMMA, 0., STEPS)?;
        fit.u = *solution.values.get(union.start()).ok_or("missing start")?;
        fit.trace = trace(&trial.task, pair, &choice, &truth)?;
        fit.work = choice.work;
    }
    fit.check(task);
    Ok(fit)
}

#[test]
#[ignore = "two predeclared panels of 256 fresh fits on each of three tasks"]
fn switch_budget_fresh() -> Result<()> {
    report::headers();
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for (panel, start) in [("8950", 8_950_000), ("8951", 8_951_000)] {
            let mut rows = Vec::new();
            for seed in start..start + 256 {
                let row = run(task, seed, trust)
                    .map_err(|e| format!("panel {panel}, task {task:?}, seed {seed}: {e}"))?;
                report::record(panel, task, &row);
                rows.push(row);
            }
            report::summary(panel, task, &rows);
        }
    }
    Ok(())
}
