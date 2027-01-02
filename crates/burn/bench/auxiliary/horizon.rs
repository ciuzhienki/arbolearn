//! Hold evidence fixed before allowing changed leaf values or rewards
//! to affect allocation. See the horizon protocol for the paired tests.

use super::*;
use arbolearn::{
    model::ModelOutcome,
    rl::planning::{
        Deterministic, Measured, Model, Planner, Play, PotentialModel, RolloutPlan, Target,
    },
    root::Rule,
    search::Noise,
};
use teacher::{DEPTH, GAMMA};

#[path = "frontier.rs"]
mod frontier;
#[path = "order.rs"]
mod order;

const VISITS: [u32; 3] = [8, 32, 128];
const CALIBRATE: usize = 1024;
const H: usize = DEPTH as usize;

#[derive(Clone, Copy)]
struct State {
    frame: Frame,
    remaining: u32,
    ticket: u64,
    shuffle: Option<u64>,
}

impl State {
    fn start(frame: Frame) -> Self {
        Self {
            frame,
            remaining: DEPTH,
            ticket: 0,
            shuffle: None,
        }
    }
}

#[derive(Clone, Copy)]
struct Tail([f64; 2 * H + 1]);

impl Tail {
    fn new(mean: f64) -> Self {
        let mut table = [0.; 2 * H + 1];
        let mut value = 0.;
        for next in table.iter_mut().skip(1) {
            value = mean + GAMMA * value;
            *next = value;
        }
        Self(table)
    }

    fn at(&self, h: u32) -> f64 {
        // Let model validation reject an out-of-range horizon.
        self.0.get(h as usize).copied().unwrap_or(f64::NAN)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Base,
    Plus,
    Fill,
    Centered,
}

impl Mode {
    fn planner(
        self,
        task: Task,
        tail: Tail,
        budget: u32,
        reverse_interior: bool,
    ) -> Result<Planner<Measured<impl Model<State, usize, Utility = f64>>, usize>> {
        let step = move |state: &State, action| -> Result<_> {
            let remaining = state.remaining.checked_sub(1).ok_or("past horizon")?;
            let mut result = task.predict(&state.frame, action)?;
            let shuffle = state.shuffle.map(|key| {
                // Each action gets the same child stream regardless of
                // the order in which the tree visits its siblings.
                let mut rng = Rng::new(key);
                for _ in 0..action {
                    rng.next_u64();
                }
                let mut child = Rng::new(rng.next_u64());
                child.shuffle(&mut result.observation.actions);
                child.next_u64()
            });
            if reverse_interior {
                result.observation.actions.reverse();
            }
            if self == Self::Plus {
                result.reward += 1.;
            }
            Ok(result.map_observation(|d| {
                Discrete::new(
                    State {
                        frame: d.state,
                        remaining,
                        ticket: 0,
                        shuffle,
                    },
                    d.actions,
                )
            }))
        };
        let estimate = move |d: &Discrete<State, usize>| match self {
            Self::Fill | Self::Centered => tail.at(d.state.remaining),
            _ => 0.,
        };
        let model = Deterministic::new(GAMMA, step, estimate)?;
        let potential = move |s: &State| {
            if self == Self::Centered {
                tail.at(s.remaining)
            } else {
                0.
            }
        };
        let centered = PotentialModel::new(model, potential);
        let mut planner = Planner::new(Measured::new(centered), budget);
        planner.spec.noise = Noise::Zero;
        Ok(planner)
    }

    fn record(self, tree: ModelOutcome<'_, usize, f64>, tail: Tail) -> Result<Value> {
        let selected = tree.played_action().ok_or("missing recommendation")?;
        let root = tree.root_node();
        let mut q = Vec::new();
        let mut visits = Vec::new();
        for action in 0..root.edge_count() {
            let edge = root.edge(action).ok_or("missing root action")?;
            q.push(edge.value().ok_or("missing estimate")?);
            visits.push(edge.visits);
        }
        let fixed = if self == Self::Base {
            let mut rows = paths::replay(&tree, DEPTH, |h| tail.at(h))?;
            rows.sort_unstable_by_key(|b| b.action);
            if rows.len() != q.len() || rows.iter().enumerate().any(|(a, b)| b.action != a) {
                return Err("incomplete replay".into());
            }
            let mut length = Vec::new();
            let mut plus = Vec::new();
            let mut fill = Vec::new();
            let mut residual = 0_f64;
            for (row, observed) in rows.iter().zip(&q) {
                let [raw, zero, unit, shifted, centered] = row.value;
                residual = residual.max((raw - observed).abs()).max(zero.abs());
                length.push(unit - zero);
                plus.push(shifted);
                fill.push(centered + tail.at(DEPTH));
            }
            Some(json!({
                "length":length,"plus":plus,"fill":fill,"residual":residual,
            }))
        } else {
            None
        };
        Ok(json!({"play":selected,"q":q,"visits":visits,"fixed":fixed}))
    }

    fn inspect(
        self,
        task: Task,
        tail: Tail,
        budget: u32,
        seed: u64,
        states: &[Discrete<State, usize>],
    ) -> Result<Value> {
        let mut planner = self.planner(task, tail, budget, false)?;
        let mut rng = Rng::new(seed);
        let mut readings = Vec::with_capacity(states.len());
        for chunk in states.chunks(BATCH) {
            let input = chunk.iter().map(|s| (rng.next_u64(), s));
            let result = planner
                .recurrent()
                .with_horizon(teacher::horizon())
                .inspect(input, |_, tree| self.record(tree, tail))?;
            for row in result {
                readings.push(row?);
            }
        }
        Ok(json!({"rows":readings,"work":teacher::work(planner.evaluator.counts())}))
    }
}

impl Task {
    fn suffix(self, frame: Frame, rng: &mut Rng) -> Result<Value> {
        let mut actions = [0; H];
        for a in actions.iter_mut().skip(1) {
            *a = rng.index(self.width()).ok_or("empty task")?;
        }
        let mut raw = Vec::new();
        let mut shifted = Vec::new();
        let mut steps = Vec::new();
        for plus in [false, true] {
            let step = |s: &Frame, a: &usize| -> Result<_> {
                let mut t = self.predict(s, *a)?.map_observation(|d| d.state);
                if plus {
                    t.reward += 1.;
                }
                Ok(t)
            };
            let mut plan = RolloutPlan::new(frame, step, H, GAMMA)?;
            for action in 0..self.width() {
                actions[0] = action;
                // The plan also retains the best suffix. Use this trial's
                // value even when a previous first action was better.
                let trial = plan
                    .try_rollout(|i, _| actions.get(i).copied().ok_or("past horizon"))
                    .map_err(|_| "shared suffix failed")?;
                if plus {
                    if steps.get(action) != Some(&trial.steps) {
                        return Err("changed length".into());
                    }
                    shifted.push(trial.value);
                } else {
                    steps.push(trial.steps);
                    raw.push(trial.value);
                }
            }
        }
        Ok(json!({"steps":steps,"q":raw,"plus":shifted}))
    }
}

impl<E: Control> Block<E> {
    fn execute(
        &self,
        mode: Mode,
        tail: Tail,
        budget: u32,
        greedy: bool,
        seed: u64,
    ) -> Result<Value> {
        let task = self.task;
        let mut planner = mode.planner(task, tail, budget, false)?;
        if greedy {
            planner.play = Play::Mode;
            planner.target = Target::Weighted(Rule::Argmax);
        }
        let report = evaluate_batch(
            || {
                self.env
                    .clone()
                    .map_observation(move |f| task.menu(State::start(f)))
            },
            &mut planner.recurrent().with_horizon(teacher::horizon()),
            seed,
            STARTS,
            task.limit(),
            BATCH,
        )?;
        Ok(json!({"score":score(&report),"work":teacher::work(planner.evaluator.counts())}))
    }

    pub(super) fn horizon(&self) -> Result<Value> {
        let task = self.task;
        let s = self.seed;
        let calibration = task.collect(self.env.clone(), s, CALIBRATE)?;
        let mean = calibration.iter().map(|row| row.next.reward).sum::<f64>() / CALIBRATE as f64;
        let tail = Tail::new(mean);
        let check = task.collect(self.env.clone(), s + 1, DIAGNOSTIC)?;
        let states: Vec<_> = check
            .iter()
            .map(|r| task.menu(State::start(r.observation)))
            .collect();
        let mut rng = Rng::new(s + 3);
        let controls = check
            .iter()
            .map(|r| task.suffix(r.observation, &mut rng))
            .collect::<Result<Vec<_>>>()?;
        let mut budgets = Vec::new();
        for budget in VISITS {
            let mut modes = Vec::new();
            for mode in [Mode::Base, Mode::Plus, Mode::Fill, Mode::Centered] {
                let inspection = mode.inspect(task, tail, budget, s + 2, &states)?;
                let deployed = self.execute(mode, tail, budget, false, s + 4)?;
                let greedy = match mode {
                    Mode::Base | Mode::Fill => {
                        Some(self.execute(mode, tail, budget, true, s + 4)?)
                    }
                    _ => None,
                };
                modes.push(json!({"mode":format!("{mode:?}"),"inspection":inspection,
                    "deployed":deployed,"greedy":greedy}));
            }
            budgets.push(json!({"budget":budget,"modes":modes}));
        }
        Ok(json!({"task":format!("{task:?}"),"seed":s,"mean":mean,
            "calibration":calibration.len(),"control":controls,"budgets":budgets}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(row: &Value, key: &str) -> Result<Vec<f64>> {
        row.get(key)
            .and_then(Value::as_array)
            .ok_or("missing array")?
            .iter()
            .map(|item| Ok(item.as_f64().ok_or("missing value")?))
            .collect()
    }

    #[test]
    fn a_timed_root_retains_the_reference_recommendations() -> Result<()> {
        for task in [Task::Cart, Task::Pendulum] {
            let rows = match task {
                Task::Cart => task.collect(cart(), 121, 35)?,
                Task::Pendulum => task.collect(swing(), 121, 35)?,
            };
            let reference = task.targets(&rows, 122, false)?;
            let states: Vec<_> = rows
                .iter()
                .map(|r| task.menu(State::start(r.observation)))
                .collect();
            let report = Mode::Base.inspect(task, Tail::new(-3.2), 128, 122, &states)?;
            let checks = report.get("rows").and_then(Value::as_array).ok_or("rows")?;
            assert_eq!(checks.len(), reference.actions.len());
            assert_eq!(report.get("work"), reference.summary.get("counts"));
            for (row, a) in checks.iter().zip(reference.actions) {
                assert_eq!(row.get("play").and_then(Value::as_u64), Some(a as u64));
            }
        }
        Ok(())
    }

    #[test]
    fn only_a_live_branch_receives_the_remainder() -> Result<()> {
        let tail = Tail::new(-2.5);
        let live = pendulum(&mut None, [1., 0., 0.]);
        let done = pole(&mut None, [2.39, 2., 0., 0.]);
        let cases = [(Task::Cart, done, true), (Task::Pendulum, live, false)];
        for (task, frame, terminal) in cases {
            let states = [task.menu(State::start(frame))];
            let report = Mode::Base.inspect(task, tail, 32, 57, &states)?;
            let row = report.pointer("/rows/0").ok_or("missing root")?;
            let fixed = row.get("fixed").ok_or("missing replay")?;
            let duration = numbers(fixed, "length")?;
            let fill = numbers(fixed, "fill")?;
            let q = numbers(row, "q")?;
            assert_eq!(q.len(), task.width());
            assert_eq!(q.len(), duration.len());
            assert_eq!(q.len(), fill.len());
            for ((value, length), estimate) in q.into_iter().zip(duration).zip(fill) {
                let extra = if terminal {
                    assert_eq!(length, 1.);
                    0.
                } else {
                    assert!(length > 1.);
                    -2.5 * (Tail::new(1.).at(DEPTH) - length)
                };
                assert!((estimate - value - extra).abs() < 1e-10);
            }
        }
        Ok(())
    }

    #[test]
    fn a_common_suffix_uses_each_trial_even_when_its_value_decreases() -> Result<()> {
        let task = Task::Pendulum;
        let start = pendulum(&mut None, [1., 0., 0.]);
        let raw = task.suffix(start, &mut Rng::new(23))?;
        let q = numbers(&raw, "q")?;
        let plus = numbers(&raw, "plus")?;
        assert_eq!(numbers(&raw, "steps")?, vec![16.; 3]);
        let [a, b, c] = q.as_slice() else {
            return Err("missing actions".into());
        };
        assert!(b < a || c < b);
        for (base, changed) in q.into_iter().zip(plus) {
            assert!((changed - base - Tail::new(1.).at(DEPTH)).abs() < 1e-10);
        }
        Ok(())
    }
}
