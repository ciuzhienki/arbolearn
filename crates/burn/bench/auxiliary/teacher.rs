//! Only this stage sees the full public observation in every view.

use super::*;
use arbolearn::rl::{
    Step,
    planning::{Deterministic, InferenceCounts, Measured, Model, Planner},
};
use arbolearn::search::Noise;
use std::num::NonZeroU32;

const VISITS: u32 = 128;
pub(super) const GAMMA: f64 = 0.97;
pub(super) const DEPTH: u32 = 16;
type Teacher<M> = Planner<Measured<M>, usize>;

pub(super) fn horizon() -> NonZeroU32 {
    NonZeroU32::new(DEPTH).unwrap_or(NonZeroU32::MIN)
}

impl Task {
    pub(super) fn predict(self, f: &Frame, action: usize) -> Result<Step<Discrete<Frame, usize>>> {
        let [x, y] = f.position;
        let [v, w] = f.velocity;
        let mut previous = Some(f.position);
        let step = match self {
            Task::Cart => CartPole::simulate([x, v, y, w], action)?
                .map_observation(|s| pole(&mut previous, s.map(|z| z as f32))),
            Task::Pendulum => Pendulum::predict([x as f32, y as f32, v as f32], torque(&action))?
                .map_observation(|s| pendulum(&mut previous, s)),
        };
        let done = step.end.done();
        Ok(step.map_observation(|s| {
            if done {
                Discrete::new(s, [])
            } else {
                self.menu(s)
            }
        }))
    }

    pub(super) fn teacher(self) -> Result<Teacher<impl Model<Frame, usize, Utility = f64>>> {
        let simulate = move |s: &Frame, a| self.predict(s, a);
        let model = Deterministic::new(GAMMA, simulate, |_| 0.)?;
        let mut planner = Planner::new(Measured::new(model), VISITS);
        planner.spec.noise = Noise::Zero;
        Ok(planner)
    }

    pub(super) fn targets(self, rows: &[Row], seed: u64, reverse: bool) -> Result<Targets> {
        let mut teacher = self.teacher()?;
        let mut rng = Rng::new(seed);
        let mut actions = Vec::with_capacity(rows.len());
        let mut evidence = paths::Evidence::default();
        for chunk in rows.chunks(BATCH) {
            let states: Vec<_> = chunk
                .iter()
                .map(|row| {
                    let mut obs = self.menu(row.observation);
                    if reverse {
                        obs.actions.reverse();
                    }
                    obs
                })
                .collect();
            let outcomes = teacher
                .recurrent()
                .with_horizon(horizon())
                .inspect(states.iter().map(|obs| (rng.next_u64(), obs)), |_, root| {
                    evidence.observe(root, horizon().get())
                })?;
            for action in outcomes {
                actions.push(action?);
            }
        }
        let counts = teacher.evaluator.counts();
        if counts.initial_rows != rows.len() || actions.len() != rows.len() {
            return Err("teacher dropped a row".into());
        }
        let histogram = (0..self.width())
            .map(|a| actions.iter().filter(|&&x| x == a).count())
            .collect::<Vec<_>>();
        let summary =
            json!({"counts":work(counts), "paths":evidence.report(rows.len()),"actions":histogram});
        Ok(Targets { actions, summary })
    }
}

pub(super) fn work(c: InferenceCounts) -> Value {
    json!({"roots":c.initial_rows,"initial_batches":c.initial_batches,
        "transitions":c.recurrent_rows,"recurrent_batches":c.recurrent_batches})
}

pub(super) struct Targets {
    pub(super) actions: Vec<usize>,
    pub(super) summary: Value,
}

pub(super) struct Labels {
    pub(super) train: Vec<usize>,
    pub(super) diagnostic: Vec<usize>,
    pub(super) summary: Value,
}

impl<E: Control> Block<E> {
    pub(super) fn labels(&self, training: &[Row], check: &[Row]) -> Result<Labels> {
        let train = self.task.targets(training, self.seed + 4, false)?;
        let diagnostic = self.task.targets(check, self.seed + 5, false)?;
        let reversed = self.task.targets(check, self.seed + 5, true)?;
        let switches = diagnostic
            .actions
            .iter()
            .zip(&reversed.actions)
            .filter(|(a, b)| a != b)
            .count();
        let summary = json!({"train":train.summary,"diagnostic":diagnostic.summary,
            "reversed":reversed.summary,"switches":switches});
        Ok(Labels {
            train: train.actions,
            diagnostic: diagnostic.actions,
            summary,
        })
    }

    pub(super) fn reference(&self, seed: u64) -> Result<Value> {
        let task = self.task;
        let mut teacher = task.teacher()?;
        let report = evaluate_batch(
            || self.env.clone().map_observation(move |s| task.menu(s)),
            &mut teacher.recurrent().with_horizon(horizon()),
            seed,
            STARTS,
            task.limit(),
            BATCH,
        )?;
        Ok(json!({"work":work(teacher.evaluator.counts()),"score":score(&report)}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_action_influences_motion_at_different_times() -> Result<()> {
        let zero = pole(&mut None, [0.; 4]);
        let left = Task::Cart.predict(&zero, 0)?.observation.state;
        let right = Task::Cart.predict(&zero, 1)?.observation.state;
        assert_eq!(left.position, right.position);
        assert_ne!(left.velocity, right.velocity);
        assert_ne!(
            Task::Cart.predict(&left, 0)?.observation.state.position,
            Task::Cart.predict(&right, 0)?.observation.state.position
        );
        let upright = pendulum(&mut None, [1., 0., 0.]);
        assert_ne!(
            Task::Pendulum
                .predict(&upright, 0)?
                .observation
                .state
                .position,
            Task::Pendulum
                .predict(&upright, 2)?
                .observation
                .state
                .position
        );
        Ok(())
    }

    fn number(summary: &Value, key: &str) -> Result<f64> {
        Ok(summary
            .get("paths")
            .and_then(|v| v.get(key))
            .and_then(Value::as_f64)
            .ok_or("missing evidence")?)
    }

    #[test]
    fn root_values_reconstruct_from_all_levels_with_zero_bootstrap() -> Result<()> {
        let cart = Task::Cart.collect(cart(), 111, 35)?;
        let t = Task::Cart.targets(&cart, 112, false)?;
        assert_eq!(t.actions.len(), 35);
        assert!(number(&t.summary, "unit_residual")? < 1e-10);
        let swing = Task::Pendulum.collect(swing(), 121, 35)?;
        let t = Task::Pendulum.targets(&swing, 122, false)?;
        assert_eq!(t.actions.len(), 35);
        assert!(number(&t.summary, "reward_residual")? < 1e-10);
        assert!(number(&t.summary, "unit_residual")? > 1.);
        assert!(number(&t.summary, "shift_residual")? < 1e-10);
        Ok(())
    }

    #[test]
    fn changing_the_collected_action_and_result_does_not_change_its_label() -> Result<()> {
        let mut rows = Task::Cart.collect(cart(), 100, 5)?;
        let first = Task::Cart.targets(&rows, 1001, false)?;
        for row in &mut rows {
            row.action = 1 - row.action;
            row.next.reward = 999.;
            row.next.observation = pole(&mut None, [0.; 4]);
        }
        let second = Task::Cart.targets(&rows, 1001, false)?;
        assert_eq!(first.actions, second.actions);
        assert_eq!(first.summary, second.summary);
        Ok(())
    }
}
