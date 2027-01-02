//! Intervene on action order, then vary only the rule for exact ties.
//! The frozen design is in crates/bench/compare/representation/auxiliary/order.

use super::*;
use arbolearn::{
    rl::{evaluate_batch_with, planning::PlanError},
    root::{masked_argmax, preferred_maxima},
    utility::Backup,
};

#[path = "order/fixed.rs"]
mod fixed;
#[path = "order/score.rs"]
mod score;
use score::Audit;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Base,
    Root,
    Inside,
    Both,
    Shuffle,
    First,
    Last,
    Random,
    ShiftFirst,
    ShiftLast,
    ShiftKeep,
    ShiftRandom,
    ShuffleShift,
}

const ARMS: [Arm; 13] = [
    Arm::Base,
    Arm::Root,
    Arm::Inside,
    Arm::Both,
    Arm::Shuffle,
    Arm::First,
    Arm::Last,
    Arm::Random,
    Arm::ShiftFirst,
    Arm::ShiftLast,
    Arm::ShiftKeep,
    Arm::ShiftRandom,
    Arm::ShuffleShift,
];

impl Arm {
    fn reverse_inside(self) -> bool {
        matches!(self, Self::Inside | Self::Both)
    }

    fn observation(self, task: Task, frame: Frame, seed: u64) -> Discrete<State, usize> {
        let mut obs = task.menu(State::start(frame));
        let mut rng = Rng::new(seed);
        obs.state.ticket = rng.next_u64();
        match self {
            Self::Both | Self::Root => obs.actions.reverse(),
            Self::Shuffle | Self::ShuffleShift => {
                rng.shuffle(&mut obs.actions);
                obs.state.shuffle = Some(rng.next_u64());
            }
            _ => {}
        }
        obs
    }
}

impl Task {
    fn boundary(self, f: Frame, truncated: bool) -> &'static str {
        if truncated {
            return "limit";
        }
        let [x, y] = f.position;
        match self {
            // The monitor uses the last public observation. It cannot
            // resolve every terminal at a rounded physical threshold.
            Self::Cart => match (x.abs() > 2.4, y.abs() > 12.0_f64.to_radians()) {
                (true, true) => "both",
                (true, false) => "rail",
                (false, true) => "tilt",
                (false, false) => "unknown",
            },
            Self::Pendulum => "unknown",
        }
    }
}

impl<E: Control> Block<E> {
    fn ordered(&self, arm: Arm, visits: u32, tail: Tail, n: usize, lanes: usize) -> Result<Value> {
        let task = self.task;
        let mut planner = Mode::Base.planner(task, tail, visits, arm.reverse_inside())?;
        let mut streams = Rng::new(self.seed + 3);
        let mut end = vec!["missing"; n];
        let mut audit = Audit::default();
        let report = evaluate_batch_with(
            || {
                let mut steps = Rng::new(streams.next_u64());
                self.env
                    .clone()
                    .map_observation(move |f| arm.observation(task, f, steps.next_u64()))
            },
            &mut planner
                .recurrent()
                .with_horizon(teacher::horizon())
                .with_review(|obs, tree, proposal| {
                    let outcome = tree.outcome();
                    if outcome.played_action() != Some(proposal.action) {
                        return Err(PlanError::Model);
                    }
                    audit
                        .read(arm, &obs.state, outcome, tail, visits)
                        .map_err(|e| {
                            eprintln!("{task:?} {arm:?} at {visits}: {e}");
                            PlanError::Model
                        })
                }),
            self.seed + 1,
            n,
            task.limit(),
            lanes,
            |i, _, episode, row| {
                if let Some(dest) = end.get_mut(i) {
                    *dest = task.boundary(
                        row.next.observation.state.frame,
                        episode.end == arbolearn::rl::End::Truncated,
                    );
                }
            },
        )?;
        if end.contains(&"missing") {
            return Err("missing episode boundary".into());
        }
        let calls = planner.evaluator.counts();
        if audit.roots != calls.initial_rows || audit.residual > 1e-9 {
            return Err("root count or prediction mismatch".into());
        }
        Ok(
            json!({"arm":format!("{arm:?}"),"audit":audit.report(),"end":end,
          "work":teacher::work(calls),"score":super::score(&report)}),
        )
    }

    pub(crate) fn order(&self) -> Result<Value> {
        let task = self.task;
        let calibration = task.collect(self.env.clone(), self.seed, CALIBRATE)?;
        let mean = calibration.iter().map(|t| t.next.reward).sum::<f64>() / CALIBRATE as f64;
        let tail = Tail::new(mean);
        let diagnostic = task.collect(self.env.clone(), self.seed + 2, DIAGNOSTIC)?;
        let mut budgets = Vec::new();
        for visits in [32, 128] {
            let fixed = fixed::compare(task, &diagnostic, visits, tail)?;
            let mut fits = Vec::new();
            for arm in ARMS {
                fits.push(self.ordered(arm, visits, tail, STARTS, BATCH)?);
            }
            budgets.push(json!({"budget":visits,"fixed":fixed,"arms":fits}));
        }
        Ok(json!({"task":format!("{task:?}"),"seed":self.seed,
          "calibration":calibration.len(),"mean":mean,"diagnostic":diagnostic.len(),
          "budgets":budgets}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stochastic_arms_are_independent_of_other_lanes() -> Result<()> {
        let block = Block {
            task: Task::Cart,
            env: cart(),
            seed: 193,
        };
        for arm in [Arm::Random, Arm::Shuffle, Arm::ShuffleShift] {
            let play = |lanes| block.ordered(arm, 8, Tail::new(1.), 3, lanes);
            let serial = play(1)?;
            let parallel = play(3)?;
            for k in ["score", "audit", "end"] {
                assert_eq!(serial.get(k), parallel.get(k));
            }
        }
        Ok(())
    }

    #[test]
    fn keeping_the_recommendation_reproduces_the_reference() -> Result<()> {
        let run = Block {
            task: Task::Cart,
            env: cart(),
            seed: 271,
        };
        let tail = Tail::new(1.);
        let observed = run.ordered(Arm::Base, 8, tail, STARTS, BATCH)?;
        let reference = run.execute(Mode::Base, tail, 8, false, run.seed + 1)?;
        for key in ["score", "work"] {
            assert_eq!(reference.get(key), observed.get(key));
        }
        Ok(())
    }
}
