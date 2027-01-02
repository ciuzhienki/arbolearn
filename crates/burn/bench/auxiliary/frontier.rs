//! Separate allocation, prediction, and repeated visits on fresh model trees.
//! This diagnostic requires deterministic transitions, one expansion
//! per model call, no chance nodes and no retained statistics.

use super::*;
use arbolearn::{
    rl::planning::PlanError,
    root::masked_argmax,
    search::{NodeKind, Transform},
    utility::Backup,
};
use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    Base,
    Fill,
    BaseQ,
    FillQ,
    BaseToFill,
    FillToBase,
    BaseOnce,
    FillOnce,
    TerminalOnce,
    CutoffOnce,
    Short,
    Long,
    RootOrder,
    InsideOrder,
    Even,
}

const ARMS: [Arm; 15] = [
    Arm::Base,
    Arm::Fill,
    Arm::BaseQ,
    Arm::FillQ,
    Arm::BaseToFill,
    Arm::FillToBase,
    Arm::BaseOnce,
    Arm::FillOnce,
    Arm::TerminalOnce,
    Arm::CutoffOnce,
    Arm::Short,
    Arm::Long,
    Arm::RootOrder,
    Arm::InsideOrder,
    Arm::Even,
];

impl Arm {
    fn mode(self) -> Mode {
        match self {
            Self::Fill | Self::FillQ | Self::FillToBase | Self::FillOnce => Mode::Fill,
            _ => Mode::Base,
        }
    }

    fn horizon(self) -> u32 {
        match self {
            Self::Short => DEPTH / 2,
            Self::Long => DEPTH * 2,
            _ => DEPTH,
        }
    }

    fn start(self, task: Task, frame: Frame) -> Discrete<State, usize> {
        let mut obs = task.menu(State {
            remaining: self.horizon(),
            ..State::start(frame)
        });
        if self == Self::RootOrder {
            obs.actions.reverse();
        }
        obs
    }
}

#[derive(Default)]
struct Visits {
    count: u64,
    total: f64,
}

impl Visits {
    fn add(&mut self, n: u64, value: f64) {
        self.count += n;
        self.total += n as f64 * value;
    }
}

#[derive(Default)]
struct Action {
    fresh: Visits,
    terminal: Visits,
    cutoff: Visits,
    other: f64,
}

impl Action {
    fn read(&self, arm: Arm, q: f64, alternate: f64) -> f64 {
        let new = &self.fresh;
        let end = &self.terminal;
        let cap = &self.cutoff;
        match arm {
            Arm::BaseToFill | Arm::FillToBase => alternate,
            Arm::BaseOnce | Arm::FillOnce if end.count + cap.count > 0 => {
                new.total / new.count as f64
            }
            Arm::TerminalOnce if end.count > 0 => {
                (new.total + cap.total) / (new.count + cap.count) as f64
            }
            Arm::CutoffOnce if cap.count > 0 => {
                (new.total + end.total) / (new.count + end.count) as f64
            }
            _ => q,
        }
    }
}

#[derive(Default)]
struct Audit {
    roots: u64,
    fresh: u64,
    terminal: u64,
    cutoff: u64,
    mature: u64,
    incomplete: u64,
    unbalanced: u64,
    changed: u64,
    ties: u64,
    close: u64,
    residual: f64,
}

struct Prefix {
    first: Option<usize>,
    remaining: u32,
    path: Backup<f64>,
}

impl Audit {
    fn read(
        &mut self,
        tree: ModelOutcome<'_, usize, f64>,
        observation: &Discrete<State, usize>,
        arm: Arm,
        tail: Tail,
        budget: u32,
    ) -> Result<usize> {
        let actions = &observation.actions;
        let depth = observation.state.remaining;
        let recommended = tree.played_action().ok_or("missing play")?;
        let filled = arm.mode() == Mode::Fill;
        // The incoming edge schedule changes a leaf by delta, up to a
        // single shift at the root. Closed edges ignore the next delta.
        let delta = |h| if filled { -tail.at(h) } else { tail.at(h) };
        let start = Prefix {
            first: None,
            remaining: depth,
            path: Backup::identity(),
        };
        let mut counts: Vec<_> = actions.iter().map(|_| Action::default()).collect();
        let rows = tree.try_replay_backups(&start, |parent, edge| {
            let first = parent.first.unwrap_or(edge.action);
            let offset = counts.get_mut(first).ok_or("action outside menu")?;
            let remaining = parent.remaining.checked_sub(1).ok_or("past horizon")?;
            let step = edge.backup().ok_or("missing backup")?;
            let path = parent.path.then(step);
            let child = edge.child.ok_or("missing outcome")?;
            let (live, estimate) = match child.kind() {
                NodeKind::Decision(_) => {
                    let width = child.edge_count();
                    let n = edge.visits - 1;
                    if n >= width as u64 {
                        self.mature += 1;
                        self.incomplete += u64::from(child.touched_count() < width);
                    }
                    if arm == Arm::Even {
                        let (lo, hi) = child
                            .edges()
                            .map(|e| e.visits)
                            .fold((u64::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
                        if hi.saturating_sub(lo) > 1 {
                            return Err("interior allocation was not even".into());
                        }
                    }
                    (true, child.evaluation().ok_or("no prediction")?)
                }
                NodeKind::Terminal => {
                    let estimate = child.value().ok_or("no terminal value")?;
                    let repeat = if child.bootstrapped() {
                        if remaining != 0 {
                            return Err("premature bootstrap".into());
                        }
                        &mut offset.cutoff
                    } else {
                        &mut offset.terminal
                    };
                    repeat.add(edge.visits - 1, path.apply(estimate));
                    (child.bootstrapped(), estimate)
                }
                _ => return Err("unexpected node".into()),
            };
            let expected = if filled && live {
                tail.at(remaining)
            } else {
                0.
            };
            self.residual = self.residual.max((estimate - expected).abs());
            offset.fresh.add(1, path.apply(estimate));
            offset.other += path.apply(if !filled && live {
                tail.at(remaining)
            } else {
                0.
            });
            Ok::<_, Box<dyn std::error::Error>>((
                Prefix {
                    first: Some(first),
                    remaining,
                    path,
                },
                [step, step.shaped(delta(parent.remaining), delta(remaining))],
            ))
        })?;
        let mut values = vec![f64::NAN; actions.len()];
        let mut visits = 0;
        let mut low = u64::MAX;
        let mut high = 0;
        let raw = tree.root_node();
        for r in rows {
            let record = counts.get(r.action).ok_or("missing counts")?;
            let n = record.fresh.count + record.terminal.count + record.cutoff.count;
            if n == 0 || r.visits != n {
                return Err("visit accounting".into());
            }
            visits += n;
            low = low.min(n);
            high = high.max(n);
            self.fresh += record.fresh.count;
            self.terminal += record.terminal.count;
            self.cutoff += record.cutoff.count;
            let q = raw
                .edge(r.action)
                .and_then(|e| e.value())
                .ok_or("missing Q")?;
            let [base, changed] = r.value;
            let alternate = changed + delta(depth);
            let extra = record.terminal.total + record.cutoff.total;
            let check = (record.fresh.total + extra) / n as f64;
            let other = (record.other + extra) / n as f64;
            self.residual = self
                .residual
                .max((check - q).abs())
                .max((base - q).abs())
                .max((alternate - other).abs());
            *values.get_mut(r.action).ok_or("action")? = record.read(arm, q, alternate);
        }
        if visits != u64::from(budget) {
            return Err("visit budget".into());
        }
        self.unbalanced += u64::from(low != high);
        self.roots += 1;
        let (winner, best) = masked_argmax(&values, None, None)?;
        let next = values
            .iter()
            .enumerate()
            .filter(|(a, _)| *a != winner)
            .map(|(_, q)| *q)
            .fold(f64::NEG_INFINITY, f64::max);
        self.ties += u64::from(best == next);
        self.close += u64::from(best - next <= 1e-10);
        let action = match arm {
            Arm::Base | Arm::Fill | Arm::Short | Arm::Long | Arm::RootOrder | Arm::InsideOrder => {
                recommended
            }
            _ => winner,
        };
        self.changed += u64::from(action != recommended);
        Ok(action)
    }

    fn report(self, counts: arbolearn::rl::planning::InferenceCounts) -> Result<Value> {
        if self.fresh != counts.recurrent_rows as u64
            || self.roots != counts.initial_rows as u64
            || self.residual > 1e-9
        {
            return Err("model calls or action values disagree".into());
        }
        Ok(
            json!({"work":teacher::work(counts),"terminal":self.terminal,
            "cutoff":self.cutoff,"mature":self.mature,"incomplete":self.incomplete,
            "unbalanced":self.unbalanced,"changed":self.changed,"ties":self.ties,
            "close":self.close,"residual":self.residual}),
        )
    }
}

impl<E: Control> Block<E> {
    fn play(&self, arm: Arm, budget: u32, tail: Tail, n: usize) -> Result<Value> {
        let task = self.task;
        let depth = NonZeroU32::new(arm.horizon()).ok_or("empty horizon")?;
        let mut planner = arm
            .mode()
            .planner(task, tail, budget, arm == Arm::InsideOrder)?;
        if arm == Arm::Even {
            planner.config.transform = Transform::Gumbel;
            planner.config.sigma.c_scale = 0.;
        }
        let mut audit = Audit::default();
        let report = evaluate_batch(
            || {
                self.env
                    .clone()
                    .map_observation(move |f| arm.start(task, f))
            },
            &mut planner
                .recurrent()
                .with_horizon(depth)
                .with_review(|obs, tree, proposal| {
                    if tree.outcome().played_action() != Some(proposal.action) {
                        return Err(PlanError::Model);
                    }
                    audit
                        .read(tree.outcome(), obs, arm, tail, budget)
                        .map_err(|error| {
                            eprintln!("{task:?} {arm:?} at {budget}: {error}");
                            PlanError::Model
                        })
                }),
            self.seed + 1,
            n,
            task.limit(),
            BATCH,
        )?;
        Ok(
            json!({"arm":format!("{arm:?}"),"audit":audit.report(planner.evaluator.counts())?,
        "score":score(&report)}),
        )
    }

    pub(crate) fn frontier(&self) -> Result<Value> {
        let task = self.task;
        let calibration = task.collect(self.env.clone(), self.seed, CALIBRATE)?;
        let mean = calibration.iter().map(|t| t.next.reward).sum::<f64>() / CALIBRATE as f64;
        let tail = Tail::new(mean);
        let mut budgets = Vec::new();
        for budget in [32, 128] {
            let mut fits = Vec::new();
            for arm in ARMS {
                fits.push(self.play(arm, budget, tail, STARTS)?);
            }
            budgets.push(json!({"budget":budget,"arms":fits}));
        }
        Ok(json!({"task":format!("{task:?}"),"seed":self.seed,
            "calibration":calibration.len(),"mean":mean,"budgets":budgets}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_and_cutoff_revisits_are_not_model_predictions() -> Result<()> {
        for (task, frame, limit) in [
            (Task::Cart, pole(&mut None, [2.39, 2., 0., 0.]), DEPTH),
            (Task::Cart, pole(&mut None, [2.39, 2., 0., 0.]), 1),
            (Task::Pendulum, pendulum(&mut None, [0., 1., 0.]), 1),
        ] {
            for arm in [Arm::BaseOnce, Arm::FillOnce] {
                let tail = Tail::new(1.25);
                let mut planner = arm.mode().planner(task, tail, 32, false)?;
                let mut obs = arm.start(task, frame);
                obs.state.remaining = limit;
                let mut audit = Audit::default();
                let report = planner
                    .recurrent()
                    .with_horizon(NonZeroU32::new(limit).ok_or("limit")?)
                    .inspect([(22, &obs)], |o, tree| audit.read(tree, o, arm, tail, 32))?;
                for action in report {
                    assert!(action? < task.width());
                }
                assert_eq!(audit.roots, 1);
                assert_eq!(audit.fresh, task.width() as u64);
                let repeats = match task {
                    Task::Cart => (30, 0),
                    Task::Pendulum => (0, 29),
                };
                assert_eq!((audit.terminal, audit.cutoff), repeats);
                audit.report(planner.evaluator.counts())?;
            }
        }
        Ok(())
    }

    #[test]
    fn the_once_rules_keep_the_first_terminal_or_cutoff() {
        let mut branch = Action::default();
        // Three new predictions, a second terminal visit and two extra
        // visits at a cutoff. The values already include the path prefix.
        for value in [1., 2., 3.] {
            branch.fresh.add(1, value);
        }
        branch.terminal.add(1, 2.);
        branch.cutoff.add(2, 3.);
        let q = 14. / 6.;
        let read = |arm| branch.read(arm, q, 1.);
        assert_eq!(read(Arm::BaseOnce), 2.);
        assert_eq!(read(Arm::TerminalOnce), 12. / 5.);
        assert_eq!(read(Arm::CutoffOnce), 2.);
        assert_eq!(read(Arm::BaseQ), q);
        assert_eq!(read(Arm::BaseToFill), 1.);
        assert_eq!(read(Arm::FillToBase), 1.);
    }

    #[test]
    fn the_replay_audit_preserves_an_ordinary_decision() -> Result<()> {
        let run = Block {
            task: Task::Cart,
            env: cart(),
            seed: 31,
        };
        let tail = Tail::new(1.);
        let plain = run.execute(Mode::Base, tail, 8, false, run.seed + 1)?;
        let observed = run.play(Arm::Base, 8, tail, STARTS)?;
        assert_eq!(plain.get("score"), observed.get("score"));
        assert_eq!(plain.get("work"), observed.pointer("/audit/work"));
        let balance = run.play(Arm::Even, 32, tail, 2)?;
        assert_eq!(
            balance.pointer("/audit/unbalanced").and_then(Value::as_u64),
            Some(0)
        );
        Ok(())
    }

    #[test]
    fn terminal_and_live_paths_reconstruct_under_both_policies() -> Result<()> {
        let run = Block {
            task: Task::Pendulum,
            env: swing(),
            seed: 41,
        };
        let tail = Tail::new(-1.25);
        for arm in [
            Arm::FillToBase,
            Arm::BaseToFill,
            Arm::Even,
            Arm::Long,
            Arm::Short,
        ] {
            run.play(arm, 32, tail, 1)?;
        }
        Ok(())
    }
}
