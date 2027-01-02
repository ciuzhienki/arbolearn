//! Compare the same diagnostic observations with actions in physical order.
use super::score::Top;
use super::*;

#[path = "effort.rs"]
mod effort;

fn reflect(task: Task, f: Frame) -> Frame {
    let neg = |q: [f64; 2]| q.map(|v| -v);
    let [x, y] = f.position;
    Frame {
        position: match task {
            Task::Cart => neg([x, y]),
            Task::Pendulum => [x, -y],
        },
        velocity: neg(f.velocity),
        delta: neg(f.delta),
    }
}

#[derive(Debug, PartialEq)]
struct Evidence {
    play: usize,
    top: Top,
    q: Vec<f64>,
    visits: Vec<u64>,
}

impl Evidence {
    fn new(
        tree: ModelOutcome<'_, usize, f64>,
        mirror: bool,
        width: usize,
        budget: u32,
    ) -> Result<Self> {
        let node = tree.root_node();
        if node.edge_count() != width {
            return Err("menu width".into());
        }
        let map = |a| if mirror { width - 1 - a } else { a };
        let play = tree.played_action().ok_or("missing play")?;
        if play >= width {
            return Err("invalid play".into());
        }
        let mut q = Vec::with_capacity(width);
        let mut visits = Vec::with_capacity(width);
        for a in 0..width {
            let edge = node.edge(map(a)).ok_or("ID mismatch")?;
            q.push(edge.value().ok_or("missing Q")?);
            visits.push(edge.visits);
        }
        if visits.iter().sum::<u64>() != u64::from(budget) {
            return Err("incomplete budget".into());
        }
        Ok(Self {
            play: map(play),
            top: Top::new(&q)?,
            q,
            visits,
        })
    }
}

#[derive(Default)]
struct Comparison {
    play: usize,
    first: usize,
    strict: usize,
    visits: usize,
    values: usize,
    gap: f64,
    same_tied: usize,
    tied_change: usize,
}

impl Comparison {
    fn add(&mut self, base: &Evidence, other: &Evidence) {
        let changed = base.play != other.play;
        let moved = base.top.first != other.top.first;
        let same = base.q == other.q;
        self.play += usize::from(changed);
        self.first += usize::from(moved);
        self.strict += usize::from(moved && !base.top.tied() && !other.top.tied());
        self.visits += usize::from(base.visits != other.visits);
        self.values += usize::from(!same);
        if same && base.top.tied() {
            self.same_tied += 1;
            self.tied_change += usize::from(changed);
        }
        for (a, b) in base.q.iter().zip(&other.q) {
            self.gap = self.gap.max((a - b).abs());
        }
    }

    fn report(&self) -> Value {
        json!({"play":self.play,"first":self.first,"strict":self.strict,
            "visits":self.visits,"values":self.values,"gap":self.gap,
            "same_tied":self.same_tied,"tied_change":self.tied_change})
    }
}

pub(super) fn compare(task: Task, rows: &[Row], visits: u32, tail: Tail) -> Result<Vec<Value>> {
    let mut base = Vec::with_capacity(rows.len());
    let mut reports = Vec::new();
    for (arm, mirror) in [
        (Arm::Base, false),
        (Arm::Root, false),
        (Arm::Inside, false),
        (Arm::Both, false),
        (Arm::Both, true),
    ] {
        let mut planner = Mode::Base.planner(task, tail, visits, arm.reverse_inside())?;
        let mut evidence = Vec::with_capacity(rows.len());
        for chunk in rows.chunks(BATCH) {
            let input: Vec<_> = chunk
                .iter()
                .map(|row| {
                    let frame = row.observation;
                    arm.observation(task, if mirror { reflect(task, frame) } else { frame }, 0)
                })
                .collect();
            let data = planner
                .recurrent()
                .with_horizon(teacher::horizon())
                .inspect(input.iter().map(|o| (0, o)), |_, tree| {
                    Evidence::new(tree, mirror, task.width(), visits)
                })?;
            for row in data {
                evidence.push(row?);
            }
        }
        let calls = planner.evaluator.counts();
        if evidence.len() != rows.len() || calls.initial_rows != rows.len() {
            return Err("wrong diagnostic count".into());
        }
        let mut summary = Comparison::default();
        let reference = if arm == Arm::Base { &evidence } else { &base };
        for (r, s) in reference.iter().zip(&evidence) {
            summary.add(r, s);
        }
        let name = if mirror {
            "Mirror".to_string()
        } else {
            format!("{arm:?}")
        };
        reports.push(json!({"arm":name,"compare":summary.report(),"work":teacher::work(calls)}));
        if arm == Arm::Base {
            base = evidence;
        }
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_tasks_have_a_physical_reflection() -> Result<()> {
        for (task, f) in [
            (Task::Cart, pole(&mut None, [1., 0.41, -0.03, -0.2])),
            (Task::Pendulum, pendulum(&mut None, [0.8, -0.6, 1.])),
        ] {
            for a in 0..task.width() {
                let plain = task.predict(&f, a)?;
                let mirror = task.predict(&reflect(task, f), task.width() - 1 - a)?;
                let back = reflect(task, mirror.observation.state);
                assert!((plain.reward - mirror.reward).abs() < 1e-6);
                assert_eq!(plain.end, mirror.end);
                for (left, right) in [
                    (plain.observation.state.position, back.position),
                    (plain.observation.state.velocity, back.velocity),
                ] {
                    assert!(left.iter().zip(right).all(|(x, y)| (x - y).abs() < 1e-6));
                }
            }
        }
        Ok(())
    }
}
