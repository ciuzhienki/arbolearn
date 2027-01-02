//! Pause a live search at exact visit boundaries. Continuing it never repeats a pilot.

use super::{
    POOL, Result,
    policy::{Method, Rule},
    tasks::Input,
};
use arbolearn::{
    model::{self, ModelSearch},
    rl::{
        Discrete,
        planning::{FiniteModel, Measured, Model},
    },
    search::NodeView,
};
use std::{io::Write, num::NonZeroU32, time::Instant};

struct Snapshot {
    action: usize,
    values: Vec<Option<f64>>,
    visits: Vec<u64>,
}

struct Signal {
    stable: bool,
    gain: f64,
    complete: bool,
}

impl Snapshot {
    fn compare(
        &self,
        previous: &Self,
        forecast: &[f64],
        width: usize,
        left: u32,
    ) -> Result<Signal> {
        let current = self
            .values
            .get(self.action)
            .copied()
            .flatten()
            .ok_or("unvisited recommendation")?;
        let old = self
            .values
            .get(previous.action)
            .copied()
            .flatten()
            .ok_or("lost old action")?;
        let drift = self
            .values
            .iter()
            .zip(&previous.values)
            .filter_map(|(&new, &old)| Some((new? - old?).abs()))
            .fold(0., f64::max);
        let (rival, rival_q) = self
            .values
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != self.action)
            .filter_map(|(i, &q)| Some((i, q?)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .ok_or("missing runner-up")?;
        let range = forecast.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - forecast.iter().copied().fold(f64::INFINITY, f64::min);
        let complete = self.values.iter().flatten().count() == width;
        let mut least = u64::MAX;
        let mut revisited = true;
        for index in [self.action, rival] {
            let n = *self.visits.get(index).ok_or("missing visit")?;
            let before = *previous.visits.get(index).ok_or("missing old visit")?;
            revisited &= before > 0 && n > before;
            least = least.min(n);
        }
        let floor = (range / (4. * (least as f64).sqrt())).max(1e-9);
        let stable = self.action == previous.action
            && complete
            && revisited
            && current - rival_q > drift.max(floor) * f64::from(left);
        let gain = current.max(rival_q) - old + drift;
        Ok(Signal {
            stable,
            gain,
            complete,
        })
    }

    fn write(&self, out: &mut impl Write) -> Result<()> {
        write!(out, "|{}", self.action)?;
        for (value, visits) in self.values.iter().zip(&self.visits) {
            if let Some(q) = value {
                write!(out, ",{visits}:{q}")?;
            } else {
                write!(out, ",-")?;
            }
        }
        Ok(())
    }
}

fn depth(node: NodeView<'_, usize, f64>) -> usize {
    node.touched_edges()
        .filter_map(|edge| edge.child)
        .map(|child| 1 + depth(child))
        .max()
        .unwrap_or(0)
}

struct Run<'a> {
    input: &'a Input,
    rule: Rule,
    horizon: u32,
    tree: ModelSearch<usize, usize, f64>,
    model: Measured<&'a FiniteModel>,
    history: Vec<Snapshot>,
}

impl<'a> Run<'a> {
    fn start(input: &'a Input, method: Method, budget: u32) -> Result<Self> {
        let plan = method.plan(input, budget);
        let model = if matches!(method, Method::Fixed(_, _, _, true)) {
            &input.blended
        } else {
            &input.model
        };
        let mut model = Measured::new(model.as_ref());
        let obs = Discrete::new(input.state, (0..input.q.len()).collect::<Vec<_>>());
        let mut roots = Vec::new();
        model.initial(&[&obs], &mut roots);
        let root = roots.pop().ok_or("missing root")?;
        let mut tree = match NonZeroU32::new(plan.horizon) {
            Some(h) => ModelSearch::new_with_horizon(&root, plan.config, h)?,
            None => ModelSearch::new(&root, plan.config)?,
        };
        tree.begin(plan.spec)?;
        Ok(Self {
            input,
            rule: plan.rule,
            horizon: plan.horizon,
            tree,
            model,
            history: Vec::new(),
        })
    }

    fn advance(&mut self, visits: u32) -> Result<()> {
        let n = u64::from(visits);
        model::single_until(&mut self.tree, &mut self.model, 1, |out| {
            out.visits().1 >= n
        })?;
        if self.tree.outcome().visits().1 != n || self.tree.in_flight() != 0 {
            return Err("missed visit boundary".into());
        }
        Ok(())
    }

    fn played(&self) -> Result<usize> {
        self.tree
            .outcome()
            .played_action()
            .ok_or_else(|| "no recommendation".into())
    }

    fn read(&mut self, visits: u32) -> Result<()> {
        self.advance(visits)?;
        let mut values = vec![None; self.input.q.len()];
        let mut counts = vec![0; self.input.q.len()];
        for edge in self.tree.outcome().root_node().touched_edges() {
            *counts.get_mut(edge.action).ok_or("illegal count")? = edge.visits;
            *values.get_mut(edge.action).ok_or("illegal action")? = edge.value();
        }
        self.history.push(Snapshot {
            action: self.played()?,
            values,
            visits: counts,
        });
        Ok(())
    }

    fn signal(&self, quarters_left: u32) -> Result<Signal> {
        let width = self
            .tree
            .outcome()
            .halving()
            .ok_or("missing candidates")?
            .candidates()
            .count();
        let [.., previous, latest] = self.history.as_slice() else {
            return Err("missing history".into());
        };
        latest.compare(previous, &self.input.q, width, quarters_left)
    }

    fn stop(&mut self, budget: u32) -> Result<()> {
        self.read(budget / 4)?;
        for quarter in [2, 3] {
            self.read(quarter * budget / 4)?;
            if self.signal(4 - quarter)?.stable {
                return Ok(());
            }
        }
        self.advance(budget)
    }

    fn report(&self, out: &mut impl Write, played: usize) -> Result<()> {
        let report = self.tree.outcome();
        let mask = report
            .halving()
            .ok_or("missing shortlist")?
            .candidates()
            .fold(0u64, |mask, a| mask | (1 << a));
        let counts = self.model.counts();
        if counts.initial_batches != counts.initial_rows
            || counts.recurrent_batches != counts.recurrent_rows
        {
            return Err("unexpected batch".into());
        }
        let mut visits = vec![0; self.input.q.len()];
        for (action, completed, _) in report.visit_counts() {
            *visits.get_mut(action).ok_or("bad visit slot")? = completed;
        }
        write!(
            out,
            "\t{},{},{played},{mask},{},{},{}",
            self.rule.name(),
            self.horizon,
            counts.initial_rows,
            counts.recurrent_rows,
            depth(report.root_node())
        )?;
        for n in visits {
            write!(out, ",{n}")?;
        }
        for read in &self.history {
            read.write(out)?;
        }
        Ok(())
    }
}

fn distribute(runs: &mut [Run<'_>], method: Method, budget: u32) -> Result<()> {
    let mut scores = Vec::with_capacity(POOL);
    for (index, run) in runs.iter_mut().enumerate() {
        run.read(budget / 4)?;
        run.read(budget / 2)?;
        let score = run.signal(4)?;
        scores.push((
            index,
            score.complete,
            method.joint() && score.stable,
            score.gain,
        ));
    }
    if method != Method::Even && method != Method::Split {
        scores.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| b.3.total_cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });
    }
    for (index, _, _, _) in scores.into_iter().take(if method == Method::Even {
        POOL
    } else {
        POOL / 2
    }) {
        runs.get_mut(index)
            .ok_or("invalid pool")?
            .advance(if method == Method::Even {
                budget
            } else {
                3 * budget / 2
            })?;
    }
    Ok(())
}

pub fn measure(out: &mut impl Write, inputs: &[Input], method: Method, budget: u32) -> Result<()> {
    let start = Instant::now();
    let mut runs = inputs
        .iter()
        .map(|input| Run::start(input, method, budget))
        .collect::<Result<Vec<_>>>()?;
    if method.pooled() {
        distribute(&mut runs, method, budget)?;
    } else {
        for run in &mut runs {
            if method == Method::Stop {
                run.stop(budget)?;
            } else {
                run.advance(method.scheduled(budget))?;
            }
        }
    }
    let actions = runs.iter().map(Run::played).collect::<Result<Vec<_>>>()?;
    let ns = start.elapsed().as_nanos();
    write!(out, "D\t{budget}\t{method}\t{ns}")?;
    for (run, played) in runs.iter().zip(actions) {
        run.report(out, played)?;
    }
    writeln!(out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopping_requires_separation_coverage_and_a_stable_leader() -> Result<()> {
        let current = Snapshot {
            action: 0,
            values: vec![Some(1.), Some(0.), None],
            visits: vec![3, 2, 0],
        };
        let mut old = Snapshot {
            action: 0,
            values: vec![Some(0.5), Some(0.), None],
            visits: vec![2, 1, 0],
        };
        let q = [1., 0., -1.];
        let signal = current.compare(&old, &q, 2, 2)?;
        assert!(!signal.stable);
        assert_eq!(signal.gain, 0.5);
        assert!(current.compare(&old, &q, 2, 1)?.stable);
        assert!(!current.compare(&old, &q, 3, 1)?.stable);
        old.visits = current.visits.clone();
        old.values = current.values.clone();
        assert!(!current.compare(&old, &q, 2, 1)?.stable);
        let close = Snapshot {
            action: 0,
            values: vec![Some(0.500001), Some(0.5), None],
            visits: vec![6, 3, 0],
        };
        old.values = close.values.clone();
        assert!(!close.compare(&old, &q, 2, 1)?.stable);
        old.visits = vec![1, 1, 0];
        old.action = 1;
        assert!(!current.compare(&old, &q, 2, 1)?.stable);
        Ok(())
    }
}
