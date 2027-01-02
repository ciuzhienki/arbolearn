//! Check a fitted value function against uniform play, then replay identical search paths with a different set of position coefficients at their leaves.

use super::*;
use arbolearn::model::{self, ModelSearch};
use arbolearn::rl::planning::{Model, PlanError};
use arbolearn::search::{NodeKind, Spec};

#[path = "cross.rs"]
pub(crate) mod cross;
#[path = "tail.rs"]
pub(crate) mod tail;

// Every location gets the same action stream until its own failure.
// Retain cart position in double precision as in the real environment.
fn uniform(state: State, seed: u64) -> Result<f64> {
    let mut rng = Rng::new(seed);
    let mut s = state.map(f64::from);
    let mut factor = 1.;
    let mut score = 0.;
    for _ in 0..CartPole::LIMIT {
        let next = CartPole::simulate(s, usize::from(rng.open01() > 0.5))?;
        score += factor * next.reward;
        if next.end.done() {
            break;
        }
        s = next.observation;
        factor *= GAMMA;
    }
    Ok(score)
}

fn at(mut state: State, x: f32) -> State {
    state[0] = x;
    state
}

fn check_states() -> Result<Vec<(State, f64)>> {
    let holdout = collect(97199, 1024)?;
    let mut states = Vec::new();
    for (i, row) in holdout.iter().step_by(4).enumerate() {
        for x in [0., -1.6, 1.6, -2.2, 2.2] {
            let s = at(row.observation.state, x);
            let mut value = 0.;
            for j in 0..512 {
                value += uniform(s, 100_000 + i as u64 * 512 + j)?;
            }
            states.push((s, value / 512.));
        }
    }
    Ok(states)
}

#[derive(Default)]
struct Errors {
    absolute: f64,
    delta: f64,
    high: usize,
    n: usize,
}

impl Errors {
    fn add(
        &mut self,
        forecast: &Forecast,
        treatment: Treatment,
        sample: &[(State, f64)],
    ) -> Result<()> {
        let &(base, actual) = sample.first().ok_or("missing center")?;
        let predict = |s| treatment.leaf(forecast, &Discrete::new(s, [0, 1]));
        let center = predict(base);
        for &(s, value) in sample.iter().skip(1) {
            // A translation away from the center might avert a rare opposite-rail failure.
            let effect = predict(s) - center;
            self.absolute += (predict(s) - value).abs();
            self.delta += (effect - (value - actual)).abs();
            self.high += usize::from(effect > 1.0 && value <= actual);
            self.n += 1;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Replay<'a> {
    fit: &'a Forecast,
    alternative: &'a Forecast,
    average_actions: bool,
}

impl Replay<'_> {
    fn predict(&self, fit: &Forecast, state: State) -> f64 {
        if self.average_actions {
            mean_value(fit, state)
        } else {
            fit.q(state, 0).max(fit.q(state, 1))
        }
    }

    // Expand one tree. A second fit reads the retained model states, so
    // neither the transition function nor the allocation changes.
    fn trace(&self, state: State, budget: u32, stats: &mut Stats) -> Result<[usize; 3]> {
        let observation = Discrete::new(state, [0, 1]);
        let mut predictor = Deterministic::new(
            GAMMA,
            |s, a| self.fit.step(s, a),
            |obs| self.predict(self.fit, obs.state),
        )?;
        let mut roots = Vec::new();
        predictor.initial(&[&observation], &mut roots);
        let mut tree = ModelSearch::new(roots.first().ok_or("missing root")?, Default::default())
            .map_err(PlanError::Search)?;
        let mut spec = Spec::halving(budget);
        spec.noise = Noise::Zero;
        tree.begin(spec).map_err(PlanError::Search)?;
        model::single(&mut tree, &mut predictor, 1, || false).map_err(PlanError::Search)?;
        let result = tree.outcome();
        // Each live decision contributes once. A terminal contributes
        // once per incoming visit, including the first one.
        let mut count = 0;
        let rows = result.explain(&(0, 1.), |&(depth, weight), edge| {
            let node = edge.child.ok_or("missing child")?;
            let depth = depth + 1;
            let weight = weight * GAMMA;
            let (n, value) = if node.kind() == NodeKind::Terminal {
                (edge.visits, node.value().ok_or("missing terminal payoff")?)
            } else {
                let state = *tree
                    .node_handle(node)
                    .ok_or("missing retained prediction")?;
                stats.continuation += weight;
                (1, self.predict(self.alternative, state))
            };
            count += n;
            stats.depth += n * depth;
            Ok::<_, &'static str>(((depth, weight), value))
        })?;
        if count != u64::from(budget) {
            return Err("expected one endpoint per visit".into());
        }
        stats.visits += count;
        if rows
            .iter()
            .any(|r| r.visits * 2 != count || r.max_residual > 1e-9)
        {
            return Err("unequal allocation or inconsistent backup".into());
        }
        let [a, b] = rows.as_slice() else {
            return Err("expected two root values".into());
        };
        let (left, right) = match (a.action, b.action) {
            (0, 1) => (a, b),
            (1, 0) => (b, a),
            _ => return Err("expected one action in each direction".into()),
        };
        let chosen = result.played_action().ok_or("missing action")?;
        let decide = |gap: f64| {
            if gap.abs() * ((count / 2) as f64) < 1e-9 {
                chosen
            } else {
                usize::from(gap > 0.)
            }
        };
        let gap = right.q - left.q;
        let other = right.with_reference_values() - left.with_reference_values();
        let alternative = decide(other);
        stats.roots += 1;
        stats.excess += 0.5
            * ((left.q - left.with_reference_values()) + (right.q - right.with_reference_values()));
        stats.reversed += usize::from(alternative != chosen);
        stats.margin_change += if chosen == 1 {
            gap - other
        } else {
            other - gap
        };
        Ok([chosen, alternative, decide(0.5 * (gap + other))])
    }
}

#[derive(Default)]
struct Stats {
    roots: usize,
    depth: u64,
    visits: u64,
    continuation: f64,
    reversed: usize,
    margin_change: f64,
    excess: f64,
}

pub(crate) fn run() -> Result<()> {
    let checks = check_states()?;
    let mut accuracy = [(); 4].map(|_| Errors::default());
    let mut eight = Stats::default();
    let mut more = Stats::default();
    let mut changed = 0;
    let mut removed = 0;
    let mut positive = [0; 2];
    for seed in 2000..2032 {
        let rows = collect(seed, 8192)?;
        let base = Forecast::fit(&rows)?;
        let augmented = augment(&base, &rows)?;
        let swapped = position(&base, &augmented)?;
        for (count, model) in positive.iter_mut().zip([&base, &augmented]) {
            let [curvature] = model
                .returns
                .weights()
                .get(1)
                .ok_or("missing coefficient")?;
            *count += usize::from(*curvature > 0.);
        }
        let replay = Replay {
            fit: &base,
            alternative: &swapped,
            average_actions: false,
        };
        for sample in checks.as_chunks::<5>().0 {
            for (err, (forecast, treatment)) in accuracy.iter_mut().zip([
                (&base, Original),
                (&base, Average),
                (&augmented, Translated),
                (&augmented, Both),
            ]) {
                err.add(forecast, treatment, sample)?;
            }
            for &(s, _) in sample {
                let [a, _, _] = replay.trace(s, 8, &mut eight)?;
                let [b, c, _] = replay.trace(s, 32, &mut more)?;
                if a != b {
                    changed += 1;
                    removed += usize::from(c == a);
                }
            }
        }
    }
    println!("Positive x squared coefficient in original and augmented fits {positive:?} of 32");
    for (which, e) in [Original, Average, Translated, Both]
        .into_iter()
        .zip(accuracy)
    {
        let n = e.n as f64;
        println!(
            "{which:?} off-center MAE {:.4}, translation effect MAE {:.4}, overestimated improvement {:.2}%",
            e.absolute / n,
            e.delta / n,
            100. * e.high as f64 / n
        );
    }
    for (budget, stats) in [(8, eight), (32, more)] {
        let visits = stats.visits as f64;
        println!(
            "Budget {budget}, {} roots, mean depth {:.3}, mean weight on a continuation {:.3}, reversed after position swap {}",
            stats.roots,
            stats.depth as f64 / visits,
            stats.continuation / visits,
            stats.reversed
        );
    }
    println!(
        "From 8 to 32, {changed} changes, {removed} return to the old action after position swap on the 32-visit paths"
    );
    Ok(())
}
