//! Freeze the data and inspect the same search before either final decision.
use super::{
    Decision, Discrete, Empirical, Env, Error, Frame, GAMMA, Mdp, Result, Rng, Row, STARTS,
    prepared, reanalyze,
};
use arbolearn::{
    rl::{Report, evaluate_with},
    root::ranked_argmax,
};
use std::cell::Cell;

pub(super) const K: usize = 32;
pub(super) const HEADER: &str = "task,block,view,method,requests,optimal_share,visit_gap,fixed_gap,live_gap,tv,discounted,model,real,steps,changed,wins,losses,worst_index,worst_delta";

struct Score {
    actions: Vec<Option<usize>>,
    report: Report,
    fixed: f64,
    live: f64,
    tv: f64,
    discounted: f64,
    model: f64,
}

impl Score {
    fn write(
        &self,
        label: &str,
        method: &str,
        reference: &Self,
        requests: usize,
        visits: &str,
    ) -> Result<()> {
        let changed = self
            .actions
            .iter()
            .zip(&reference.actions)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "{label},{method},{requests},{visits},{},{},{},{},{},{},{},{changed},{}",
            self.fixed,
            self.live,
            self.tv,
            self.discounted,
            self.model,
            self.report.mean_reward(),
            self.report
                .episodes()
                .iter()
                .map(|r| r.steps)
                .sum::<usize>(),
            comparison(&self.report, &reference.report)?
        );
        Ok(())
    }
}

pub(super) fn action(policy: &[Option<usize>], s: usize) -> Result<usize> {
    policy
        .get(s)
        .copied()
        .flatten()
        .ok_or_else(|| "missing action".into())
}

pub(super) fn average(values: &[f64], starts: &[usize]) -> Result<f64> {
    let mut total = 0.;
    for &s in starts {
        total += values.get(s).ok_or("no model value")?;
    }
    Ok(total / starts.len() as f64)
}

pub(super) fn roots(graph: &Mdp) -> Result<Vec<Discrete<usize, usize>>> {
    (0..K)
        .map(|s| Ok(Discrete::new(s, graph.legal(s).ok_or("missing state")?)))
        .collect()
}

pub(super) fn comparison(report: &Report, reference: &Report) -> Result<String> {
    let paired = report.paired_rewards(reference)?;
    let (index, worst) = report
        .episodes()
        .iter()
        .zip(reference.episodes())
        .map(|(x, y)| x.reward - y.reward)
        .enumerate()
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .ok_or("no starts")?;
    Ok(format!(
        "{},{},{index},{worst}",
        paired.higher, paired.lower
    ))
}

pub(super) fn deploy(
    env: impl Env<Observation = Frame, Action = usize, Reward = f64, Error = Error>,
    seed: u64,
    limit: usize,
    actions: &[Option<usize>],
    id: impl Fn(Frame) -> Result<usize>,
) -> Result<(Report, Vec<usize>, [f64; K])> {
    let mut starts = Vec::with_capacity(STARTS);
    let mut counts = [0.; K];
    let first = Cell::new(true);
    let mut policy = |f: &Frame, _: &mut Rng| -> Result<Decision<usize>> {
        let s = id(*f)?;
        if first.replace(false) {
            starts.push(s);
        }
        *counts.get_mut(s).ok_or("bad cluster")? += 1.;
        Ok(Decision::new(action(actions, s)?))
    };
    let report = evaluate_with(env, &mut policy, seed + 3, STARTS, limit, |_, _, _| {
        first.set(true)
    })?;
    assert_eq!(starts.len(), STARTS);
    Ok((report, starts, counts))
}

pub(super) fn run(
    label: &str,
    seed: u64,
    env: impl Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone,
    limit: usize,
    data: &Empirical,
    diagnostic: &[Row],
    id: impl Fn(Frame) -> Result<usize>,
) -> Result<()> {
    let graph = data.snapshot(0)?;
    let mut planner = prepared(&graph, 32)?;
    let roots = roots(&graph)?;
    let inputs = || roots.iter().map(move |o| (seed + 10 + o.state as u64, o));
    let initial = reanalyze(&mut planner.one_step(), inputs())?;
    let direct_calls = planner.evaluator.take_counts();
    let solved = graph.value_iteration(GAMMA, 1e-9, 1024)?;
    assert!(solved.residual <= 1e-9);
    let gap = |s, a| -> Result<f64> {
        let q = |a| graph.action_value(s, a, GAMMA, &solved.values);
        Ok(q(action(&solved.actions, s)?)? - q(a)?)
    };
    let mut fixed = [0.; K];
    for row in diagnostic {
        *fixed.get_mut(id(row.observation)?).ok_or("bad cluster")? += 1. / diagnostic.len() as f64;
    }

    // Compare the two model forecasts and physical returns on identical reset clusters.
    let mut resets = None;
    let mut score = |actions: Vec<Option<usize>>| -> Result<Score> {
        let (report, starts, counts) = deploy(env.clone(), seed, limit, &actions, &id)?;
        assert_eq!(resets.get_or_insert_with(|| starts.clone()), &starts);
        let steps = counts.iter().sum::<f64>();
        let (mut proxy, mut live, mut tv) = (0., 0., 0.);
        for (s, (p, n)) in fixed.into_iter().zip(counts).enumerate() {
            let loss = gap(s, action(&actions, s)?)?;
            proxy += p * loss;
            live += n / steps * loss;
            tv += 0.5 * (p - n / steps).abs();
        }
        let discounted = average(&graph.evaluate_policy(&actions, GAMMA, 1024)?, &starts)?;
        let model = average(&graph.evaluate_policy(&actions, 1., limit)?, &starts)?;
        Ok(Score {
            actions,
            report,
            fixed: proxy,
            live,
            tv,
            discounted,
            model,
        })
    };
    let direct = score(
        initial
            .into_iter()
            .map(|row| Some(row.action))
            .chain([None])
            .collect(),
    )?;
    let exact = score(solved.actions.clone())?;
    direct.write(label, "direct", &direct, direct_calls.recurrent_rows, ",")?;
    exact.write(label, "solved", &direct, 0, ",")?;
    let mut low = None;
    for visits in [32, 256] {
        planner.spec.budget = Some(visits);
        let mut mass = 0.;
        let mut regret = 0.;
        let decisions = planner
            .recurrent()
            .inspect(inputs(), |root, tree| -> Result<_> {
                let s = root.state;
                assert_eq!(tree.visits().0, u64::from(visits));
                let p = fixed.get(s).ok_or("bad cluster")? / f64::from(visits);
                for e in tree.allowed_edges() {
                    assert!(e.visits > 0);
                    let loss = gap(s, e.action)?;
                    let w = p * e.visits as f64;
                    if loss <= 1e-6 {
                        mass += w;
                    }
                    regret += w * loss;
                }
                let (best, _) = ranked_argmax(
                    tree.allowed_edges()
                        .map(|e| (e.action, e.value().unwrap_or(f64::NAN), 0.)),
                )?;
                Ok((
                    Some(tree.played_action().ok_or("no recommendation")?),
                    Some(best),
                ))
            })?;
        let calls = planner.evaluator.take_counts();
        assert_eq!(calls.initial_rows, K);
        let (recommended, greedy): (Vec<_>, Vec<_>) = decisions
            .into_iter()
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .chain([(None, None)])
            .unzip();
        let tree = score(recommended)?;
        tree.write(
            label,
            &format!("search{visits}"),
            low.as_ref().unwrap_or(&direct),
            calls.recurrent_rows,
            &format!("{mass},{regret}"),
        )?;
        score(greedy)?.write(label, &format!("max{visits}"), &tree, 0, ",")?;
        low = Some(tree);
    }
    Ok(())
}
