//! Compare policy changes against independent transitions under the same continuation.
use super::{Empirical, Env, Error, Frame, GAMMA, K, Result, Row, budget, column, readout};

pub(crate) const HEADER: &str =
    "panel,task,block,view,packet,old,new,train,left,right,original,fixed,positive,confirmed";

#[derive(Clone, Default)]
struct Mean {
    total: f64,
    count: usize,
}

impl Mean {
    fn value(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.total / self.count as f64)
        }
    }
}

fn estimates(
    rows: &[Row],
    id: &impl Fn(Frame) -> Result<usize>,
    actions: usize,
    values: &[f64],
) -> Result<Vec<Vec<Mean>>> {
    let mut table = vec![vec![Mean::default(); actions]; K];
    for row in rows {
        let backup = row.next.backup(GAMMA);
        let continuation = if backup.discount == 0. {
            0.
        } else {
            *values
                .get(id(row.next.observation)?)
                .ok_or("bad next cluster")?
        };
        let mean = table
            .get_mut(id(row.observation)?)
            .and_then(|state| state.get_mut(row.action))
            .ok_or("bad state or action")?;
        mean.total += backup.apply(continuation);
        mean.count += 1;
    }
    Ok(table)
}

fn change(row: &[Mean], [old, new]: [usize; 2]) -> Option<f64> {
    if old == new {
        return Some(0.);
    }
    Some(row.get(new)?.value()? - row.get(old)?.value()?)
}

fn choices([old, new]: [usize; 2], g: f64, checks: [Option<f64>; 2]) -> [usize; 4] {
    let positive = if g > 0. { new } else { old };
    let confirmed = if checks.iter().all(|u| matches!(u, Some(x) if *x > 0.)) {
        positive
    } else {
        old
    };
    [old, new, positive, confirmed]
}

pub(crate) fn run(
    label: &str,
    seed: u64,
    env: impl Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone,
    limit: usize,
    data: &Empirical,
    [train, left, right]: [&[Row]; 3],
    id: impl Fn(Frame) -> Result<usize>,
) -> Result<()> {
    let graph = data.snapshot(0)?;
    let solved = graph.value_iteration(GAMMA, 1e-9, 1024)?;
    if solved.residual > 1e-9 {
        return Err("unconverged continuation".into());
    }
    let measure = |rows| estimates(rows, &id, graph.actions(), &solved.values);
    let fitted = measure(train)?;
    let held = [measure(left)?, measure(right)?];
    let features = column(readout::anchors(train, &id)?);
    for packet in [2, 4] {
        let key = format!("{label},{packet}");
        let pairs = readout::load(&key, &features, &graph)?;
        let mut gains = Vec::with_capacity(K);
        let mut checks = Vec::with_capacity(K);
        let mut actions: [Vec<_>; 4] = std::array::from_fn(|_| Vec::with_capacity(K));
        for (s, &pair) in pairs.iter().enumerate() {
            let q = |a| graph.action_value(s, a, GAMMA, &solved.values);
            let [old, new] = pair;
            let (a, b) = (q(old)?, q(new)?);
            let g = b - a;
            let observed = change(fitted.get(s).ok_or("missing cluster")?, pair)
                .ok_or("unsupported training pair")?;
            if (g - observed).abs() > 1e-10 * (1. + a.abs() + b.abs()) {
                return Err("training transitions do not recover fitted gap".into());
            }
            let fresh = held
                .each_ref()
                .map(|rows| rows.get(s).and_then(|row| change(row, pair)));
            gains.push(g);
            checks.push(fresh);
            for (policy, action) in actions.iter_mut().zip(choices(pair, g, fresh)) {
                policy.push(Some(action));
            }
        }
        let validation = |v: Option<f64>| v.map_or_else(|| "x".to_owned(), |g| g.to_string());
        let mut results = vec![
            column(pairs.iter().map(|[a, _]| a)),
            column(pairs.iter().map(|[_, b]| b)),
            column(gains),
            column(checks.iter().map(|[u, _]| validation(*u))),
            column(checks.iter().map(|[_, v]| validation(*v))),
        ];
        let mut starts = None;
        for policy in actions {
            let (report, keys, _) = budget::deploy(env.clone(), seed + 74, limit, &policy, &id)?;
            if *starts.get_or_insert_with(|| keys.clone()) != keys {
                return Err("inconsistent paired starts".into());
            }
            results.push(column(report.episodes().iter().map(|e| e.reward)));
        }
        println!("{key},{}", results.join(","));
    }
    Ok(())
}

#[test]
fn missing_support_or_one_dissent_keeps_the_original() {
    let pair = [1, 2];
    let yes = Some(1.);
    let no = Some(-1.);
    assert_eq!(choices(pair, 0., [yes, yes]), [1, 2, 1, 1]);
    for votes in [
        [no, yes],
        [yes, no],
        [yes, None],
        [None, yes],
        [Some(0.), yes],
    ] {
        assert_eq!(choices(pair, 1., votes), [1, 2, 2, 1]);
    }
    assert_eq!(choices(pair, 1., [yes, yes]), [1, 2, 2, 2]);
    assert_eq!(change(&vec![Mean::default(); 3], pair), None);
}

#[test]
fn validation_bootstraps_only_when_credit_continues() -> Result<()> {
    use super::super::pole;
    use arbolearn::rl::{End, Step, Transition};
    let observation = pole(&mut None, [0.; 4]);
    let row = |action, next| Transition {
        observation,
        action,
        info: (),
        next,
    };
    let rows = [
        row(0, Step::terminal(observation, -1.)),
        row(0, Step::terminal(observation, 1.)),
        row(
            1,
            Step {
                end: End::Truncated,
                ..Step::new(observation, -1.)
            },
        ),
    ];
    let means = estimates(&rows, &|_| Ok(0), 3, &[2.])?;
    assert_eq!(
        change(means.first().ok_or("missing row")?, [0, 1]),
        Some(2. * GAMMA - 1.)
    );
    assert_eq!(change(means.first().ok_or("missing row")?, [2, 1]), None);
    assert_eq!(
        change(means.first().ok_or("missing row")?, [2, 2]),
        Some(0.)
    );
    Ok(())
}
