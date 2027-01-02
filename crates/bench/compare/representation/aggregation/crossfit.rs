//! Estimate a policy change on separate episodes with one shared map.
use super::{
    Decision, End, Env, Error, Frame, KMeans, Mdp, Result, Rng, Row, STARTS, View, aggregate,
    budget::{K, action, average, comparison, roots},
    evaluate, prepared, reanalyze,
};
use arbolearn::learning::{Standardizer, grouped_folds};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const HEADER: &str = "task,block,view,source,episodes,rows,empty,missing,direct_calls,search_calls,source_gain,other_gain,accepted,direct,search,wins,losses,worst_index,worst_delta,train_brier,train_gain,supported,fallback,test_brier,test_gain,drift";

fn split(train: &[Row]) -> Result<Vec<usize>> {
    let mut episode = 0;
    Ok(grouped_folds(
        2,
        train.iter().map(|row| {
            let group = [episode];
            episode += usize::from(row.next.end.done());
            group
        }),
    )?)
}

#[derive(Default)]
struct Counts {
    n: usize,
    hits: BTreeMap<usize, usize>,
}

impl Counts {
    fn loss(&self, next: usize) -> f64 {
        let n = self.n as f64;
        let sum = self.hits.values().map(|x| x * x).sum::<usize>();
        let correct = self.hits.get(&next).copied().unwrap_or_default();
        1. - 2. * correct as f64 / n + sum as f64 / (n * n)
    }
}

#[derive(Default)]
struct Fold {
    rows: Vec<Row>,
    episodes: usize,
    seen: BTreeSet<usize>,
    counts: BTreeMap<(usize, usize, Option<bool>), Counts>,
}

#[derive(Default)]
struct Audit {
    supported: usize,
    fallback: usize,
    loss: f64,
    gain: f64,
    drift: f64,
}

impl Fold {
    fn push(&mut self, row: Row, s: usize, next: usize, positive: bool, first: bool) {
        self.rows.push(row);
        self.episodes += usize::from(first);
        self.seen.insert(s);
        for sign in [None, Some(positive)] {
            let group = self.counts.entry((s, row.action, sign)).or_default();
            group.n += 1;
            *group.hits.entry(next).or_default() += 1;
        }
    }

    fn audit(&self, test: &Self) -> Result<Audit> {
        let mut out = Audit::default();
        for (&(s, a, sign), data) in &test.counts {
            if sign.is_none() {
                continue;
            }
            let Some(coarse) = self.counts.get(&(s, a, None)) else {
                continue;
            };
            let refined = self.counts.get(&(s, a, sign));
            out.supported += data.n;
            if refined.is_none() {
                out.fallback += data.n;
            }
            let local = test.counts.get(&(s, a, None)).ok_or("missing outcome")?;
            for (&next, &n) in &data.hits {
                let loss = coarse.loss(next);
                out.loss += n as f64 * loss;
                out.gain += n as f64 * (loss - refined.unwrap_or(coarse).loss(next));
                // Excess Brier loss over the local frequencies equals squared distribution distance.
                out.drift += n as f64 * (loss - local.loss(next));
            }
        }
        if out.supported == 0 {
            return Err("no common observations".into());
        }
        let n = out.supported as f64;
        out.loss /= n;
        out.gain /= n;
        out.drift /= n;
        Ok(out)
    }
}

pub(super) struct Proposal {
    pub(super) direct: Vec<Option<usize>>,
    pub(super) search: Vec<Option<usize>>,
    pub(super) direct_calls: usize,
    pub(super) search_calls: usize,
}

impl Proposal {
    pub(super) fn new(graph: &Mdp, seed: u64, available: bool) -> Result<Self> {
        let mut planner = prepared(graph, 256)?;
        let states = roots(graph)?;
        let inputs = || states.iter().map(move |o| (seed + 10 + o.state as u64, o));
        let direct = reanalyze(&mut planner.one_step(), inputs())?
            .into_iter()
            .map(|r| Some(r.action))
            .chain([None])
            .collect::<Vec<_>>();
        let direct_calls = planner.evaluator.take_counts().recurrent_rows;
        let search = if available {
            reanalyze(&mut planner.recurrent(), inputs())?
                .into_iter()
                .map(|r| Some(r.action))
                .chain([None])
                .collect()
        } else {
            direct.clone()
        };
        Ok(Self {
            direct,
            search,
            direct_calls,
            search_calls: planner.evaluator.counts().recurrent_rows,
        })
    }

    fn gain(&self, model: &Mdp, starts: &[usize], limit: usize) -> Result<f64> {
        let score =
            |policy: &[Option<usize>]| average(&model.evaluate_policy(policy, 1., limit)?, starts);
        Ok(score(&self.search)? - score(&self.direct)?)
    }

    fn missing(&self, other: &Fold) -> Result<usize> {
        let mut missing = 0;
        for s in 0..K {
            let a = action(&self.direct, s)?;
            let b = action(&self.search, s)?;
            missing += usize::from(!other.counts.contains_key(&(s, a, None)));
            missing += usize::from(a != b && !other.counts.contains_key(&(s, b, None)));
        }
        Ok(missing)
    }
}

fn accept(source: Option<f64>, other: Option<f64>) -> bool {
    matches!((source, other), (Some(a), Some(b)) if a > 0. && b > 0.)
}

pub(super) fn block(
    task: &str,
    block: u64,
    seed: u64,
    env: impl Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone,
    width: usize,
    limit: usize,
    train: &[Row],
) -> Result<()> {
    let folds = split(train)?;
    for view in [View::Position, View::History, View::Full] {
        let mut rows = train
            .iter()
            .map(|r| view.project(r.observation))
            .collect::<Vec<_>>();
        let scale = Standardizer::fit(&rows)?;
        for x in &mut rows {
            *x = scale.transform(*x)?;
        }
        let centers = KMeans::fit(&rows, K, &mut Rng::new(seed + 2))?;
        let id = |frame: Frame| -> Result<usize> {
            Ok(centers.predict(scale.transform(view.project(frame))?)?.0)
        };
        let mut halves = [Fold::default(), Fold::default()];
        let mut starts = Vec::new();
        let mut first = true;
        for (&row, &j) in train.iter().zip(&folds) {
            let s = id(row.observation)?;
            if first {
                starts.push(s);
            }
            let next = if row.next.end == End::Terminated {
                K
            } else {
                id(row.next.observation)?
            };
            let [u, v] = row.observation.velocity;
            let omega = if task == "cart" { v } else { u };
            halves
                .get_mut(j)
                .ok_or("bad fold")?
                .push(row, s, next, omega >= 0., first);
            first = row.next.end.done();
        }
        let [left, right] = halves;
        let fit = |fold: &Fold| -> Result<Option<Mdp>> {
            if fold.seen.len() < K {
                return Ok(None);
            }
            Ok(Some(aggregate(&fold.rows, K, width, id)?.snapshot(0)?))
        };
        let a = fit(&left)?;
        let b = fit(&right)?;
        for (direction, source, other, training, validation) in
            [(0, &left, &right, &a, &b), (1, &right, &left, &b, &a)]
        {
            let pooled;
            let graph = if let Some(g) = training {
                g
            } else {
                pooled = aggregate(train, K, width, id)?.snapshot(0)?;
                &pooled
            };
            let proposal = Proposal::new(graph, seed, training.is_some())?;
            let missing = proposal.missing(other)?;
            let own = training
                .as_ref()
                .map(|g| proposal.gain(g, &starts, limit))
                .transpose()?;
            let held = if missing == 0 && own.is_some() {
                Some(proposal.gain(
                    validation.as_ref().ok_or("uncovered state")?,
                    &starts,
                    limit,
                )?)
            } else {
                None
            };
            let accepted = accept(own, held);
            let score = |policy: &[Option<usize>]| {
                let mut controller = |f: &Frame, _: &mut Rng| -> Result<Decision<usize>> {
                    Ok(Decision::new(action(policy, id(*f)?)?))
                };
                evaluate(env.clone(), &mut controller, seed + 3, STARTS, limit)
            };
            let direct = score(&proposal.direct)?;
            let search = score(&proposal.search)?;
            let train_audit = source.audit(source)?;
            let hold = source.audit(other)?;
            let value = |x: Option<f64>| x.map(|y| y.to_string()).unwrap_or_default();
            println!(
                "{task},{block},{view:?},{direction},{},{},{},{missing},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                source.episodes,
                source.rows.len(),
                K - source.seen.len(),
                proposal.direct_calls,
                proposal.search_calls,
                value(own),
                value(held),
                u8::from(accepted),
                direct.mean_reward(),
                search.mean_reward(),
                comparison(&search, &direct)?,
                train_audit.loss,
                train_audit.gain,
                hold.supported,
                hold.fallback,
                hold.loss,
                hold.gain,
                hold.drift
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::rl::Step;

    fn sample(end: End) -> Row {
        let observation = super::super::pole(&mut None, [0.; 4]);
        Row {
            observation,
            action: 0,
            info: (),
            next: Step {
                end,
                ..Step::new(observation, 1.)
            },
        }
    }

    #[test]
    fn episodes_stay_intact_and_missing_forecasts_veto_search() -> Result<()> {
        let rows = [
            End::Continuing,
            End::Terminated,
            End::Continuing,
            End::Truncated,
            End::Continuing,
        ]
        .map(sample);
        assert_eq!(split(&rows)?, [0, 0, 1, 1, 0]);
        assert!(accept(Some(1.), Some(1.)));
        for veto in [Some(0.), Some(-1.), None] {
            assert!(!accept(veto, Some(1.)));
            assert!(!accept(Some(1.), veto));
        }
        Ok(())
    }

    #[test]
    fn equal_coarse_frequencies_can_hide_reversed_motion() -> Result<()> {
        let row = sample(End::Continuing);
        let mut source = Fold::default();
        let mut test = Fold::default();
        source.push(row, 0, 0, true, true);
        test.push(row, 0, 1, false, true);
        test.push(Row { action: 1, ..row }, 0, 1, false, true);
        let audit = source.audit(&test)?;
        assert_eq!((audit.supported, audit.fallback), (1, 1));
        assert_eq!((audit.gain, audit.drift), (0., 2.));
        source.push(row, 0, 1, false, true);
        let train = source.audit(&source)?;
        assert_eq!((train.loss, train.gain), (0.5, 0.5));
        let mut reversed = Fold::default();
        reversed.push(row, 0, 0, false, true);
        reversed.push(row, 0, 1, true, true);
        let held = source.audit(&reversed)?;
        assert_eq!((held.gain, held.drift), (0.5 - 2., 0.));
        Ok(())
    }
}
