//! Replace standardized observations with predictions of the next visible change.
use super::{
    Env, Error, Features, Frame, KMeans, Result, Rng, Row, View, aggregate,
    budget::{K, average, comparison, deploy},
    crossfit::Proposal,
};
use arbolearn::{
    learning::{Standardizer, linear::Linear},
    rl::Report,
};
use std::cell::Cell;

pub(super) const HEADER: &str = concat!(
    "task,block,view,map,pairs,minimum,encodes,direct_calls,search_calls,",
    "direct_model,direct,direct_wins,direct_losses,direct_index,direct_worst,",
    "search_model,search,search_wins,search_losses,search_index,search_worst,",
    "train_mean,train_linear,test_mean,test_linear"
);

type Sample = ([f64; 5], Features);

fn input([a, b, c, d]: Features) -> [f64; 5] {
    [a, b, c, d, 1.]
}

fn samples(
    rows: &[Row],
    width: usize,
    encode: impl Fn(Frame) -> Result<Features>,
) -> Result<Vec<Vec<Sample>>> {
    let mut groups = vec![Vec::new(); width];
    for row in rows {
        let z = encode(row.observation)?;
        // The transition owns the last observation even at a reset boundary.
        let mut change = encode(row.next.observation)?;
        for (d, x) in change.iter_mut().zip(z) {
            *d -= x;
        }
        groups
            .get_mut(row.action)
            .ok_or("unknown action")?
            .push((input(z), change));
    }
    Ok(groups)
}

struct Head {
    linear: Linear<5, 4>,
    mean: Features,
}

impl Head {
    fn fit(rows: &[Sample]) -> Result<Self> {
        let linear = Linear::fit(rows.iter().copied(), 1.)?;
        let mut mean = [0.; 4];
        for (_, change) in rows {
            for (m, d) in mean.iter_mut().zip(change) {
                *m += d / rows.len() as f64;
            }
        }
        Ok(Self { linear, mean })
    }
}

fn loss(heads: &[Head], groups: &[Vec<Sample>]) -> (f64, f64) {
    let (mut n, mut baseline, mut linear) = (0, 0., 0.);
    for (head, rows) in heads.iter().zip(groups) {
        n += rows.len();
        for &(x, target) in rows {
            let predicted = head.linear.predict(x);
            for ((y, m), p) in target.into_iter().zip(head.mean).zip(predicted) {
                baseline += (y - m).powi(2);
                linear += (y - p).powi(2);
            }
        }
    }
    (baseline / n as f64, linear / n as f64)
}

fn predict<const N: usize>(heads: &[Head], z: Features) -> [f64; N] {
    assert_eq!(N, 4 * heads.len());
    let mut out = [0.; N];
    for (dst, h) in out.as_chunks_mut::<4>().0.iter_mut().zip(heads) {
        *dst = h.linear.predict(input(z));
    }
    out
}

struct Score {
    report: Report,
    model: f64,
}

impl Score {
    fn fields(&self, raw: &Self) -> Result<String> {
        Ok(format!(
            "{},{},{}",
            self.model,
            self.report.mean_reward(),
            comparison(&self.report, &raw.report)?
        ))
    }
}

struct Run {
    pairs: usize,
    minimum: u64,
    encodes: usize,
    direct_calls: usize,
    search_calls: usize,
    direct: Score,
    search: Score,
}

impl Run {
    fn write(&self, label: &str, raw: &Self, losses: &str) -> Result<()> {
        println!(
            "{label},{},{},{},{},{},{},{},{losses}",
            self.pairs,
            self.minimum,
            self.encodes,
            self.direct_calls,
            self.search_calls,
            self.direct.fields(&raw.direct)?,
            self.search.fields(&raw.search)?
        );
        Ok(())
    }
}

struct Trial<'a, E> {
    seed: u64,
    env: E,
    width: usize,
    limit: usize,
    train: &'a [Row],
}

impl<E: Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone>
    Trial<'_, E>
{
    fn partition<const N: usize>(
        &self,
        encode: impl Fn(Frame) -> Result<[f64; N]>,
    ) -> Result<impl Fn(Frame) -> Result<usize>> {
        let points = self
            .train
            .iter()
            .map(|r| encode(r.observation))
            .collect::<Result<Vec<_>>>()?;
        let centers = KMeans::fit(&points, K, &mut Rng::new(self.seed + 2))?;
        Ok(move |f| Ok(centers.predict(encode(f)?)?.0))
    }

    fn run<const N: usize>(&self, map: impl Fn(Frame) -> Result<[f64; N]>) -> Result<Run> {
        let calls = Cell::new(0);
        let id = self.partition(|f| {
            calls.set(calls.get() + 1);
            map(f)
        })?;
        let data = aggregate(self.train, K, self.width, &id)?;
        let mut pairs = 0;
        let mut minimum = u64::MAX;
        for s in 0..K {
            for a in 0..self.width {
                let n = data.visits(s, a);
                pairs += usize::from(n != 0);
                minimum = minimum.min(n);
            }
        }
        let graph = data.snapshot(0)?;
        let proposal = Proposal::new(&graph, self.seed, true)?;
        let mut resets = None;
        let mut score = |policy: &[Option<usize>]| -> Result<Score> {
            let (report, starts, _) = deploy(self.env.clone(), self.seed, self.limit, policy, &id)?;
            assert_eq!(resets.get_or_insert_with(|| starts.clone()), &starts);
            let model = average(&graph.evaluate_policy(policy, 1., self.limit)?, &starts)?;
            Ok(Score { report, model })
        };
        let direct = score(&proposal.direct)?;
        let search = score(&proposal.search)?;
        Ok(Run {
            pairs,
            minimum,
            encodes: calls.get(),
            direct_calls: proposal.direct_calls,
            search_calls: proposal.search_calls,
            direct,
            search,
        })
    }
    fn pair<const N: usize>(
        &self,
        label: &str,
        view: View,
        diagnostic: &[Row],
        probes: bool,
    ) -> Result<()> {
        let current = self
            .train
            .iter()
            .map(|r| view.project(r.observation))
            .collect::<Vec<_>>();
        let scale = Standardizer::fit(&current)?;
        let z = |f| -> Result<Features> { Ok(scale.transform(view.project(f))?) };
        let groups = samples(self.train, self.width, z)?;
        let heads = groups
            .iter()
            .map(|g| Head::fit(g))
            .collect::<Result<Vec<_>>>()?;

        let map = |f| Ok(predict::<N>(&heads, z(f)?));
        if probes {
            let raw = self.partition(z)?;
            let predicted = self.partition(map)?;
            let axes = scale.moments().1.into_iter().filter(|sd| *sd > 0.).count();
            return super::bellman::audit(
                label,
                self.train,
                diagnostic,
                self.width,
                axes,
                z,
                |f| Ok([raw(f)?, predicted(f)?]),
            );
        }
        let raw = self.run(z)?;
        let predicted = self.run(map)?;
        let (a, b) = loss(&heads, &groups);
        let (c, d) = loss(&heads, &samples(diagnostic, self.width, z)?);
        raw.write(&format!("{label},raw"), &raw, ",,,")?;
        predicted.write(
            &format!("{label},prediction"),
            &raw,
            &format!("{a},{b},{c},{d}"),
        )
    }
}

pub(super) fn block(
    label: &str,
    seed: u64,
    env: impl Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone,
    width: usize,
    limit: usize,
    (train, diagnostic): (&[Row], &[Row]),
    probes: bool,
) -> Result<()> {
    let trial = Trial {
        seed,
        env,
        width,
        limit,
        train,
    };
    for view in [View::Position, View::History, View::Full] {
        let label = format!("{label},{view:?}");
        match width {
            2 => trial.pair::<8>(&label, view, diagnostic, probes)?,
            3 => trial.pair::<12>(&label, view, diagnostic, probes)?,
            _ => return Err("unexpected action count".into()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::rl::{End, Step};

    #[test]
    fn use_visible_final_observations_without_bridging_resets() -> Result<()> {
        let frame = |x| Frame {
            position: [x, 0.],
            velocity: [f64::NAN; 2],
            delta: [f64::NAN; 2],
        };
        let transition = |x, end| Row {
            observation: frame(x),
            action: 0,
            info: (),
            next: Step {
                end,
                ..Step::new(frame(x + 1.), f64::NAN)
            },
        };
        let rows = [
            transition(-9., End::Terminated),
            transition(11., End::Truncated),
        ];
        let groups = samples(&rows, 1, |f| Ok(View::Position.project(f)))?;
        let group = groups.first().ok_or("no examples")?;
        assert_eq!(group.len(), 2);
        assert!(group.iter().all(|(_, d)| *d == [1., 0., 0., 0.]));
        Ok(())
    }

    #[test]
    fn ridge_shrinks_action_offsets_but_they_cannot_separate_inputs() -> Result<()> {
        let head = |d| Head::fit(&[(input([0.; 4]), [d; 4])]);
        let heads = [head(2.)?, head(-4.)?];
        let predictions = predict::<8>(&heads, [1.; 4]);
        assert_eq!(predictions, predict::<8>(&heads, [-1.; 4]));
        for (x, y) in predictions
            .into_iter()
            .zip([1., 1., 1., 1., -2., -2., -2., -2.])
        {
            assert!((x - y).abs() < 1e-12);
        }
        Ok(())
    }
}
