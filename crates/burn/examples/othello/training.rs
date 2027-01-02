//! Train on the comparison corpus with Burn. A complete record of the starting parameters, batches and labels lets a second trainer repeat the same optimization.

use super::*;
use arbolearn::game::Utility;
use arbolearn_burn::{
    Device,
    planning::{PolicySample, ValueSample},
};

#[path = "training/options.rs"]
mod options;
#[path = "training/order.rs"]
mod order;
use order::Sampling;
#[path = "training/views.rs"]
mod views;
use views::Augmentation;
#[path = "training/search.rs"]
mod search;
pub(super) use search::train_search;
#[path = "training/fit.rs"]
mod fit;
#[path = "training/profile.rs"]
mod profile;
#[path = "training/replay.rs"]
mod replay;
#[cfg(all(feature = "cuda-fast", feature = "resident"))]
pub(super) use replay::resident_search;
#[cfg(feature = "profile-rolling")]
pub(super) use replay::student_training;
pub(super) use replay::{
    audit, audit_gradient, distill, paired_quality, refit, run as replay, sweep, trace,
};
#[path = "training/errors.rs"]
mod errors;
pub(super) use errors::report as report_errors;
#[path = "training/export.rs"]
mod export;
#[path = "training/value_roots.rs"]
mod value_roots;
use serde_json::Value;
#[cfg(test)]
use serde_json::json;
use std::time::Instant;
use value_roots::ValueRoots;

const BATCH: usize = 32;
const SEED: u64 = 2026;
const RATE: f64 = 0.001;

// Large records contain several copies of the parameters. Keep the parser and formatter off the single-byte file I/O path.
fn input(path: &str) -> std::io::Result<impl std::io::Read> {
    Ok(std::io::BufReader::with_capacity(
        64 * 1024,
        std::fs::File::open(path)?,
    ))
}

fn write_json(data: &impl serde::Serialize) -> Result<()> {
    use std::io::Write;
    let mut out = std::io::BufWriter::with_capacity(64 * 1024, std::io::stdout().lock());
    serde_json::to_writer(&mut out, data)?;
    out.flush()?;
    Ok(())
}

#[derive(Clone, serde::Deserialize, serde::Serialize)]
struct History {
    moves: Vec<Move>,
    values: Vec<(Move, i32)>,
}

fn validate_history(row: &History) -> Result<Othello> {
    let History {
        moves,
        values: scores,
    } = row;
    let mut state = Othello::new();
    let mut legal = Vec::new();
    for &action in moves {
        legal.clear();
        state.legal_moves(&mut legal);
        if !legal.contains(&action) {
            return Err("illegal history move".into());
        }
        state.play(action);
    }
    legal.clear();
    state.legal_moves(&mut legal);
    if !legal.iter().copied().eq(scores.iter().map(|p| p.0))
        || scores.iter().any(|&(_, value)| !(-1..=1).contains(&value))
    {
        return Err("expected every legal move in slot order with its win, draw or loss".into());
    }
    Ok(state)
}

fn position(row: History) -> Result<Case> {
    let state = validate_history(&row)?;
    Case::from_scores(state, row.moves, row.values)
        .ok_or_else(|| "no decision with distinct outcomes".into())
}

fn corpus(rows: Vec<History>) -> Result<Vec<Case>> {
    read_cases(rows, position)
}

fn value_panel(rows: Vec<History>) -> Result<Vec<Case>> {
    read_cases(rows, |row| {
        let state = validate_history(&row)?;
        Case::solved(state, row.moves, row.values)
            .ok_or_else(|| "need at least two legal actions".into())
    })
}

fn read_cases(rows: Vec<History>, parse: impl Fn(History) -> Result<Case>) -> Result<Vec<Case>> {
    let mut seen = HashSet::new();
    rows.into_iter()
        .enumerate()
        .map(|(i, row)| {
            let case = parse(row).map_err(|e| format!("position {i}: {e}"))?;
            let b = case.root.state;
            if !seen.insert((b.own(), b.opp())) {
                return Err(format!("duplicate observation at position {i}").into());
            }
            Ok(case)
        })
        .collect()
}

struct MiniBatch<'a> {
    policy: Vec<PolicySample<'a, Othello>>,
    values: Option<Vec<ValueSample<'a, Othello>>>,
}

struct Schedule {
    policy: Vec<[usize; BATCH]>,
    value: Vec<[usize; BATCH]>,
    examples: Vec<(Othello, ZeroSum)>,
    sampling: Sampling,
    shuffle_seed: Option<u64>,
    augment: Augmentation,
    value_positions: Option<Vec<History>>,
}

impl Schedule {
    #[cfg(test)]
    fn new(cases: &[Case], holdout: usize, epochs: usize, source: &str) -> Result<Self> {
        let n = cases.len().checked_sub(holdout).ok_or("invalid holdout")?;
        let (train, test) = cases.split_at(n);
        Self::from_split(train, test, epochs, source)
    }

    #[cfg(test)]
    fn from_split(train: &[Case], test: &[Case], epochs: usize, source: &str) -> Result<Self> {
        Self::shuffled(train, test, epochs, source, None)
    }

    fn shuffled(
        train: &[Case],
        test: &[Case],
        epochs: usize,
        source: &str,
        shuffle_seed: Option<u64>,
    ) -> Result<Self> {
        let n = train.len();
        if test.is_empty() || n < BATCH || epochs == 0 {
            return Err(
                "need a test set, at least one training batch and a positive epoch count".into(),
            );
        }
        let (children, _) = diagnosis::check_split(train, test)?;
        let sampling = Sampling::parse(source)?;
        // Use each root's backed-up return and the return on every legal edge once per sweep. A transposition reached through multiple moves still has one example per edge.
        let examples = if matches!(sampling, Sampling::Roots | Sampling::Tree) {
            let branches = if sampling == Sampling::Tree {
                children
            } else {
                Vec::new()
            };
            let mut combined = Vec::with_capacity(n + branches.len());
            for c in train {
                combined.push((
                    c.root.state,
                    c.target.info.value.ok_or("missing solved value")?,
                ));
            }
            combined.extend(branches);
            combined
        } else {
            children
        };
        let total = n.checked_mul(epochs).ok_or("too many epochs")?;
        let steps = total / BATCH;
        // Old records used one stream, so extending the policy schedule changed the first draw for values. Fork explicitly before drawing either order to compare prefixes across horizons.
        let mut rng = Rng::new(shuffle_seed.unwrap_or(SEED));
        let independent = shuffle_seed.map(|_| rng.fork());
        let policy = order::batches(n, steps, None, &mut rng)?;
        let mut rng = independent.unwrap_or(rng);
        let value = match sampling {
            Sampling::Roots => policy.clone(),
            Sampling::Children | Sampling::Tree => {
                order::batches(examples.len(), steps, None, &mut rng)?
            }
            Sampling::Stratified => order::stratified(&examples, steps, &mut rng)?,
            Sampling::Siblings => order::siblings(train, examples.len(), steps, &mut rng)?,
            Sampling::Rounds => order::batches(examples.len(), steps, Some(train), &mut rng)?,
        };
        Ok(Self {
            policy,
            value,
            examples,
            sampling,
            shuffle_seed,
            augment: Augmentation::Off,
            value_positions: None,
        })
    }

    fn labels<'a>(&'a self, cases: &'a [Case], i: usize) -> Result<MiniBatch<'a>> {
        let policy = self
            .policy
            .get(i)
            .ok_or("missing policy batch")?
            .iter()
            .map(|&j| {
                let row = cases.get(j).ok_or("unknown policy")?;
                Ok((&row.root, &row.target.info))
            })
            .collect::<Result<Vec<_>>>()?;
        let values = if self.sampling != Sampling::Roots || self.value_positions.is_some() {
            Some(
                self.value
                    .get(i)
                    .ok_or("missing value batch")?
                    .iter()
                    .map(|&j| {
                        let (obs, v) = self.examples.get(j).ok_or("unknown value")?;
                        Ok((obs, *v))
                    })
                    .collect::<Result<Vec<_>>>()?,
            )
        } else {
            None
        };
        Ok(MiniBatch { policy, values })
    }

    // Transform at the last boundary before encoding. Search and grading always see the actual positions. This also maps teacher policies created after the original labels were recorded.
    fn with_labels<R>(
        &self,
        cases: &[Case],
        i: usize,
        use_batch: impl FnOnce(MiniBatch<'_>) -> Result<R>,
    ) -> Result<R> {
        let labels = self.labels(cases, i)?;
        let Some([policy_maps, value_maps]) = self.augment.maps(i)? else {
            return use_batch(labels);
        };
        let policy = labels
            .policy
            .into_iter()
            .zip(policy_maps)
            .map(|((root, info), map)| {
                let root = Discrete {
                    state: map.apply(root.state),
                    actions: root.actions.iter().map(|&a| map.action(a)).collect(),
                };
                (root, info.clone().map_actions(|a| map.action(a)))
            })
            .collect::<Vec<_>>();
        let values = labels.values.map(|examples| {
            examples
                .into_iter()
                .zip(value_maps)
                .map(|((obs, v), map)| (map.apply(*obs), v))
                .collect::<Vec<_>>()
        });
        use_batch(MiniBatch {
            policy: policy.iter().map(|(o, y)| (o, y)).collect(),
            values: values
                .as_ref()
                .map(|items| items.iter().map(|(o, v)| (o, *v)).collect()),
        })
    }

    #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
    fn pack<'a>(
        &self,
        agent: &'a Agent,
        cases: &[Case],
        count: usize,
        root_weight: Option<f32>,
    ) -> Result<arbolearn_burn::planning::Distillation<'a, Planes>> {
        let mut packed = agent.distillation();
        for i in 0..count {
            self.with_labels(cases, i, |labels| {
                if let Some(w) = root_weight {
                    let values = labels
                        .values
                        .as_deref()
                        .ok_or("a root value weight needs separate value examples")?;
                    packed.push_mixed_targets(&labels.policy, values, w)?;
                } else {
                    packed.push_targets(&labels.policy, labels.values.as_deref())?;
                }
                Ok(())
            })?;
        }
        Ok(packed)
    }

    fn step(&self, agent: &mut Agent, cases: &[Case], i: usize) -> Result<f32> {
        self.with_labels(cases, i, |labels| {
            Ok(agent.update_targets(&labels.policy, labels.values.as_deref())?)
        })
    }
}

fn sync(device: &Device) -> Result<()> {
    device
        .sync()
        .map_err(|_| "training synchronization failed".into())
}

struct Measured {
    trainer: &'static str,
    first: Vec<f32>,
    weights: Vec<f32>,
    losses: Vec<f32>,
    times: Vec<f64>,
    preparation: f64,
    spread: Option<f32>,
    filter: Option<&'static str>,
}

impl Measured {
    // JSON encodes non-finite floats as null. Reject them before publishing a training record.
    fn check_finite(&self) -> Result<()> {
        if self
            .first
            .iter()
            .chain(&self.weights)
            .chain(&self.losses)
            .any(|v| !v.is_finite())
            || self.spread.is_some_and(|v| !v.is_finite())
        {
            return Err("non-finite training result".into());
        }
        Ok(())
    }
}

pub(super) fn run(args: &[String], mode: &str) -> Result<()> {
    let [
        file,
        holdout,
        width,
        blocks,
        epochs,
        source,
        repeats,
        options @ ..,
    ] = args
    else {
        return Err(
            "usage: --benchmark-training PATH HOLDOUT WIDTH BLOCKS EPOCHS roots|children|tree|rounds|stratified|siblings REPEATS [--value-roots PATH] [--d4 | --d4-cycle | --d4-balanced | --d4-alternate] [--init-seed N] [--shuffle-seed N]"
                .into(),
        );
    };
    let controls = options::parse(options, mode == "--benchmark-packed")?;
    let init_seed = controls.init_seed;
    let math = controls.math;
    let holdout = holdout.parse::<usize>()?;
    let config = config(width.parse()?, blocks.parse()?);
    let repeats = repeats.parse::<usize>()?;
    if repeats == 0 {
        return Err("include at least one warm run".into());
    }
    let cases = corpus(serde_json::from_reader(input(file)?)?)?;
    let n = cases.len().checked_sub(holdout).ok_or("invalid holdout")?;
    let (train, test) = cases.split_at(n);
    let schedule = controls.schedule(train, test, epochs.parse()?, source)?;
    let device = default_device();
    let weights = ResidualNet::new(config, &device, init_seed)?.export()?;
    let fit = fit::Fit {
        config,
        weights: &weights,
        schedule: &schedule,
        cases: &cases,
    };
    if mode == "--profile-training" {
        return profile::compare(
            || fit.initialize(&device),
            &device,
            &cases,
            &schedule,
            repeats,
        );
    }
    let run = fit.measure(&device, repeats, mode == "--benchmark-packed", math)?;
    run.check_finite()?;
    let model = ResidualNet::from_weights(config, &run.weights, &device)?;
    let agent = PolicyValue::for_mover(model, Planes, &device, RATE)?;
    direct(&agent.evaluator(), test, run.trainer)?;
    write_json(&export::Record {
        init_seed,
        fit,
        run,
        holdout,
        math: math.unwrap_or("fma"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(case: &Case) -> History {
        History {
            moves: case.history.clone(),
            values: case.outcomes.clone(),
        }
    }

    #[test]
    fn corpus_replays_histories_before_accepting_scores() -> Result<()> {
        let cases = dataset(1, 2718)?;
        let a = cases.first().ok_or("missing example")?;
        assert_eq!(position(sample(a))?.root.state, a.root.state);
        assert!(corpus(vec![sample(a), sample(a)]).is_err());
        for row in [
            json!({}),
            json!({"moves":[255], "values":a.outcomes}),
            json!({"moves":a.history, "values":[]}),
            json!({"moves":a.history, "values":[[PASS,2]]}),
        ] {
            assert!(
                serde_json::from_value(row)
                    .ok()
                    .is_none_or(|history| position(history).is_err())
            );
        }
        Ok(())
    }

    #[test]
    fn schedules_respect_holdout_and_pair_values_in_mover_coordinates() -> Result<()> {
        let cases = dataset(36, 2718)?;
        let roots = Schedule::new(&cases, 4, 2, "roots")?;
        assert_eq!(roots.policy, roots.value);
        let children = Schedule::new(&cases, 4, 2, "children")?;
        assert_eq!(children.policy, roots.policy);
        for batch in &children.policy {
            assert_eq!(
                batch.iter().copied().collect::<HashSet<_>>(),
                (0..32).collect()
            );
        }
        let case = cases.first().ok_or("missing example")?;
        for ((state, value), (_, score)) in children.examples.iter().zip(&case.outcomes) {
            assert_eq!(value.of(state.to_move()), -f64::from(*score));
        }
        for (n, epochs, source) in [
            (0, 1, "roots"),
            (40, 1, "roots"),
            (5, 1, "roots"),
            (1, 0, "roots"),
            (1, 1, "bad"),
        ] {
            assert!(Schedule::new(&cases, n, epochs, source).is_err());
        }
        Ok(())
    }
}
