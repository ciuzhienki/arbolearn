//! Grade candidate and reference checkpoints with one frozen Rust
//! planner. One independent fit contributes one observation, even if a
//! nondeterministic backend supplies several warm repetitions.

use super::*;
use errors::Losses;
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    budgets: Vec<u32>,
    panels: Vec<Panel>,
    // One shared transform for the entire comparison, outside training.
    policy_locality: Option<(usize, f32, f32)>,
    value_symmetry: Option<(f32, f32)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Panel {
    record: String,
    positions: Option<String>,
    candidate: Vec<String>,
    reference: Vec<String>,
}

fn path(base: &Path, name: &str) -> Result<String> {
    base.join(name)
        .into_os_string()
        .into_string()
        .map_err(|_| "expected UTF-8 path".into())
}

fn grade(record: &Record, weights: &[f32], budgets: &[u32]) -> Result<Losses> {
    let agent = record.learner(weights)?;
    let model = decisions::frozen(&agent)?;
    let mut losses = errors::quality(&model, &record.training, &record.test)?;
    for (budget, actions) in decisions::replay(&model, &record.test, budgets)? {
        let regrets = decisions::regrets(&record.test, &actions)?;
        let n = regrets.len() as f64;
        let mistakes = regrets.iter().filter(|&&r| r != 0).count() as f64 / n;
        let regret = regrets.iter().map(|&r| f64::from(r)).sum::<f64>() / n;
        if budget == 0 {
            if Some(&mistakes) != losses.get("test.mistakes")
                || Some(&regret) != losses.get("test.regret")
            {
                return Err("direct decisions disagree with the graded priors".into());
            }
        } else {
            losses.insert(format!("played.{budget}.mistakes"), mistakes);
            losses.insert(format!("played.{budget}.regret"), regret);
        }
    }
    if losses.values().any(|v| !v.is_finite()) {
        return Err("non-finite checkpoint loss".into());
    }
    Ok(losses)
}

#[derive(serde::Serialize)]
struct Pair {
    record: String,
    positions: Option<String>,
    train: usize,
    test: usize,
    candidate: Vec<Losses>,
    reference: Vec<Losses>,
}

// Preserve the weight of every warm repetition. A deterministic trainer
// often emits identical checkpoints. Only keep the most recent one so
// the memory required for the cache is independent of the repeat count.
#[derive(Default)]
struct Last {
    checkpoint: Option<(Vec<f32>, Losses)>,
}

impl Last {
    fn score(
        &mut self,
        weights: Vec<f32>,
        evaluate: impl FnOnce(&[f32]) -> Result<Losses>,
    ) -> Result<Losses> {
        if let Some((previous, losses)) = &self.checkpoint
            && weights
                .iter()
                .map(|w| w.to_bits())
                .eq(previous.iter().map(|w| w.to_bits()))
        {
            return Ok(losses.clone());
        }
        let losses = evaluate(&weights)?;
        self.checkpoint = Some((weights, losses.clone()));
        Ok(losses)
    }
}

// Detect a copied fit even if another timing run gave it a new name.
// Use the ordered training states, initial network and actual batch order.
// Exclude timings, learned parameters and evaluation panels.
fn fit_key(archive: &Archive<IgnoredAny, Vec<f32>>, record: &Record) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut key = DefaultHasher::new();
    (archive.width, archive.blocks).hash(&mut key);
    for row in &record.training {
        diagnosis::observation(row.root.state).hash(&mut key);
    }
    if let Some(weights) = &archive.weights {
        weights.len().hash(&mut key);
        for w in weights {
            w.to_bits().hash(&mut key);
        }
    } else {
        archive.metadata.get("init_seed").hash(&mut key);
    }
    for field in [
        "source",
        "augmentation",
        "policy_batches",
        "value_batches",
        "value_labels",
    ] {
        archive.metadata.get(field).hash(&mut key);
    }
    key.finish()
}

impl Panel {
    fn evaluate(
        self,
        base: &Path,
        budgets: &[u32],
        fits: &mut HashSet<u64>,
        heads: fit::Heads,
    ) -> Result<Pair> {
        let mut archive = serde_json::from_reader(input(&path(base, &self.record)?)?)?;
        let mut record = Record::take(&mut archive)?;
        diagnosis::distinct(&record.training)?;
        diagnosis::distinct(&record.test)?;
        if !fits.insert(fit_key(&archive, &record)) {
            return Err("repeated training inputs, group checkpoints in one panel".into());
        }
        drop(archive);
        if let Some(file) = &self.positions {
            let cases = corpus(serde_json::from_reader(input(&path(base, file)?)?)?)?;
            record.independent(&cases)?;
            record.test = cases;
        }
        let mut last = Last::default();
        let mut group = |names: &[String]| -> Result<Vec<Losses>> {
            names
                .iter()
                .map(|name| {
                    let weights: Vec<f32> = serde_json::from_reader(input(&path(base, name)?)?)?;
                    last.score(weights, |w| {
                        grade(&record, &heads.apply(record.config, w)?, budgets)
                    })
                })
                .collect()
        };
        Ok(Pair {
            record: self.record,
            positions: self.positions,
            train: record.training.len(),
            test: record.test.len(),
            candidate: group(&self.candidate)?,
            reference: group(&self.reference)?,
        })
    }
}

// Center on one observation so that a group of identical warm replays
// has exactly the same mean as a single checkpoint, including for rates
// whose denominators are not powers of two. Do not round genuine losses.
fn mean(values: &[f64]) -> f64 {
    let Some(&first) = values.first() else {
        return f64::NAN;
    };
    first + values.iter().map(|x| x - first).sum::<f64>() / values.len() as f64
}

fn scores(group: &[Losses], key: &str) -> Result<f64> {
    if group.is_empty() {
        return Err("missing checkpoint group".into());
    }
    let mut values: Vec<_> = group
        .iter()
        .map(|row| row.get(key).copied().ok_or("incomplete checkpoint metrics"))
        .collect::<std::result::Result<_, _>>()?;
    // The order of the same set of checkpoints on disk is immaterial.
    values.sort_unstable_by(f64::total_cmp);
    Ok(mean(&values))
}

fn summarize(pairs: &[Pair]) -> Result<(Value, bool)> {
    let first = pairs
        .first()
        .and_then(|p| p.candidate.first())
        .ok_or("missing fit")?;
    let mut metrics = serde_json::Map::new();
    let mut passed = true;
    for key in first.keys() {
        let mut native = Vec::new();
        let mut reference = Vec::new();
        let mut delta = Vec::new();
        for panel in pairs {
            let a = scores(&panel.candidate, key)?;
            let b = scores(&panel.reference, key)?;
            native.push(a);
            reference.push(b);
            delta.push(a - b);
        }
        let n = delta.len() as f64;
        let difference = mean(&delta);
        let se = (n > 1.).then(|| {
            (delta.iter().map(|v| (v - difference).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt()
        });
        if !difference.is_finite() || se.is_some_and(|v| !v.is_finite()) {
            return Err("non-finite paired metric".into());
        }
        let worse = delta.iter().filter(|&&v| v > 0.).count();
        passed &= worse == 0;
        metrics.insert(
            key.clone(),
            json!({
                "candidate":mean(&native),"reference":mean(&reference),"delta":difference,
                "paired_se":se,"worse":worse,"better":delta.iter().filter(|&&v|v<0.).count()
            }),
        );
    }
    Ok((Value::Object(metrics), passed))
}

// Check filesystem aliases before scoring the first network. A record
// reached by two paths still represents only one independent fit.
fn distinct(base: &Path, paths: impl IntoIterator<Item = impl AsRef<Path>>) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for name in paths {
        let file = base.join(name);
        if !seen.insert(file.canonicalize()?) {
            return Err(format!("duplicate input path {}", file.display()).into());
        }
    }
    Ok(())
}

impl Study {
    fn validate(&self) -> Result<fit::Heads> {
        let mut records = HashSet::new();
        let mut files = HashSet::new();
        if self.panels.is_empty()
            || self.budgets.is_empty()
            || self.budgets.contains(&0)
            || !self
                .budgets
                .iter()
                .zip(self.budgets.iter().skip(1))
                .all(|(a, b)| a < b)
        {
            return Err("need paired fits and strictly increasing positive budgets".into());
        }
        for panel in &self.panels {
            if !records.insert(&panel.record) {
                return Err("repeated record, group repetitions within a fit".into());
            }
            for group in [&panel.candidate, &panel.reference] {
                if group.is_empty() || group.iter().any(|file| !files.insert(file)) {
                    return Err("expected nonempty lists of distinct checkpoint paths".into());
                }
            }
        }
        Ok(fit::Heads {
            locality: self
                .policy_locality
                .map(|(radius, near, far)| arbolearn_burn::PolicyLocality::new(radius, near, far))
                .transpose()?,
            symmetry: self
                .value_symmetry
                .map(|(blend, gain)| arbolearn_burn::ValueSymmetry::new(blend, gain))
                .transpose()?,
        })
    }
}

pub(in super::super::super) fn compare(args: &[String]) -> Result<()> {
    let (manifest, strict) = match args {
        [path] => (path, false),
        [path, flag] if flag == "--require-no-worse" => (path, true),
        _ => return Err("usage: --paired-quality MANIFEST [--require-no-worse]".into()),
    };
    let study: Study = serde_json::from_reader(input(manifest)?)?;
    let heads = study.validate()?;
    let base = Path::new(manifest)
        .parent()
        .ok_or("missing manifest directory")?;
    distinct(base, study.panels.iter().map(|p| &p.record))?;
    distinct(
        base,
        study
            .panels
            .iter()
            .flat_map(|p| p.candidate.iter().chain(&p.reference)),
    )?;
    let mut panels = Vec::new();
    let mut fits = HashSet::new();
    for panel in study.panels {
        panels.push(panel.evaluate(base, &study.budgets, &mut fits, heads)?);
    }
    let (metrics, pass) = summarize(&panels)?;
    serde_json::to_writer(
        std::io::stdout().lock(),
        &json!({
            "budgets":study.budgets,"panels":panels,"metrics":metrics,"no_worse":pass,
            "policy_locality":study.policy_locality,
            "value_symmetry":study.value_symmetry
        }),
    )?;
    println!();
    if strict && !pass {
        return Err("candidate loss exceeds the reference in at least one fit".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_aliases_and_keep_all_identical_warm_repetitions() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        distinct(dir, ["Cargo.toml"])?;
        assert!(distinct(dir, ["Cargo.toml", "./Cargo.toml"]).is_err());
        let mut last = Last::default();
        let mut calls = 0;
        let mut score = |weights| {
            last.score(weights, |_| {
                calls += 1;
                Ok(Losses::from([("loss".into(), f64::from(calls))]))
            })
        };
        for (weights, expected) in [
            (vec![0.], 1.),
            (vec![0.], 1.),
            (vec![-0.], 2.),
            (vec![-0., 1.], 3.),
        ] {
            assert_eq!(score(weights)?.get("loss"), Some(&expected));
        }
        assert_eq!(calls, 3);
        Ok(())
    }

    #[test]
    fn repeating_a_rate_does_not_create_a_loss() -> Result<()> {
        let rate = 170. / 744.;
        let (metrics, passed) = summarize(&[sample(&[rate], &[rate; 9])])?;
        assert!(passed);
        assert_eq!(metrics.pointer("/regret/delta"), Some(&json!(0.)));
        let forward = [0.01, 0.007, 0.00231, 0.0001, 0.0002];
        let mut reverse = forward;
        reverse.reverse();
        let (metrics, passed) = summarize(&[sample(&forward, &reverse)])?;
        assert!(passed);
        assert_eq!(metrics.pointer("/regret/delta"), Some(&json!(0.)));
        let worse = f64::from_bits(rate.to_bits() + 1);
        assert!(!summarize(&[sample(&[worse], &[rate; 9])])?.1);
        Ok(())
    }

    fn sample(a: &[f64], b: &[f64]) -> Pair {
        let group = |values: &[f64]| {
            values
                .iter()
                .map(|&v| Losses::from([("regret".into(), v)]))
                .collect()
        };
        Pair {
            record: "train.json".into(),
            positions: None,
            train: 32,
            test: 8,
            candidate: group(a),
            reference: group(b),
        }
    }

    #[test]
    fn warm_repeats_share_one_vote_and_a_mean_win_can_hide_a_loss() -> Result<()> {
        let a = sample(&[0.1], &[0.25, 0.5, 0.75]);
        let b = sample(&[0.6, 0.8], &[0.5]);
        let (report, pass) = summarize(&[a, b])?;
        let metric = report.get("regret").ok_or("missing metric")?;
        assert!(!pass);
        assert_eq!(metric.get("worse"), Some(&json!(1)));
        assert_eq!(metric.get("better"), Some(&json!(1)));
        for (key, target) in [
            ("candidate", 0.4),
            ("reference", 0.5),
            ("delta", -0.1),
            ("paired_se", 0.3),
        ] {
            let measured = metric
                .get(key)
                .and_then(Value::as_f64)
                .ok_or("missing summary")?;
            assert!((measured - target).abs() < 1e-14);
        }
        let (single, tie) = summarize(&[sample(&[0.25], &[0.25])])?;
        assert!(tie);
        assert_eq!(single.pointer("/regret/paired_se"), Some(&Value::Null));
        assert!(summarize(&[sample(&[], &[0.])]).is_err());
        Ok(())
    }

    #[test]
    fn validate_pairing_before_running_search() -> Result<()> {
        let spec = json!({"record":"a","candidate":["c"],"reference":["r1","r2"]});
        let mut study: Study = serde_json::from_value(json!({"budgets":[1,2],"panels":[spec]}))?;
        assert_eq!(study.validate()?, fit::Heads::default());
        study.value_symmetry = Some((1.25, 1.));
        assert!(study.validate().is_err());
        study.value_symmetry = Some((0.25, 0.875));
        assert_eq!(
            study.validate()?.symmetry,
            Some(arbolearn_burn::ValueSymmetry::new(0.25, 0.875)?)
        );
        study.policy_locality = Some((1, -0.1, 1.));
        assert!(study.validate().is_err());
        study.policy_locality = Some((1, 2., 0.9));
        assert_eq!(
            study.validate()?.locality,
            Some(arbolearn_burn::PolicyLocality::new(1, 2., 0.9)?)
        );
        let duplicate = json!({"record":"a","candidate":["c"],"reference":["c"]});
        let bad: Study = serde_json::from_value(json!({"budgets":[1],"panels":[duplicate]}))?;
        assert!(bad.validate().is_err());
        for bad in [vec![], vec![0], vec![1, 1], vec![2, 1]] {
            study.budgets = bad;
            assert!(study.validate().is_err());
        }
        study.budgets = vec![8];
        study.panels.push(serde_json::from_value(spec)?);
        assert!(study.validate().is_err());
        let panel = study.panels.last_mut().ok_or("no panel")?;
        panel.record = "b".into();
        panel.candidate.push("c".into());
        assert!(study.validate().is_err());
        Ok(())
    }

    #[test]
    fn quality_grades_the_same_moves_as_independent_replay() -> Result<()> {
        let cases = dataset(36, 2725)?;
        let rows = cases
            .iter()
            .map(|case| json!({"moves":case.history,"values":case.outcomes}))
            .collect::<Vec<_>>();
        let weights = ResidualNet::new(config(4, 0), &default_device(), SEED)?.export()?;
        let mut archive = serde_json::from_value(
            json!({"width":4,"blocks":0,"holdout":4,"positions":rows,"final":weights,"weights":weights,"ms":[9.]}),
        )?;
        let record = Record::take(&mut archive)?;
        let key = fit_key(&archive, &record);
        archive.metadata = json!({"ms":[11.]});
        assert_eq!(key, fit_key(&archive, &record));
        archive.metadata = json!({"policy_batches":[[1,2]]});
        assert_ne!(key, fit_key(&archive, &record));
        archive.metadata = json!({});
        archive.weights.as_mut().ok_or("missing weights")?.reverse();
        assert_ne!(key, fit_key(&archive, &record));
        let stats = grade(&record, &weights, &[2, 4])?;
        assert_eq!(stats.len(), 17);
        assert!(stats.contains_key("depth1.regret"));
        assert!(stats.contains_key("child.value_mse"));
        let agent = record.learner(&weights)?;
        for (budget, actions) in
            decisions::replay(&decisions::frozen(&agent)?, &record.test, &[2, 4])?
        {
            let losses = decisions::regrets(&record.test, &actions)?;
            let key = if budget == 0 {
                "test.regret".to_owned()
            } else {
                format!("played.{budget}.regret")
            };
            assert_eq!(
                stats.get(&key),
                Some(&(f64::from(losses.iter().sum::<i32>()) / 4.))
            );
        }
        assert!(grade(&record, &[], &[1]).is_err());
        Ok(())
    }
}
