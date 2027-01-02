# Center the Fallback Action

Keep raw and adjusted estimates from the same validation trajectory. Apply the [layout patch](layouts.md) before this one. Follow the [reproduction steps](README.md) in a disposable source copy.

```diff
--- a/examples/options.rs
+++ b/examples/options.rs
@@ -93,6 +93,7 @@
         Some("--observed") => return observed::run(&skills, observed::Panel::Development),
         Some("--held-out") => return observed::run(&skills, observed::Panel::HeldOut),
         Some("--refits") => return observed::run(&skills, observed::Panel::Refits),
+        Some("--variance") => return observed::run(&skills, observed::Panel::Variance),
         Some("--oracle") => return observed::run(&skills, observed::Panel::Oracle),
         Some("--confirmation") => return observed::run(&skills, observed::Panel::Confirmation),
         Some("--attribution") => {
@@ -118,7 +119,7 @@
         None => {}
         _ => {
             return Err(
-                "options [--observed | --held-out | --refits | --oracle | --confirmation | --attribution | (--estimate-mc | --estimate-model) [--timing]]".into(),
+                "options [--observed | --held-out | --refits | --oracle | --variance | --confirmation | --attribution | (--estimate-mc | --estimate-model) [--timing]]".into(),
             );
         }
     }
--- a/examples/options/adapt.rs
+++ b/examples/options/adapt.rs
@@ -65,6 +65,17 @@
     preferred: Option<usize>,
     seed: u64,
 ) -> Result<Score> {
+    Ok(rollout_with(task, library, preferred, seed, |_, _, _, _| Ok(0.))?.0)
+}
+
+pub(super) fn rollout_with(
+    task: &impl Target,
+    library: &Skills<usize>,
+    preferred: Option<usize>,
+    seed: u64,
+    mut center: impl FnMut(usize, usize, &[usize], usize) -> Result<f64>,
+) -> Result<(Score, f64)> {
+    let mut correction = 0.;
     let mut stream = Rng::new(seed);
     let mut policy = stream.fork();
     let mut dynamics = stream.fork();
@@ -82,11 +93,15 @@
             .iter()
             .take_while(|a| !library.entries().iter().any(|p| p.id == **a))
             .count();
+        let selected = preferred.filter(|a| state.actions.contains(a));
+        let primitives = state.actions.get(..count).ok_or("primitive menu")?;
         let slot = policy.clone().index(count).ok_or("no primitive")?;
-        let fallback = *state.actions.get(slot).ok_or("primitive slot")?;
-        let choice = preferred
-            .filter(|a| state.actions.contains(a))
-            .unwrap_or(fallback);
+        let fallback = *primitives.get(slot).ok_or("primitive slot")?;
+        // The preferred action is chosen independently of the uniform draw. Include the current action even when its outcome will end the episode.
+        if selected.is_none() {
+            correction += discount * center(score.steps, state.state, primitives, fallback)?;
+        }
+        let choice = selected.unwrap_or(fallback);
         let step = env.step(&choice, &mut dynamics)?;
         assert!(env.elapsed() <= LIMIT);
         let info = env.last().ok_or("duration")?;
@@ -100,7 +115,7 @@
         score.value += discount * step.reward;
         discount *= step.backup(GAMMA).discount;
         if step.end.done() {
-            return Ok(score);
+            return Ok((score, correction));
         }
         state = step.observation;
     }
@@ -118,6 +133,18 @@
     pub se: f64,
     pub nominate: f64,
     pub confirm: f64,
+}
+
+impl Evidence {
+    pub(super) fn from_pairs(id: usize, differences: &[f64]) -> Result<Self> {
+        let (nominate, confirm) = differences.split_at(differences.len() / 2);
+        Ok(Self {
+            branch: Branch::from_returns(id, differences)?,
+            se: paired::estimate(differences).1,
+            nominate: Branch::from_returns((), nominate)?.value,
+            confirm: Branch::from_returns((), confirm)?.value,
+        })
+    }
 }

 impl<'a, E: Target> Validation<'a, E> {
@@ -140,13 +167,7 @@
                     Ok(candidate.value - baseline)
                 })
                 .collect::<Result<Vec<_>>>()?;
-            let (nominate, confirm) = differences.split_at(differences.len() / 2);
-            scores.push(Evidence {
-                branch: Branch::from_returns(skill.id, &differences)?,
-                se: paired::estimate(&differences).1,
-                nominate: Branch::from_returns((), nominate)?.value,
-                confirm: Branch::from_returns((), confirm)?.value,
-            });
+            scores.push(Evidence::from_pairs(skill.id, &differences)?);
             Ok(differences)
         })?;
         Ok((checked, scores))
--- a/examples/options/observed.rs
+++ b/examples/options/observed.rs
@@ -30,8 +30,12 @@
 #[cfg(test)]
 #[path = "observed/replay.rs"]
 mod replay;
+#[path = "observed/rows.rs"]
+mod rows;
 #[path = "observed/selection.rs"]
 mod selection;
+#[path = "observed/variance.rs"]
+mod variance;

 const EPISODES: u64 = 4_096;
 const EVALUATIONS: usize = 1_024;
@@ -146,7 +150,7 @@
     let start = Instant::now();
     let mut fit = matches!(
         report.panel,
-        Panel::Estimate { model: true, .. } | Panel::Attribution { model: true }
+        Panel::Estimate { model: true, .. } | Panel::Attribution { model: true } | Panel::Variance
     )
     .then(|| Empirical::new(states, 4))
     .transpose()?;
@@ -172,6 +176,32 @@
         }
     }
     let validation = first + 10_000;
+    if matches!(report.panel, Panel::Variance) {
+        let fit = fit.as_ref().ok_or("missing training model")?;
+        let missing = fit.missing().count();
+        let snapshot = if missing == 0 {
+            Some(fit.snapshot(samples.start.ok_or("empty log")?)?)
+        } else {
+            None
+        };
+        let ([control, adjusted], skipped) =
+            variance::evaluate(task, source, &local, validation, snapshot.as_ref())?;
+        let scorer = model()?;
+        let uniform = scorer.value(None)?;
+        let initial = scorer.value(Some(source))? - uniform;
+        let adapted = scorer.value(Some(&local))? - uniform;
+        let starts = local.entries().first().map_or(0, |p| p.starts.len());
+        for (label, pick) in [("control", control), ("adjusted", adjusted)] {
+            write!(
+                report.out,
+                "{label},{skipped},{},{},{missing},{starts},",
+                samples.steps,
+                fit.outcome_count()
+            )?;
+            pick.report(name, first, uniform, initial, adapted, report)?;
+        }
+        return Ok(());
+    }
     let test = first + 20_000;
     let screen = Validation::new(task, validation)?;
     let (selected, direct) = screen.check(source)?;
@@ -293,6 +323,7 @@
     Refits,
     Oracle,
     Confirmation,
+    Variance,
     Attribution { model: bool },
     Estimate { model: bool, timing: bool },
 }
@@ -312,7 +343,10 @@
     if source.entries().len() != 1 {
         return Err("this transfer comparison requires one source skill".into());
     }
-    if matches!(report.panel, Panel::Estimate { .. }) {
+    if matches!(report.panel, Panel::Variance) {
+        write!(report.out, "method,unsupported,")?;
+    }
+    if matches!(report.panel, Panel::Estimate { .. } | Panel::Variance) {
         write!(report.out, "training_steps,outcomes,missing,starts,")?;
     }
     match report.panel {
@@ -321,7 +355,7 @@
             "task,collection_seed,selected_policy,uniform,source_delta,observed_delta,selected_delta"
         ),
         Panel::Estimate { timing: true, .. } => writeln!(report.out, "task,collection_seed,fit_ns"),
-        Panel::Confirmation | Panel::Estimate { timing: false, .. } => writeln!(
+        Panel::Confirmation | Panel::Estimate { timing: false, .. } | Panel::Variance => writeln!(
             report.out,
             "task,collection_seed,selected_policy,uniform,source_delta,observed_delta,selected_delta,lower,lower_delta,proposal,split,split_delta,source_mean,source_se,source_first,source_second,observed_mean,observed_se,observed_first,observed_second"
         ),
@@ -345,11 +379,24 @@
         Panel::Refits => 13..21,
         Panel::Oracle => 11..21,
         Panel::Confirmation => 21..29,
+        Panel::Variance => 29..77,
         Panel::Attribution { model: false } => 11..29,
         Panel::Estimate { .. } | Panel::Attribution { model: true } => 29..37,
     };
     for index in panels {
-        measure(source, index * 100_000, index != 11, report)?;
+        if matches!(report.panel, Panel::Variance) && index >= 61 {
+            rows::measure(source, index * 100_000, report)?;
+            if index >= 69 {
+                let mut dry = Report {
+                    panel: report.panel,
+                    include: &|task, _| task.starts_with("dry-"),
+                    out: report.out,
+                };
+                measure(source, index * 100_000, true, &mut dry)?;
+            }
+        } else {
+            measure(source, index * 100_000, index != 11, report)?;
+        }
     }
     Ok(())
 }
--- a/examples/options/observed/selection.rs
+++ b/examples/options/observed/selection.rs
@@ -73,7 +73,10 @@
             self.mean,
             delta(self.mean)?
         )?;
-        if matches!(report.panel, Panel::Confirmation | Panel::Estimate { .. }) {
+        if matches!(
+            report.panel,
+            Panel::Confirmation | Panel::Estimate { .. } | Panel::Variance
+        ) {
             write!(
                 report.out,
                 ",{},{},{},{},{}",
--- /dev/null
+++ b/examples/options/observed/variance.rs
@@ -0,0 +1,172 @@
+//! Center the uniform fallback draw on the same data used to propose the skill.
+//! The actions and transitions are identical in the two validation estimates.
+
+use super::{Evidence, GAMMA, LIMIT, Result, Rule, Skills, Target, View, selection};
+use crate::adapt::rollout_with;
+use arbolearn::rl::{ActionEvaluator, ActionQuery, mdp::Mdp};
+
+type Row = Vec<(usize, f64)>;
+
+struct Table {
+    layers: Vec<Vec<Row>>,
+}
+
+impl Table {
+    fn new(model: &Mdp) -> Result<Self> {
+        let menus = (0..model.states())
+            .map(|s| View::new(s, model.legal(s).unwrap_or_default()))
+            .collect::<Vec<_>>();
+        let queries = menus
+            .iter()
+            .flat_map(|observation| {
+                observation.actions.iter().map(move |a| ActionQuery {
+                    observation,
+                    action: Some(a),
+                    seed: 0,
+                })
+            })
+            .collect::<Vec<_>>();
+        let mut layers = Vec::with_capacity(LIMIT);
+        for mut policy in model.countdown(GAMMA, LIMIT, Rule::EpsilonGreedy(1.), None)? {
+            let values = policy.evaluate_actions(&queries)?;
+            if queries.len() != values.len() {
+                return Err("missing primitive estimate".into());
+            }
+            let mut layer = vec![Row::new(); model.states()];
+            for (query, estimate) in queries.iter().zip(values) {
+                let row = layer
+                    .get_mut(query.observation.state)
+                    .ok_or("unknown state")?;
+                let action = *query.action.ok_or("missing action")?;
+                row.push((action, estimate.q - estimate.value));
+            }
+            layers.push(layer);
+        }
+        // On the first decision the full primitive horizon remains.
+        layers.reverse();
+        Ok(Self { layers })
+    }
+
+    fn get(&self, elapsed: usize, state: usize, legal: &[usize], action: usize) -> Option<f64> {
+        let row = self.layers.get(elapsed)?.get(state)?;
+        // Support must be known for the entire menu before conditioning on the draw.
+        if row.len() != legal.len() || !row.iter().all(|(a, _)| legal.contains(a)) {
+            return None;
+        }
+        row.iter()
+            .find_map(|&(a, value)| (a == action).then_some(value))
+    }
+}
+
+pub(super) fn evaluate(
+    task: &impl Target,
+    source: &Skills<usize>,
+    local: &Skills<usize>,
+    first: u64,
+    fit: Option<&Mdp>,
+) -> Result<([selection::Choice; 2], usize)> {
+    let id = source.entries().first().ok_or("no source skill")?.id;
+    let table = fit.map(Table::new).transpose()?;
+    let mut skipped = 0;
+    let mut sample = |skills: &Skills<usize>, chosen, seed| -> Result<_> {
+        let (row, adjustment) =
+            rollout_with(task, skills, chosen, seed, |t, state, menu, action| {
+                if menu.len() != 4 {
+                    return Err("expected four uniform primitive slots".into());
+                }
+                let Some(table) = &table else {
+                    return Ok(0.);
+                };
+                if let Some(effect) = table.get(t, state, menu, action) {
+                    return Ok(effect);
+                }
+                skipped += 1;
+                Ok(0.)
+            })?;
+        Ok((row.value, adjustment))
+    };
+    let empty = Skills::discover(&[], [])?;
+    let baseline = (first..first + 256)
+        .map(|seed| Ok((seed, sample(&empty, None, seed)?)))
+        .collect::<Result<Vec<_>>>()?;
+    let mut assess = |policy: &Skills<usize>| -> Result<[Vec<Evidence>; 2]> {
+        if policy.entries().is_empty() {
+            return Ok([Vec::new(), Vec::new()]);
+        }
+        let mut raw = Vec::with_capacity(baseline.len());
+        let mut adjusted = Vec::with_capacity(baseline.len());
+        for &(seed, (reference, shift)) in &baseline {
+            let (value, correction) = sample(policy, Some(id), seed)?;
+            let delta = value - reference;
+            raw.push(delta);
+            adjusted.push(delta - (correction - shift));
+        }
+        Ok([
+            vec![Evidence::from_pairs(id, &raw)?],
+            vec![Evidence::from_pairs(id, &adjusted)?],
+        ])
+    };
+    let [direct, corrected_direct] = assess(source)?;
+    let [observed, corrected_observed] = assess(local)?;
+    let control = selection::select(id, &direct, &observed)?;
+    let adjusted = selection::select(id, &corrected_direct, &corrected_observed)?;
+    Ok(([control, adjusted], skipped))
+}
+
+#[test]
+fn variance_correction_sums_to_zero_and_requires_full_support() -> Result<()> {
+    use arbolearn::rl::mdp::Branch;
+    let model = Mdp::new(
+        0,
+        vec![
+            [-3., -1., 1., 3.]
+                .map(|r| vec![Branch::new(1., 1, r)])
+                .to_vec(),
+            vec![Vec::new(); 4],
+        ],
+    )?;
+    let table = Table::new(&model)?;
+    for menu in [[0, 1, 2, 3], [3, 1, 2, 0]] {
+        for t in [0, LIMIT - 1] {
+            let mut sum = 0.;
+            for a in menu {
+                let effect = table.get(t, 0, &menu, a).ok_or("missing term")?;
+                assert_eq!(effect, 2. * a as f64 - 3.);
+                sum += effect;
+            }
+            assert_eq!(sum, 0.);
+        }
+    }
+    for a in [0, 1, 2, 7] {
+        assert_eq!(table.get(0, 0, &[0, 1, 2, 7], a), None);
+    }
+    assert_eq!(table.get(LIMIT, 0, &[0, 1, 2, 3], 1), None);
+    Ok(())
+}
+
+#[test]
+fn variance_correction_skips_option_draws_and_counts_the_last_action() -> Result<()> {
+    use super::{CORRIDOR, FrozenLake};
+    let (source, _, _) = crate::discover()?;
+    let lane = FrozenLake::new(&[CORRIDOR], 1., LIMIT)?;
+    let id = source.entries().first().ok_or("missing skill")?.id;
+    let (row, adjustment) = rollout_with(&lane, &source, Some(id), 42, |_, _, _, _| {
+        Err("correction on a displaced action".into())
+    })?;
+    assert_eq!((row.steps, row.decisions, adjustment), (11, 1, 0.));
+    let terminal = FrozenLake::new(&["HGH", "HSH", "HHH"], 1., LIMIT)?;
+    let (last, shift) = rollout_with(&terminal, &source, None, 42, |_, _, _, _| Ok(1.))?;
+    assert_eq!((last.steps, shift), (1, 1.));
+
+    // The task's own limit is metadata. Keep the goal beyond the wrapper's primitive horizon.
+    let route = format!("S{}G", "F".repeat(LIMIT));
+    let long = FrozenLake::new(&[&route], 1., LIMIT)?;
+    let (row, adjustment) = rollout_with(&long, &source, None, 42, |elapsed, _, menu, action| {
+        assert!(elapsed < LIMIT && menu.len() == 4 && menu.contains(&action));
+        Ok(1.)
+    })?;
+    assert_eq!(row.steps, LIMIT);
+    let sum = (1. - GAMMA.powi(LIMIT as i32)) / (1. - GAMMA);
+    assert!((adjustment - sum).abs() < 1e-12);
+    Ok(())
+}
```
