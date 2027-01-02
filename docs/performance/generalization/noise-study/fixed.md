# Use Each Skill's Own Continuation

Apply this patch on top of the [uniform experiment](uniform.md). It also repeats the two earlier estimates on the same starts. Follow the [reproduction steps](README.md) in a disposable source copy.

```diff
--- a/examples/options/adapt.rs
+++ b/examples/options/adapt.rs
@@ -65,17 +65,17 @@
     preferred: Option<usize>,
     seed: u64,
 ) -> Result<Score> {
-    Ok(rollout_with(task, library, preferred, seed, |_, _, _, _| Ok(0.))?.0)
-}
-
-pub(super) fn rollout_with(
+    Ok(rollout_with(task, library, preferred, seed, |_, _, _, _| Ok([]))?.0)
+}
+
+pub(super) fn rollout_with<const N: usize>(
     task: &impl Target,
     library: &Skills<usize>,
     preferred: Option<usize>,
     seed: u64,
-    mut center: impl FnMut(usize, usize, &[usize], usize) -> Result<f64>,
-) -> Result<(Score, f64)> {
-    let mut correction = 0.;
+    mut center: impl FnMut(usize, usize, &[usize], usize) -> Result<[f64; N]>,
+) -> Result<(Score, [f64; N])> {
+    let mut correction = [0.; N];
     let mut stream = Rng::new(seed);
     let mut policy = stream.fork();
     let mut dynamics = stream.fork();
@@ -99,7 +99,10 @@
         let fallback = *primitives.get(slot).ok_or("primitive slot")?;
         // The preferred action is chosen independently of the uniform draw. Include the current action even when its outcome will end the episode.
         if selected.is_none() {
-            correction += discount * center(score.steps, state.state, primitives, fallback)?;
+            let shifts = center(score.steps, state.state, primitives, fallback)?;
+            for (total, shift) in correction.iter_mut().zip(shifts) {
+                *total += discount * shift;
+            }
         }
         let choice = selected.unwrap_or(fallback);
         let step = env.step(&choice, &mut dynamics)?;
--- a/examples/options/observed.rs
+++ b/examples/options/observed.rs
@@ -184,14 +184,18 @@
         } else {
             None
         };
-        let ([control, adjusted], skipped) =
+        let ([control, adjusted, fixed], skipped) =
             variance::evaluate(task, source, &local, validation, snapshot.as_ref())?;
         let scorer = model()?;
         let uniform = scorer.value(None)?;
         let initial = scorer.value(Some(source))? - uniform;
         let adapted = scorer.value(Some(&local))? - uniform;
         let starts = local.entries().first().map_or(0, |p| p.starts.len());
-        for (label, pick) in [("control", control), ("adjusted", adjusted)] {
+        for (label, pick) in [
+            ("control", control),
+            ("adjusted", adjusted),
+            ("fixed", fixed),
+        ] {
             write!(
                 report.out,
                 "{label},{skipped},{},{},{missing},{starts},",
@@ -379,7 +383,7 @@
         Panel::Refits => 13..21,
         Panel::Oracle => 11..21,
         Panel::Confirmation => 21..29,
-        Panel::Variance => 29..77,
+        Panel::Variance => 69..85,
         Panel::Attribution { model: false } => 11..29,
         Panel::Estimate { .. } | Panel::Attribution { model: true } => 29..37,
     };
--- a/examples/options/observed/oracle.rs
+++ b/examples/options/observed/oracle.rs
@@ -40,6 +40,13 @@
             .get(joint.model.start())
             .copied()
             .ok_or_else(|| "missing start".into())
+    }
+
+    // All rows in this study are deterministic or uniform over their support.
+    // Uniform countdown over the support therefore evaluates the frozen policy exactly on this model.
+    pub(super) fn command_model(&self, candidate: &Skills<usize>) -> Result<Mdp> {
+        let skill = self.product(Some(candidate))?;
+        Ok(skill.model.mixture_union(&[skill.policy])?)
     }

     fn product(&self, candidate: Option<&Skills<usize>>) -> Result<Product> {
--- a/examples/options/observed/variance.rs
+++ b/examples/options/observed/variance.rs
@@ -1,7 +1,7 @@
 //! Center the uniform fallback draw on the same data used to propose the skill.
 //! The actions and transitions are identical in the two validation estimates.

-use super::{Evidence, GAMMA, LIMIT, Result, Rule, Skills, Target, View, selection};
+use super::{Evidence, GAMMA, LIMIT, Result, Rule, Skills, Target, View, oracle::Audit, selection};
 use crate::adapt::rollout_with;
 use arbolearn::rl::{ActionEvaluator, ActionQuery, mdp::Mdp};

@@ -47,6 +47,12 @@
         Ok(Self { layers })
     }

+    fn policy(model: &Mdp, library: &Skills<usize>) -> Result<Self> {
+        let learned = Audit::new(model.clone(), std::convert::identity);
+        let joint = learned.command_model(library)?;
+        Self::new(&joint)
+    }
+
     fn get(&self, elapsed: usize, state: usize, legal: &[usize], action: usize) -> Option<f64> {
         let row = self.layers.get(elapsed)?.get(state)?;
         // Support must be known for the entire menu before conditioning on the draw.
@@ -64,53 +70,69 @@
     local: &Skills<usize>,
     first: u64,
     fit: Option<&Mdp>,
-) -> Result<([selection::Choice; 2], usize)> {
+) -> Result<([selection::Choice; 3], usize)> {
     let id = source.entries().first().ok_or("no source skill")?.id;
     let table = fit.map(Table::new).transpose()?;
     let mut skipped = 0;
-    let mut sample = |skills: &Skills<usize>, chosen, seed| -> Result<_> {
+    let mut sample = |skills: &Skills<usize>, chosen, seed, fixed: Option<&Table>| -> Result<_> {
         let (row, adjustment) =
             rollout_with(task, skills, chosen, seed, |t, state, menu, action| {
                 if menu.len() != 4 {
                     return Err("expected four uniform primitive slots".into());
                 }
                 let Some(table) = &table else {
-                    return Ok(0.);
+                    return Ok([0.; 2]);
                 };
-                if let Some(effect) = table.get(t, state, menu, action) {
-                    return Ok(effect);
-                }
-                skipped += 1;
-                Ok(0.)
+                let Some(shared) = table.get(t, state, menu, action) else {
+                    skipped += 1;
+                    return Ok([0.; 2]);
+                };
+                // At a random fallback the skill is idle. Its next start is part of the continuation.
+                let policy = if let Some(local) = fixed {
+                    local
+                        .get(t, 2 * state, menu, action)
+                        .ok_or("fitted fallback disagrees with active controller")?
+                } else {
+                    shared
+                };
+                Ok([shared, policy])
             })?;
         Ok((row.value, adjustment))
     };
     let empty = Skills::discover(&[], [])?;
     let baseline = (first..first + 256)
-        .map(|seed| Ok((seed, sample(&empty, None, seed)?)))
+        .map(|seed| Ok((seed, sample(&empty, None, seed, None)?)))
         .collect::<Result<Vec<_>>>()?;
-    let mut assess = |policy: &Skills<usize>| -> Result<[Vec<Evidence>; 2]> {
-        if policy.entries().is_empty() {
-            return Ok([Vec::new(), Vec::new()]);
-        }
-        let mut raw = Vec::with_capacity(baseline.len());
-        let mut adjusted = Vec::with_capacity(baseline.len());
-        for &(seed, (reference, shift)) in &baseline {
-            let (value, correction) = sample(policy, Some(id), seed)?;
+    let mut assess = |library: &Skills<usize>| -> Result<[Vec<Evidence>; 3]> {
+        if library.entries().is_empty() {
+            return Ok(std::array::from_fn(|_| Vec::new()));
+        }
+        let fixed = fit.map(|model| Table::policy(model, library)).transpose()?;
+        let mut pairs: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(baseline.len()));
+        for &(seed, (reference, [base, other])) in &baseline {
+            let (value, [shared, policy]) = sample(library, Some(id), seed, fixed.as_ref())?;
             let delta = value - reference;
-            raw.push(delta);
-            adjusted.push(delta - (correction - shift));
-        }
-        Ok([
-            vec![Evidence::from_pairs(id, &raw)?],
-            vec![Evidence::from_pairs(id, &adjusted)?],
-        ])
+            for (estimates, x) in
+                pairs
+                    .iter_mut()
+                    .zip([delta, delta - (shared - base), delta - (policy - other)])
+            {
+                estimates.push(x);
+            }
+        }
+        let [raw, shared, policy] = pairs.map(|p| Evidence::from_pairs(id, &p));
+        Ok([vec![raw?], vec![shared?], vec![policy?]])
     };
-    let [direct, corrected_direct] = assess(source)?;
-    let [observed, corrected_observed] = assess(local)?;
-    let control = selection::select(id, &direct, &observed)?;
-    let adjusted = selection::select(id, &corrected_direct, &corrected_observed)?;
-    Ok(([control, adjusted], skipped))
+    let [direct, d_shared, d_fixed] = assess(source)?;
+    let [observed, o_shared, o_fixed] = assess(local)?;
+    Ok((
+        [
+            selection::select(id, &direct, &observed)?,
+            selection::select(id, &d_shared, &o_shared)?,
+            selection::select(id, &d_fixed, &o_fixed)?,
+        ],
+        skipped,
+    ))
 }

 #[test]
@@ -150,23 +172,50 @@
     let (source, _, _) = crate::discover()?;
     let lane = FrozenLake::new(&[CORRIDOR], 1., LIMIT)?;
     let id = source.entries().first().ok_or("missing skill")?.id;
-    let (row, adjustment) = rollout_with(&lane, &source, Some(id), 42, |_, _, _, _| {
+    let (row, [adjustment]) = rollout_with::<1>(&lane, &source, Some(id), 42, |_, _, _, _| {
         Err("correction on a displaced action".into())
     })?;
     assert_eq!((row.steps, row.decisions, adjustment), (11, 1, 0.));
     let terminal = FrozenLake::new(&["HGH", "HSH", "HHH"], 1., LIMIT)?;
-    let (last, shift) = rollout_with(&terminal, &source, None, 42, |_, _, _, _| Ok(1.))?;
+    let (last, [shift]) = rollout_with(&terminal, &source, None, 42, |_, _, _, _| Ok([1.]))?;
     assert_eq!((last.steps, shift), (1, 1.));

     // The task's own limit is metadata. Keep the goal beyond the wrapper's primitive horizon.
     let route = format!("S{}G", "F".repeat(LIMIT));
     let long = FrozenLake::new(&[&route], 1., LIMIT)?;
-    let (row, adjustment) = rollout_with(&long, &source, None, 42, |elapsed, _, menu, action| {
-        assert!(elapsed < LIMIT && menu.len() == 4 && menu.contains(&action));
-        Ok(1.)
-    })?;
+    let (row, [adjustment]) =
+        rollout_with(&long, &source, None, 42, |elapsed, _, menu, action| {
+            assert!(elapsed < LIMIT && menu.len() == 4 && menu.contains(&action));
+            Ok([1.])
+        })?;
     assert_eq!(row.steps, LIMIT);
     let sum = (1. - GAMMA.powi(LIMIT as i32)) / (1. - GAMMA);
     assert!((adjustment - sum).abs() < 1e-12);
     Ok(())
 }
+
+#[test]
+fn variance_fixed_policy_centers_random_arrival_at_an_option() -> Result<()> {
+    use super::{Empirical, FirstVisits, FrozenLake};
+    let (source, _, _) = crate::discover()?;
+    let local = source.refined(|_, &s, _| -> Result<_> { Ok((s == 1).then_some(1.)) })?;
+    let id = local.entries().first().ok_or("missing start")?.id;
+    let task = FrozenLake::new(&["SFG"], 1., LIMIT)?;
+    let mut fit = Empirical::new(3, 4)?;
+    let log = FirstVisits::collect(&task, 100_000, Some(&mut fit))?;
+    let learned = fit.snapshot(log.start.ok_or("missing start")?)?;
+    let fixed = Table::policy(&learned, &local)?;
+    let expected = Audit::new(learned, std::convert::identity).value(Some(&local))?;
+    let mut different = false;
+    for seed in 0..32 {
+        let (score, [correction]) =
+            rollout_with(&task, &local, Some(id), seed, |t, state, menu, a| {
+                let term = fixed.get(t, 2 * state, menu, a).ok_or("not a fallback")?;
+                Ok([term])
+            })?;
+        different |= (score.value - expected).abs() > 1e-6;
+        assert!((score.value - correction - expected).abs() < 1e-11);
+    }
+    assert!(different);
+    Ok(())
+}
```
