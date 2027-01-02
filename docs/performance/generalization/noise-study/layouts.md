# Transfer across Rows

Use every row of the stock lakes and every traversable row on the cliff. This patch adds only the test layouts. Follow the [reproduction steps](README.md) in a disposable source copy.

```diff
--- /dev/null
+++ b/examples/options/observed/rows.rs
@@ -0,0 +1,156 @@
+//! Apply the frozen skill to each horizontal row, including rows with obstacles.
+use super::{
+    CORRIDOR, CliffWalking, EnvExt, FrozenLake, HAZARD, LIMIT, LOWER, Report, Result, Skills, View,
+    aligned, compare, oracle,
+};
+
+type Project = fn(View) -> View;
+
+const SMALL: [Project; 4] = [row::<4, 0>, row::<4, 1>, row::<4, 2>, row::<4, 3>];
+const LARGE: [Project; 8] = [
+    row::<8, 0>,
+    row::<8, 1>,
+    row::<8, 2>,
+    row::<8, 3>,
+    row::<8, 4>,
+    row::<8, 5>,
+    row::<8, 6>,
+    row::<8, 7>,
+];
+const CORRIDORS: [Project; 2] = [row::<12, 0>, row::<12, 1>];
+const CLIFFS: [Project; 3] = [cliff::<0>, cliff::<1>, aligned];
+
+fn row<const WIDTH: usize, const ROW: usize>(mut view: View) -> View {
+    view.state = if view.state / WIDTH == ROW {
+        view.state % WIDTH
+    } else {
+        view.state + CORRIDOR.len()
+    };
+    view
+}
+
+fn cliff<const ROW: usize>(view: View) -> View {
+    let state = view.state;
+    let mut translated = aligned(view);
+    translated.state = state;
+    row::<12, ROW>(translated)
+}
+
+fn lake(
+    name: &str,
+    task: &FrozenLake,
+    project: Project,
+    states: usize,
+    source: &Skills<usize>,
+    first: u64,
+    report: &mut Report<'_>,
+) -> Result<()> {
+    compare(
+        name,
+        &task.clone().map_observation(project),
+        source,
+        first,
+        report,
+        states,
+        || Ok(oracle::Audit::new(task.model()?, project)),
+    )
+}
+
+pub(super) fn measure(source: &Skills<usize>, first: u64, report: &mut Report<'_>) -> Result<()> {
+    for (layout, top) in [
+        ("open", CORRIDOR),
+        ("middle", HAZARD),
+        ("near", "SFHFFFFFFFFG"),
+        ("far", "SFFFFFFFFHFG"),
+    ] {
+        let states = top.len() + LOWER.len();
+        lake(
+            &format!("slippery-{layout}"),
+            &FrozenLake::new(&[top, LOWER], 0.9, LIMIT)?,
+            std::convert::identity,
+            states,
+            source,
+            first,
+            report,
+        )?;
+        let task = FrozenLake::new(&[top, LOWER], 1. / 3., LIMIT)?;
+        for (i, project) in CORRIDORS.into_iter().enumerate() {
+            lake(
+                &format!("corridor-{layout}-{i}"),
+                &task,
+                project,
+                states + CORRIDOR.len(),
+                source,
+                first,
+                report,
+            )?;
+        }
+    }
+    for (task, projections) in [
+        (FrozenLake::default(), SMALL.as_slice()),
+        (FrozenLake::large(), LARGE.as_slice()),
+    ] {
+        let width = projections.len();
+        for (i, &project) in projections.iter().enumerate() {
+            lake(
+                &format!("stock-{width}-{i}"),
+                &task,
+                project,
+                width * width + CORRIDOR.len(),
+                source,
+                first,
+                report,
+            )?;
+        }
+    }
+    let cliff = CliffWalking::slippery();
+    for (i, project) in CLIFFS.into_iter().enumerate() {
+        let name = if i == 2 {
+            String::from("slippery-cliff")
+        } else {
+            format!("upper-cliff-{i}")
+        };
+        let task = cliff
+            .clone()
+            .map_observation(project)
+            .map_action(|a: &usize| 3 - *a);
+        compare(
+            &name,
+            &task,
+            source,
+            first,
+            report,
+            48 + CORRIDOR.len(),
+            || Ok(oracle::Audit::new(cliff.model()?, project)),
+        )?;
+    }
+    Ok(())
+}
+
+#[test]
+fn cross_projections_preserve_states_and_legal_slots() {
+    for (width, states, maps, reverse) in [
+        (4, 16, SMALL.as_slice(), false),
+        (8, 64, LARGE.as_slice(), false),
+        (12, 24, CORRIDORS.as_slice(), false),
+        (12, 48, CLIFFS.as_slice(), true),
+    ] {
+        for (index, project) in maps.iter().enumerate() {
+            let mut seen = std::collections::BTreeSet::new();
+            for s in 0..states {
+                let view = project(View::new(s, [0, 1, 2, 3]));
+                assert!(view.state < states + CORRIDOR.len());
+                assert!(seen.insert(view.state));
+                if s / width == index {
+                    assert_eq!(view.state, s % width);
+                } else {
+                    assert!(view.state >= CORRIDOR.len());
+                }
+                assert_eq!(
+                    view.actions,
+                    if reverse { [3, 2, 1, 0] } else { [0, 1, 2, 3] }
+                );
+            }
+        }
+    }
+}
```
