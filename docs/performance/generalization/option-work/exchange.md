# Exchange the Two Validation Streams

The original test stays fixed. In particular, cases 617 and 624 on the slippery cliff motivate the following check. Repeat every block and cap after exchanging the two seed positions within each validation round when two distinct controllers compete. Keep single-controller and empty fits unchanged. Use the identical teacher, simulated policies, and physical caps. No new seed or significance test enters the study.

At the fixed prefix, each skill has the same two gain estimates across the original and mirrored disjoint designs as across the original and mirrored shared designs, including the exact return draws. On an odd block D and C share O's first stream, and mirrored D and mirrored C share O's second. K's two streams cross. Even blocks exchange O and K. Check these equalities for every case. The comparison removes changes in the number of candidate rollouts and the marginal evidence each candidate receives across both orientations. Joint selection can still change. Both shared orientations together compute half as many fallback rollouts as both disjoint orientations.

For adaptive schedules record the sign of C minus D under both seed assignments for each fit and cap. Report the worst losses and how they change under the exchange. None of these checks constitutes an independent repeat.

Apply this patch only to the second run in a disposable source copy.

```diff
--- a/bench/compare/options/selection/work.rs
+++ b/bench/compare/options/selection/work.rs
@@ -61,7 +61,8 @@
     }
 
     fn draw(&self, task: &impl Target, block: u64, index: usize, shared: bool) -> Result<Round> {
-        let first = block * 100_000 + 10_000 + 2 * index as u64;
+        let base_seed = block * 100_000 + 10_000 + 2 * index as u64;
+        let first = base_seed + u64::from(self.width() == 2);
         let mut row = Round::default();
         let mut run = |library: &Skills<usize>, seed| -> Result<f64> {
             let episode = rollout(task, library, present(library).then_some(4), seed)?;
@@ -71,7 +72,7 @@
         };
         let base = run(&self.empty, first)?;
         if self.width() == 2 && !shared {
-            let second = first + 1;
+            let second = base_seed;
             let other = run(&self.empty, second)?;
             let (a, b) = if block.is_multiple_of(2) {
                 ((second, other), (first, base))
```
