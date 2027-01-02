# Learning Values for Decisions

Late training residuals alone did not reliably identify the better policy. On FrozenLake with a target copy every 28 steps, **adding the ranking objective raised the common Huber loss in all 256 Double DQN pairs**. The policy still won 183 comparisons, tied 43, and lost 30. Its mean optimal-action regret fell from 0.01028 to 0.00341. The same intervention gave no confirmed improvement on the other two tasks.

The [protocol](protocol.md) froze four losses and five copy schedules on identical replay and model seeds. There were 30,720 fits on two concealed panels of 128 seeds, with 1,024 updates, 148 online probes, and one terminal evaluation per fit. The [worker](../../../../../../burn/bench/q_control/decisions.rs) uses one sampled transition per legal state-action pair in each update. This changes the batch and backend from the [ordinary Burn comparison](../periods/README.md). Results hold out replay and model seeds within the three tasks. All live states take part in training and probing.

## Nine Primary Comparisons

Each cell gives the paired change in mean return from all live starts for Double DQN. Brackets give approximate simultaneous 95% intervals across the nine comparisons, using Bonferroni adjustment. The stability clock uses plain Huber. The final column keeps the target period at 28 for both losses.

| Task | Stability vs. 14 | Stability vs. 28 | Ranking vs. Huber |
|---|---:|---:|---:|
| CliffWalking | -0.621 [-1.171, -0.072] | -1.878 [-2.370, -1.385] | -0.205 [-0.451, 0.040] |
| FrozenLake | -0.00612 [-0.01028, -0.00196] | +0.01430 [0.00954, 0.01907] | +0.02773 [0.02207, 0.03340] |
| Inventory | +0.0815 [-0.0236, 0.1865] | +0.2367 [0.0871, 0.3863] | +0.0907 [-0.0575, 0.2388] |

Three contrasts met both criteria for improvement. Each had a positive lower bound and a positive mean on each panel. Three simultaneous intervals were entirely negative. Stability lost to 14 on the cliff and lake, and to 28 on the cliff. At update 1,024 the fixed periods 7, 14, and 28 leave targets aged 2, 2, and 16 updates, respectively. The DQN replication also limits the scope. On FrozenLake the ranking change at period 28 was -0.00392 ± 0.00219 for DQN (one paired standard error). Keep the current learner defaults.

## Read the Surprises

- **CliffWalking.** With Huber, 7 steps gave lower late loss than 14 in 158 pairs. Of those, 106 lost return, 50 gained, and two tied. Reset success was 31.25% at 7, 50.39% at 14, and 86.33% at 28. The stability rule averaged 45.95 copies and reached 44.92%. At period 28 the centered objective reached 0% from reset, the pairwise residual variant 11.72%, and the ranking auxiliary 78.91%. The centered loss retains a quarter-weight anchor. Changing the clipping order alone did not resolve this failure.
- **FrozenLake.** At fixed 28, ranking improved pairwise agreement from 84.30% to 86.17%, top-one optimality from 72.51% to 83.95%, and mean return from 0.24323 to 0.27096. The late Huber loss increased from 0.01016 to 0.01283. Its greedy policy beat the ordinary Huber policy even though the training residuals were larger on every pair. The sampled targets depend on each learner, so this comparison cannot identify a causal effect of the loss value itself.
- **Timing.** Reversing the completed stability intervals leaves the number of copies and final target age unchanged. The original timing gained 0.01150 ± 0.00171 on the lake, 0.216 ± 0.235 on the cliff, and 0.0276 ± 0.0292 on inventory. These are secondary means ± one paired standard error. On inventory most of the observed difference from fixed 28 is also present with the reversed clock.

The [complete results](../../../../../measurements/samples.md) (`summary.tsv`) separate the panels, tasks, estimators, objectives, and clocks. The [offline reconstruction](review.py) recomputes optimal Q, greedy choices, and 256-step policy values from the transition laws. Pairwise agreement excludes optimal differences within 1e-10 and gives half credit for predicted ties. Top-one optimality accepts any true maximizer. Regret measures the best true Q minus the true Q of the chosen action, averaged over live starts. Gap error is the mean absolute difference between predicted and optimal top-two margins, omitting singletons. A confidently wrong action can still have the correct gap.

The columns beginning with `vs_14`, `vs_28`, and `vs_reverse` hold the loss fixed. `vs_huber` holds the clock fixed. Deltas are row minus reference. The `lower`, `better`, and `worse` counts condition on the row having a lower unmodified mean Huber loss in the last 112 steps. `other_` counts swap that comparison. The final interval columns appear only on the nine primary rows.

## Beyond One Endpoint

The [schedule exchange](exchange/README.md) preserves the distribution of target ages at every step by swapping the clocks of independent learners. Responding to a learner's own instability showed no confirmed improvement over using a partner clock. The [checkpoint comparison](selection/README.md) repeats the test at nine training lengths on new seeds. Choosing by validation regret helped on two tasks. Averaging predictions improved all three means at period 28 with Huber. The [single-network study](selection/single/README.md) tests the cost of replacing those nine predictors with one.

## Reproduce

The [first](../../../../../measurements/index.md#q-decisions) and [second](../../../../../measurements/index.md#q-decisions) archives contain the complete legal endpoint scores, losses, clock diagnostics, and task specifications. The collector ran with four single-threaded CPU workers on AArch64. On x86-64 the first eight seed pairs from each archive reproduced all 1,920 fits byte for byte after decompression. See the [CPU reuse and interruption tests](system/README.md).

The [seed commitment](commitment.sha256) and [training manifest](training.sha256) were recorded locally before collection. The manifest covers the principal training files and omits transitive dependencies. The [seed list](../../../../../measurements/samples.md) (`seeds.tsv`) is now public in this checkout. The procedure has no independent auditor. Run from the repository root with Bash and Python 3.11 or later.

```sh
set -e -o pipefail
d=crates/bench/compare/training/quality/refresh/decisions
sha256sum -c "$d/training.sha256"
(cd "$d" && sha256sum -c protocol.sha256 && sha256sum -c commitment.sha256 && sha256sum -c records.sha256)
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/test_review.py"
```

To retrain all arms in a fresh directory, use the following commands. Set `n=8` and pass `--count 8` to the verifier for the shorter cross-host check.

```sh
cargo build --release --locked --manifest-path crates/burn/Cargo.toml \
  --features cpu-fast,mlp-plan --example q_control
out=$(mktemp -d)
while read -r panel first initial n; do
  python3 -BS "$d/collect.py" crates/burn/target/release/examples/q_control \
    "$out/$panel.jsonl.xz" "$first" "$initial" "$n" --jobs 4
done < "$d/seeds.tsv"
python3 -BS "$d/verify_cpu.py" "$out" --count 128
```
