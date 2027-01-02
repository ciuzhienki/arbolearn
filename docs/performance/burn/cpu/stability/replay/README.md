# Why a Lower Q Error Can Still Cost Return

After 35 Double DQN updates all 96 fits had lower Q RMSE than at initialization. **22 lost return** when starting uniformly over live states. A single full expansion using a model estimated from the same replay improved that mean in 95 fits. It also reduced return from the reset state in 12 fits. Keep direct greedy action selection as the default while investigating when a search result is safe to use.

The [follow-up on 32 new replay seeds](guard/README.md) compares proposed switches against the greedy policy. It documents both the reduction in reset losses and the cost of rejecting useful early changes.

## Where the Error Enters

The [Rust experiment](../../../../../../crates/burn/bench/q_control/study.rs) uses the [benchmark generator](../../../../../../crates/burn/bench/q_control/problem.rs) and its original learner. It shuffles every legal state-action pair before drawing another pass. The first 595 records include at least 13 samples of each pair on Lake, ten on Inventory, and four on Cliff. All actions have support. Some successor outcomes can still be missing. There were no tied greedy maxima in the ordinary Double DQN checkpoints.

Q RMSE gives every legal action equal weight. The policy acts on the highest score, then visits states according to those choices. One wrong ranking on an often visited state can offset many smaller errors elsewhere. At 512 updates 95 fits beat their initial uniform mean and one tied. Cliff seed 320900 with linked weights changed actions while its mean stayed at −19.99996. Across all tasks 18 fits fell below their 128-update mean. Lake replay 320914 with model seed 970914 went from 0.01739 at reset to 0.17879 at 128 updates and back to zero at 512.

For each checkpoint freeze the network and use the maximum legal Q at each successor as the leaf value. **One step** backs up every action under the [empirical transition model](../../../../../../src/rl/mdp/_empirical.rs) learned from the prefix seen so far. **True minus empirical** changes only the transition and reward model, retaining those same leaf values. Both use the original legal order and first-maximum rule. All policies are scored in the true environment over 256 steps at discount 0.95.

Each loss column counts fits with lower **uniform / reset** return out of 32. The first compares the trained network with initialization. The second compares one empirical step with the same trained network. Changes show uniform return differences with one standard error over 16 replay seeds.

| Task | Updates | Lower after Training | One Step Minus Direct | Lower after One Step | True Minus Empirical |
|---|---:|---:|---:|---:|---:|
| Lake | 35 | 5 / 8 | +0.07847 ± 0.0104 | 1 / 11 | +0.04207 ± 0.00692 |
| Inventory | 35 | 9 / 9 | +11.26 ± 0.918 | 0 / 1 | +0.03959 ± 0.512 |
| Cliff | 35 | 8 / 3 | +74.48 ± 29.6 | 0 / 0 | 0 ± 0 |
| Lake | 128 | 0 / 3 | +0.01572 ± 0.0111 | 13 / 12 | +0.01281 ± 0.00757 |
| Inventory | 128 | 3 / 3 | +5.088 ± 0.89 | 0 / 0 | +0.3992 ± 0.126 |
| Cliff | 128 | 3 / 1 | +15.62 ± 7.4 | 1 / 0 | 0 ± 0 |
| Lake | 512 | 0 / 1 | +0.02927 ± 0.00525 | 4 / 4 | +0.002035 ± 0.00162 |
| Inventory | 512 | 0 / 0 | +1.09 ± 0.344 | 9 / 9 | +0.1285 ± 0.0584 |
| Cliff | 512 | 0 / 0 | +2.835 ± 2.34 | 12 / 5 | 0 ± 0 |

At 35 updates on Lake, replay 320907 with model seed 970907 fell from 0.18804 to 0.17294 after one empirical step. With the true model the same backup reached 0.28349. Cliff is deterministic. There a change in root values alone could improve early decisions, but 12 of 32 later policies lost uniform return under the extra backup. Model accuracy alone cannot guarantee improvement with approximate leaves.

## Separate Training Effects

The [paired contrasts](../../../../../../crates/bench/measurements/samples.md) (`contrasts.csv`) compare six arms on identical starting weights. Double DQN selects with the online model and evaluates with the target, which refreshes after every eighth update. The other arms isolate changes to this procedure.

* `dqn` selects with the target. `sync` copies the online weights after every update, removing target lag. Neither change improved every task at 35 or 512 updates.
* `returns` uses optimal action values from the true model as supervised labels. Even with those labels, mean return at 35 updates was lower than Double DQN on Inventory and Cliff. The regression objective and finite training budget still matter.
* `repeat` cycles the first 35 batches. `resample` uses the same state-action order and draws new outcomes after update 35. At 512 updates, resampling changed the uniform mean by +0.02825 ± 0.0144 on Lake and +0.3549 ± 0.262 on Inventory. Cliff reproduced every checkpoint exactly. Comparing ordinary Double DQN with resampling also changes the visit sequence and the realized draws.
* `observed_optimal` solves the empirical MDP by value iteration and scores its greedy policy in the true environment. Recorded discounts already include gamma. The empirical solver uses a multiplier of one. The true model and optimal labels are diagnostics and require privileged task information.

## Reproduce the Panel

The [panel](../../../../../../crates/bench/measurements/index.md#burn-cpu-stability) retains both seed IDs, every comparison return and the direct Double DQN policy at each checkpoint. Characters following `a` give the action ID at each state, with `-` for terminals. Each replay seed supplies two initializations, one linked to the data seed and one independent. Average the two paired changes first, then calculate the mean and standard error over the 16 seeds. The paired sign counts use a tie tolerance of 1e-9. The tables are descriptive. Tasks share seed IDs and fits share checkpoints. The study makes no timing claim.

The CPU release run used a width-31 MLP, batches of 17, Adam at 0.004 and the ordinary Burn learner with `cpu-fast`. The excluded pilot on seed 41 reproduced the [earlier failure](../README.md). The run retained 576 trajectories and 1,728 trained checkpoints. Every arm shares its initial policy and initial scores with the other arms for that seed pair. Full, repeated and resampled Double DQN must also agree at the first checkpoint.

Check the archived panel digest and contrasts with Python's standard library. The [exporter](report.py) also accepts the raw JSON lines and checks the experimental controls before writing a new panel. The CSV rounds return and error values to ten decimal places. A new CPU build can change reductions enough to alter a near tie. Compare action choices as well as values and keep new output separate.

```bash
set -euo pipefail
study=docs/performance/burn/cpu/stability/replay
python3 -BS "$study/report.py"
out=$(mktemp -d)
export CARGO_TARGET_DIR="$out/build" RAYON_NUM_THREADS=1
cargo build --locked --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example q_control
bin="$CARGO_TARGET_DIR/release/examples/q_control"
"$bin" --study 41 41 > "$out/pilot.jsonl"
for i in {0..15}; do
  seed=$((320900+i))
  "$bin" --study "$seed" "$seed"
  "$bin" --study "$seed" "$((970900+i))"
done > "$out/quality.jsonl"
python3 -BS "$study/report.py" "$out/quality.jsonl" --write "$out"
```
