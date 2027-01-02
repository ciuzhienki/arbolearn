# When to Reject a One-Step Q Recommendation

Checking a proposed action against the trained greedy policy cut the number of losses at reset from **105 to 8** across 576 matched cases, using the same transitions. A check with a second replay stream left **4 losses**. Both checks sometimes rejected beneficial actions, particularly early in training. Keep greedy selection as the default. The extra policy evaluations and the need for full state-action coverage limit where this approach can be used.

The [error analysis](attribution/README.md) substitutes exact root dynamics and leaf values separately. The [next experiment](scope/README.md) tests a second expansion after this choice. Evaluating a larger action set against the original policy can undo an earlier improvement, even with an exact model.

## How the Checks Work

The [previous experiment](../README.md) found that reducing mean Q error can still hurt a policy. Here each Double DQN checkpoint supplies one fixed network and one original replay prefix. **Direct** is the greedy policy. **Search** backs up every legal action once using the empirical transition model and the network's maximum legal successor Q. All choices break ties in the original shuffled legal order.

For each proposed change, estimate the return from taking that action once and then following Direct for 255 decisions. Subtract the corresponding estimate for taking the Direct action first, within the same model. Pass the range of these differences and a zero baseline to [`root::guard_policy`](../../../../../../../src/root/_guard.rs). Accept the switch if the lower endpoint is nonnegative. This screens individual recommendations. Two models can agree on a mistaken switch. Their range has no calibrated coverage, and the resulting policy can change several actions on the same path.

| Readout | Proposal | Models Checking the Change | Transitions | Extra 255-Step Policy Evaluations |
|---|---|---|---:|---:|
| Direct | Trained network | None | N | 0 |
| Search | Original replay | None | N | 0 |
| Single | Search | Original | N | 1 |
| Split | Search | Alternating occurrences of each state-action pair | N | 2 |
| Held | Search | Original and separate replay | 2N | 2 |
| Pooled | Both prefixes combined | None | 2N | 0 |

N is **595, 2,176, or 8,704** after 35, 128, or 512 updates. Held and Pooled use exactly the same two prefixes at each checkpoint, totaling 1,190, 4,352, or 17,408 transitions. Only the original prefix trains the network. Split and Search reuse that prefix. The two Split estimates share the trained network and proposal. The experiment reuses the original policy evaluation between Single and Held. Equal sample counts leave different computation costs. This study measures return only.

The generator shuffles all legal pairs before starting a new pass. The first prefix gives at least 13 visits per pair on Lake, 10 on Inventory, and 4 on Cliff. The experiment fails on missing support, including within each partition. Observed discounts include gamma once. The simulator supplies samples and scores the frozen policies. The decision function receives legal actions, network outputs, and empirical snapshots. A test corrupts optimal labels and removes later samples without changing decisions.

## What Held Up on New Seeds

The [fixed plan](protocol.md) pairs two initializations, three tasks and three checkpoints within each of 32 new data seeds. Uniform return starts uniformly over live states. Reset return starts from the designated initial state. Both use 256 transitions at discount 0.95. Each paired change contributes its sign with a 1e-9 tie tolerance. The sum of 18 signs gives one vote per data seed, keeping reward scales separate. The [eight primary tests](../../../../../../../crates/bench/measurements/samples.md) (`primary.csv`) use one-sided exact sign probabilities on untied seed votes and Holm correction across all eight. The tests measure how often a seed favors a method. They give no bound on the size of an individual loss.

| Comparison | Uniform Seed W/L/T | Adjusted `p` | Reset Seed W/L/T | Adjusted `p` |
|---|---:|---:|---:|---:|
| Split vs Search | 25/5/2 | 0.000487 | 23/9/0 | 0.0161 |
| Split vs Direct | 32/0/0 | 1.86e-9 | 32/0/0 | 1.86e-9 |
| Held vs Pooled | 24/4/4 | 0.000360 | 22/8/2 | 0.0161 |
| Held vs Direct | 32/0/0 | 1.86e-9 | 32/0/0 | 1.86e-9 |

Each loss count below is **uniform / reset** over the same 576 cases, including repeated measurements. Initial uses the untrained network.

| Policy | Below Direct | Below Initial |
|---|---:|---:|
| Direct | --- | 89 / 64 |
| Search | 112 / 105 | 2 / 21 |
| Single | 30 / 25 | 2 / 8 |
| Split | 11 / 8 | 4 / 9 |
| Held | 5 / 4 | 2 / 8 |
| Pooled | 102 / 96 | 1 / 18 |

Much of the improvement already appears in Single. Against Single, Split won 44 and lost 89 uniform cases, and won 38 and lost 72 at reset. Held won 57 and lost 43 uniform cases, and won 50 and lost 40 at reset. Pooling alone also helped in some cases. Pooled beat Search 104 times and lost 70 times on uniform return. These are descriptive counts. They do not establish that splitting replay or collecting another stream is worth its cost.

### Early Regressions

Each entry is a mean change in **uniform / reset** return. Within a task and checkpoint, average the two initialization differences per seed, then average those 32 values. The exporter also produces standard errors over those seeds, counts and worst cases in `summary.csv`.

| Task | Updates | Split Minus Search | Held Minus Pooled |
|---|---:|---:|---:|
| Lake | 35 | −0.01057 / +0.00496 | −0.01722 / −0.01069 |
| Lake | 128 | +0.01870 / +0.04137 | +0.01428 / +0.03788 |
| Lake | 512 | +0.00517 / +0.00873 | +0.00878 / +0.01257 |
| Inventory | 35 | −0.10010 / −0.13888 | −0.08309 / −0.11249 |
| Inventory | 128 | +0.19315 / +0.20115 | +0.17121 / +0.17429 |
| Inventory | 512 | +0.15010 / +0.15095 | +0.11055 / +0.11082 |
| Cliff | 35 | +0.30880 / 0 | +0.30880 / 0 |
| Cliff | 128 | +0.34981 / 0 | +0.34981 / 0 |
| Cliff | 512 | +2.81570 / +2.42498 | +2.81570 / +2.42498 |

Cliff has deterministic transitions. Single, Split and Held agreed on every action there. Search and Pooled also agreed. The [action counts](../../../../../../../crates/bench/measurements/samples.md) (`decisions.csv`) show how many proposals survived on each task. In a descriptive check excluding Cliff, Split vs Search had 19/12/1 uniform seed votes and 20/9/3 reset votes. Held vs Pooled had 22/8/2 and 21/9/2. The full panel gives stronger results than a restriction to the two stochastic tasks.

## Two Reproducible Failures

* **Inventory at update 128.** Search changes the order from one unit to two at stock level 1, and from zero to one at stock level 2. Held keeps only the second change. Uniform return goes from 10.51652 under Direct to 10.89044 under Search and 10.21443 under Held. Held also loses 0.30676 at reset relative to Direct. A second estimate can filter out a useful change and retain a harmful one.
* **Cliff at update 512.** Direct reaches the goal in 13 moves. Search chooses left at state 28 and loops between states 27 and 28. Reset return falls from −9.73316 to −19.99996. The three checks retain the rightward move and the original reset path. Deterministic transitions rule out missing successor outcomes as the explanation for this failure.

## Reproduce and Verify

The [panel](../../../../../../../crates/bench/measurements/index.md#burn-cpu-stability) maps every seed pair and checkpoint to [policy IDs](../../../../../../../crates/bench/measurements/index.md#burn-cpu-stability). Each policy starts with `a`, followed by one action ID per state and `-` for terminals. Identical policies reuse a row. The [exporter](report.py) checks both archive digests, the full grid, legal actions, permissible substitutions, and deterministic identities. Run from the repository root with standard-library Python 3.10 or later. The first commands need no Rust build.

```bash
set -euo pipefail
study=docs/performance/burn/cpu/stability/replay/guard
out=$(mktemp -d)
python3 -BS "$study/report.py" --out "$out/archived"
for table in panel policies primary decisions; do
  cmp "$study/$table.csv" "$out/archived/$table.csv"
done
```

To train again, work in a disposable source copy and give each copy its own Cargo target directory. The [research patch](../../../../../../../crates/bench/compare/training/q_guard/replay_guard.patch) extends only the study mode of the CPU example. The release run used Burn with `cpu-fast`, a width-31 MLP, Adam at 0.004, batches of 17, and target synchronization every eight updates. The excluded seed-41 check matched the original initial and Direct policies and both returns for Direct and Search at all nine checkpoints. Small changes to CPU reductions can change a near tie. Keep fresh results separate.

```bash
git apply --check crates/bench/compare/training/q_guard/replay_guard.patch
git apply crates/bench/compare/training/q_guard/replay_guard.patch
export CARGO_TARGET_DIR="$out/build" RAYON_NUM_THREADS=2
args=(--locked --release --manifest-path crates/burn/Cargo.toml --features cpu-fast --example q_control)
cargo test "${args[@]}" problem::study
cargo build "${args[@]}"
bin="$CARGO_TARGET_DIR/release/examples/q_control"
"$bin" --study 41 41 > "$out/reference.jsonl"
"$bin" --study 41 41 --holdout 43 > "$out/pilot.jsonl"
python3 -BS "$study/report.py" "$out/pilot.jsonl" --pilot "$out/reference.jsonl"

# Check the two failure cases without rerunning the full panel.
"$bin" --study 4502100 5502100 --holdout 6502100 > "$out/examples.jsonl"
"$bin" --study 4502101 4502101 --holdout 6502101 >> "$out/examples.jsonl"
python3 -BS "$study/report.py" "$out/examples.jsonl" --examples

for i in {0..31}; do
  for m in $((4502100+i)) $((5502100+i)); do
    "$bin" --study $((4502100+i)) "$m" --holdout $((6502100+i))
  done
done > "$out/panel.jsonl"
python3 -BS "$study/report.py" "$out/panel.jsonl" --out "$out/new"
```
