# When More Replay Hurts Offline Braking

In two groups of 12 new fits, extending Double DQN from 512 to 1,024 updates cost **6.46 ± 2.33 successful stops out of 128** on average. All the additional failures were timeouts. Changing only the first action where the policies disagreed explains little of the mean reward loss. The larger effect came from following the later policy on subsequent decisions.

## Repeat the Failure

The [original replay study](../../learning.md#change-which-rows-the-learner-sees) reported a late drop on the accelerated CPU backend. A separate check on Burn Flex with training seed 31 and test seed 913 went from 126 stops to 73. Two pilot repeats gave identical recorded outcomes. We excluded it from both groups below. In the new fit with the largest reward drop, seed 6231944, 36 starts lost a successful stop and one gained it.

We froze the [protocol](protocol.md) before running the two groups. Each fit used the same 4,096 recorded transitions across schedules, 64 replay draws per update, linear priorities, and full importance correction. The [trainer](../../../../crates/burn/examples/braking/offline/priority.rs) refreshed the target network from the online network every 64 updates. The **Flat** baseline used a greedy backup at a constant rate of 0.003. Evaluation used greedy play on 128 fresh starts with a 24-step horizon. Each training seed had its own test starts. The budget here counts optimizer updates. Evaluation used no tree search.

The primary comparison is the mean difference in undiscounted reward per test episode, later minus earlier. Standard errors use one paired difference per training seed. Wins, ties, and losses count fits by reward. Lost and recovered stops count individual starts and include every fit.

| Group | Reward Change ± SE | Wins / Ties / Losses | Stop Change ± SE | Lost / Recovered |
|---|---:|---:|---:|---:|
| A | -0.112 ± 0.047 | 4 / 0 / 8 | -5.58 ± 2.74 | 77 / 10 |
| B | -0.150 ± 0.072 | 3 / 0 / 9 | -7.33 ± 3.87 | 95 / 7 |
| Pooled | -0.131 ± 0.042 | 7 / 0 / 17 | -6.46 ± 2.33 | 172 / 17 |

## Separate the First Action From the Continuation

On each Flat test start, [`EpisodeStart::cross`](../../../../src/rl/_evaluation/_cross.rs) follows the shared prefix. At the first disagreement it tries both actions and continues each branch under each policy. In `r_ij`, policy `i` chooses that action and policy `j` controls the rest. Zero denotes 512 updates and one denotes 1,024. Each return includes the shared prefix. Identical paths contribute zero difference.

The first-action contribution is `(r10 - r00 + r11 - r01) / 2`. The continuation contributes the rest of `r11 - r00`. This symmetric split shares the interaction `r11 - r10 - r01 + r00` equally. The last column reports that interaction separately. It is already in the total.

| Group | Disagreements | Diagonal / Random Stream Mismatches | First Action ± SE | Continuation ± SE | Interaction ± SE |
|---|---:|---:|---:|---:|---:|
| A | 1023 | 0 / 0 | -0.006 ± 0.014 | -0.105 ± 0.043 | -0.020 ± 0.025 |
| B | 978 | 0 / 0 | -0.024 ± 0.018 | -0.126 ± 0.064 | -0.020 ± 0.029 |
| Pooled | 2001 | 0 / 0 | -0.015 ± 0.011 | -0.116 ± 0.038 | -0.020 ± 0.019 |

Both diagonal episodes matched batched evaluation on all 3,072 starts. The two policies consumed the same random streams at paired decisions. These interventions locate the damage within policy execution. They leave open which changes in fitted values, sampling, or optimization caused it.

## Change the Training Schedule

**Joint** uses the [earlier schedule](../../learning.md#separate-the-rate-from-the-root-rule). After the common first 256 updates it lowers the rate linearly toward 0.0003 and changes the backup to 10% epsilon-greedy. **Cosine** uses [`cosine_decay`](../../../../src/rl/training.rs) from 0.003 to 0.0003 over all updates and retains greedy backups. The last column pairs every row with Flat at 1,024 updates. Each of the three outcome counts is a mean per 128 starts.

| Schedule | Updates | Reward | Stops | Timeouts | Escapes | Reward vs Flat at 1,024 ± SE |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 256 | 1.6634 | 125.21 | 2.79 | 0.00 | +0.097 ± 0.053 |
| Flat | 512 | 1.6968 | 126.71 | 1.29 | 0.00 | +0.131 ± 0.042 |
| Flat | 1,024 | 1.5661 | 120.25 | 7.75 | 0.00 | +0.000 ± 0.000 |
| Joint | 256 | 1.6634 | 125.21 | 2.79 | 0.00 | +0.097 ± 0.053 |
| Joint | 512 | 1.6770 | 125.79 | 2.21 | 0.00 | +0.111 ± 0.046 |
| Joint | 1,024 | 1.7002 | 126.42 | 1.58 | 0.00 | +0.134 ± 0.044 |
| Cosine | 256 | 1.6277 | 123.04 | 4.96 | 0.00 | +0.062 ± 0.060 |
| Cosine | 512 | 1.6810 | 125.92 | 2.08 | 0.00 | +0.115 ± 0.042 |
| Cosine | 1,024 | 1.6660 | 124.83 | 3.17 | 0.00 | +0.100 ± 0.053 |

Joint recovered the average loss at 1,024 updates. Its two changes cannot be separated by this comparison. Cosine improved on the late Flat policy but lost ground between its own last two checkpoints in group A. The data support keeping the cheaper 512-update Flat checkpoint as a control.

## Decide Before the Final Checkpoint

At 512 updates, **early** uses [`select_by_return`](../../../../src/rl/_evaluation/_selection.rs) to compare the first two checkpoints on 32 common validation starts. When 512 fails to improve over 256 it stops and returns 256. Otherwise training continues and the best validation mean among all three wins. Ties favor the earlier checkpoint. **Post** always evaluates all three. We recorded both decisions on a second independent set of validation starts. The repeat column measures the policy selected by that second split on the same reserved test starts. Each difference compares against the indicated fixed training length within the same schedule.

| Selection | Test Reward | Repeat | Stops | Reward vs 512 ± SE | Reward vs 1,024 ± SE |
|---|---:|---:|---:|---:|---:|
| Flat early | 1.7165 | 1.7163 | 127.42 | +0.020 ± 0.007 | +0.150 ± 0.046 |
| Flat post | 1.7176 | 1.7168 | 127.42 | +0.021 ± 0.007 | +0.152 ± 0.045 |
| Joint early | 1.7157 | 1.7078 | 127.42 | +0.039 ± 0.013 | +0.015 ± 0.014 |
| Joint post | 1.7226 | 1.7221 | 127.46 | +0.046 ± 0.014 | +0.022 ± 0.013 |
| Cosine early | 1.7188 | 1.7088 | 127.54 | +0.038 ± 0.010 | +0.053 ± 0.032 |
| Cosine post | 1.7192 | 1.7228 | 127.50 | +0.038 ± 0.010 | +0.053 ± 0.032 |

The [paired gate](../../../../crates/validation/src/lib.rs) also compared all three policies using a 5% family risk per fit and split. Every comparison retained the 256-update fallback. With 32 trials and a wide return bound the gate offered little discrimination. Its decisions are recorded by Rust. The archive includes the validation means needed to reconstruct early and post selection, without the per-trial validation returns needed to recompute the gate.

## Count the Work

The table charges the last checkpoint inspected, including any training discarded after rollback. The simulator steps below cover validation alone. Add 4,096 collection steps for every rule. Fixed budgets require no validation. The three checkpoint counts refer to the primary split. Agreement counts the fits selecting the same checkpoint on both splits, out of 24.

| Selection | Updates | Validation Episodes | Validation Steps | Chose 256 / 512 / 1,024 | Agreement |
|---|---:|---:|---:|---:|---:|
| Flat early | 832.0 | 84.0 | 506.5 | 9 / 10 / 5 | 20 |
| Flat post | 1,024.0 | 96.0 | 590.7 | 6 / 10 / 8 | 20 |
| Joint early | 768.0 | 80.0 | 460.9 | 12 / 3 / 9 | 16 |
| Joint post | 1,024.0 | 96.0 | 554.0 | 6 / 3 / 15 | 19 |
| Cosine early | 810.7 | 82.7 | 501.8 | 10 / 6 / 8 | 14 |
| Cosine post | 1,024.0 | 96.0 | 576.6 | 7 / 6 / 11 | 16 |

Flat early saved 192 updates on average against the full run. Against fixed 512 it spent 320 additional updates and about 507 additional simulator steps for a gain of 0.020 ± 0.007 reward. These choices require simulator access and have different costs. This one task provides no basis for changing framework defaults.

The actual study always continued to 1,024 after recording the interim choice. Validation and test transitions never entered replay. Including both pilot repeats, the study ran 78 fits, 79,872 updates and 5,111,808 draws. The simulator executed 423,289 steps across collection, validation, testing and 46,697 steps of crossed diagnostics. Collection happened once per seed and repeat.

## Recompute Offline

The [records](../../../../crates/bench/measurements/index.md#learning-replay) contain one row per training run. Crossed paths are in test-start order. The [standard-library script](report.py) prints the five tables and actual costs. Use `--json` for seed-level results and both validation splits. The export contains 726 distinct combinations of fit, schedule and start with at least one failure. The repeated pilot appears once. Start IDs are zero-based within the ordered test seed. Run from the repository root.

```sh
study=docs/performance/learning/braking
python3 -B -S "$study/report.py"
python3 -B -S "$study/report.py" --failures > failures.csv
python3 -B -S "$study/report.py" --failures 6231944
python3 -B -S "$study/test_braking.py"
```

## Repeat Training

Use a disposable checkout. The [patch](replay.patch) exposes the training callback and adds a temporary Rust test. The run used Rust 1.100.1 and Burn 0.22.1 on one [HW1](../../../../crates/bench/measurements/hardware.md) core with the Flex CPU backend. The example runs in debug mode. Other correctness work used the same host. No timings are compared. This script pins the job to CPU 1. Choose another available core when needed. It leaves the new records in a temporary directory and removes the patch on exit.

```sh
(
    set -eu
    study=docs/performance/learning/braking
    out=$(mktemp -d)
    echo "$out"
    git apply --check "$study/replay.patch"
    git apply "$study/replay.patch"
    trap 'git apply -R "$study/replay.patch"' EXIT
    export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0
    export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for panel in pilot a b
    do
        BRAKE_PANEL=$panel taskset -c 1 cargo test --locked -j1 --manifest-path crates/burn/Cargo.toml \
            --no-default-features --features cpu,search --example braking offline_late_validation \
            -- --test-threads 1 --nocapture >"$out/$panel.log" 2>&1
        sed -n 's/^BRAKE //p' "$out/$panel.log" >> "$out/records.jsonl"
    done
    python3 -B -S "$study/report.py" --input "$out/records.jsonl"
    cmp "$study/records.jsonl" "$out/records.jsonl"
)
```

The final byte comparison detects numerical differences as well as changed decisions. Inspect the new records on a different backend before interpreting a mismatch.
