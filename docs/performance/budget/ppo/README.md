# Which Return Should a PPO Policy Learn From?

Keep **GAE as the default**. In four-job scheduling, calibrating against an independent rollout that begins with the **same first action** reduced the mean cost gap from 1.5055% to 0.4495%. It still lost to GAE at equal training samples and equal environment cost. In continuous control, every policy reached every test goal. The return differences were small and sensitive to the last partial update.

## A New 32-Seed Comparison

The [pilot](#eight-seed-pilot) motivated one change. The state reference samples its own first action. The action reference plays the candidate's first action from the same reset. The reference has its own simulator and random stream in both cases. No pilot seeds enter this comparison.

### Dispatch

Each greedy policy scheduled 512 new queues per seed. Lower gaps are better. The two fitted policies and the longer GAE control each used 40,960 environment steps. Both fits devoted half of those steps to calibration.

| Policy | Mean Gap above Optimum | Optimal Orders Out of 16,384 | Mean Nominal Horizon |
| --- | ---: | ---: | ---: |
| GAE, 20,480 training samples | 0.2002% | 12,479 | 4 |
| GAE, 40,960 training samples | 0.1265% | 13,011 | 4 |
| State reference | 1.5055% | 8,206 | 2.74 |
| Action reference | 0.4495% | 11,022 | 3.05 |

The action reference improved on the state reference on **29 of 32 seeds**. Mean improvement was 1.056 percentage points, with a paired 95% bootstrap interval of [0.695, 1.506]. It worsened seeds 12313, 12318, and 12330 by 0.100, 0.197, and 0.142 points. Average one-step mass fell from 32.8% to 25.6%. Nominal horizons refer to the frozen mixtures before shortening at actual cuts.

GAE still had the lower gap on 24 seeds at equal training samples and 29 at equal environment steps. The action fit's average losses were 0.249 [0.127, 0.395] and 0.323 [0.199, 0.467] points respectively. The state reference lost 30 and 31 times.

### Reach

Success saturated at 4096 out of 4096 starts per policy. Mean undiscounted return was 2.3020 with GAE at equal samples, 2.3050 with state fitting and 2.3033 with action fitting. The direct action minus state difference was −0.00169 [−0.00594, 0.00252]. The comparison holds training samples fixed. Natural termination makes actual reference lengths differ.

At matched total steps the return differences from GAE were −0.00031 [−0.00580, 0.00517] for state fitting and −0.00352 [−0.00824, 0.00117] for action fitting. The two baselines required a partial last update in 31 and 32 runs respectively, adding 4 to 16 optimizer steps. Before that update the action contrast was −0.00601 [−0.01109, −0.00107]. That sensitivity check gives GAE slightly less work. A zero success-rate difference here gives little evidence about harder tasks.

### Cost

The table gives medians across training seeds. Ratios compare whole fits to GAE at the same number of training samples. Calibration covers the independent rollouts and horizon fitting. It runs once per policy version.

| Task | Reference | Environment Step Ratio | Wall Time Ratio | Time for 80 Updates | Of Which Calibration |
| --- | --- | ---: | ---: | ---: | ---: |
| Dispatch | State | 2.000 | 1.070 | 266 ms | 13.4 ms |
| Dispatch | Action | 2.000 | 1.075 | 267 ms | 13.4 ms |
| Reach | State | 1.461 | 1.063 | 223 ms | 9.2 ms |
| Reach | Action | 1.463 | 1.064 | 223 ms | 9.3 ms |

These simulators are cheap. Charging the same number of transitions lets GAE train on more samples and perform more optimizer steps. With this accounting the action fits took 0.537 and 0.725 times the extended GAE wall times on Dispatch and Reach. Neither comparison holds wall time fixed.

## A Shorter Horizon Can Hide the Action's Effect

For a state value, an independent reference can begin with a different action. This matters for the actor. Let the two possible first actions be −1 and +1 with equal probability. The first reward is zero. The next state remembers the action and pays its sign on termination. Set the discount to one and the critic to zero.

A return mixture with weight `w` on two steps and the rest on one step predicts `w × action`. Against an independent state reference the expected squared error is `1 + w²`, minimized at **zero**. Every first-step actor advantage then vanishes. If the separate simulator starts with the recorded action, the error is `(1 − w)²`, minimized at **one**. For a logistic policy with equal initial probabilities the first-decision objective gradient is `w / 2` before normalization. The [executable check](../../../../crates/bench/compare/budget/ppo/pfit.rs) fits both plans and computes the gradients through the same state-return primitive as PPO.

The example separates the two calibration objectives. It cannot identify the full cause of a training failure with a learned critic, shared network, normalized advantages, and clipped policy updates.

## Eight-Seed Pilot

With independent first actions, the fitted policies lost on **all eight Dispatch seeds** against both GAE controls. This prompted the [second experiment](protocol.md#follow-up-after-seeing-the-pilot). All pilot cases remain in the [archive](../../../../crates/bench/measurements/index.md#budget-ppo).

| Pilot Outcome | State Fit | GAE, Equal Training Samples | GAE, Equal Environment Steps |
| --- | ---: | ---: | ---: |
| Dispatch mean gap above optimum | 2.155% | 0.164% | 0.141% |
| Dispatch optimal schedules out of 4096 | 2040 | 3158 | 3210 |
| Reach successes out of 1024 | 1024 | 1024 | 1024 |
| Reach mean return | 2.2912 | 2.2942 | 2.2885 |

The median paired Dispatch loss at equal samples was 0.724 percentage points. Seeds 65537 and 589182 had gaps of 7.754% and 5.396% with fitting. The reset-state fit assigned 33.4% mean weight to one step. Its mean nominal horizon was 2.71 decisions before any shortening at a terminal. The dispatch baseline uses full returns. On Reach all policies reached the goal. The paired mean return differences were −0.0031 at equal samples and +0.0027 at equal environment steps.

## Reproduction

The [protocol](protocol.md) specifies which runs share an initial state, first action, and evaluation stream. The [archive checker](../../../../crates/bench/compare/budget/ppo/report.py) verifies the complete panels and optimizer and environment counts. It regenerates all Dispatch job durations independently and replays the Reach stopping draws to bound reference length. The repeated equal-sample controls in the follow-up must agree exactly on all four evaluation fields.

Replaying pilot index zero with the extended driver reproduced every non-timing field in all seven rows. The archive retains the original measurements once. It contains 56 pilot and 447 follow-up rows, including each partial-batch sensitivity score. Run the analysis from the repository root with only the Python standard library.

```sh
study=crates/bench/compare/budget/ppo
python3 "$study/report.py"
python3 "$study/test_horizons.py"
```

To repeat training, prepare a fresh copy of the Burn package. The [preparation script](../../../../crates/bench/compare/budget/ppo/prepare.py) extracts both simulators from the examples and retains the original lockfile. Use a fresh output directory. The recorded runs used the CPU Flex backend, Rust 1.100.1 on [HW1](../../../../crates/bench/measurements/hardware.md), 3.5 vCPUs and no core pinning. They ran serially. Wall times include calibration, rollout collection, and updating. They omit process startup, network construction, and scoring.

```sh
set -eu
study=crates/bench/compare/budget/ppo
run=$(mktemp -d)
python3 "$study/prepare.py" "$run/burn"
export CARGO_TARGET_DIR="$run/target" RAYON_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cargo build --release --locked --offline --manifest-path "$run/burn/Cargo.toml" \
    --no-default-features --features cpu --example pfit_dispatch --example pfit_reach
cargo test --release --locked --offline --manifest-path "$run/burn/Cargo.toml" \
    --no-default-features --features cpu --example pfit_dispatch fitting_state_noise
for i in 0 1 2 3 4 5 6 7 $(seq 12300 12331); do
    for task in dispatch reach; do
        "$CARGO_TARGET_DIR/release/examples/pfit_$task" "$i"
    done
done > "$run/paired.jsonl"
python3 "$study/report.py" --archive "$run/cases.csv" "$run/paired.jsonl"
```

The offline commands assume the locked dependencies are already cached. Keep other builds and trials off the machine during timing comparisons. Time ratios are medians of paired run ratios. The descriptive 95% intervals use percentiles of the paired mean across training seeds. The eight-seed panel enumerates all `8^8` bootstrap resamples with multiplicities. The 32-seed panel uses 16,384 resamples with seed 20261227. Positive differences favor the fitted arm in each comparison, or the action reference in a direct comparison with the state reference.
