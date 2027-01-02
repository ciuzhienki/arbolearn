# Grouped Adam Checks on DQN and Double DQN

On one NVIDIA A16, the combined gradient check lowered P50 in **36 of 36 pairs** and P95 in **33 of 36**. Median paired reductions in P50 ranged from 2.4% to 6.3%. All checks on losses, Q values, weights, actions, and returns passed. The result supports using the combined check for these fixed replays. The short fits leave substantial room for policy improvement.

This comparison tests whether moving gradient validation into a grouped Adam update preserves control outcomes. The candidate uses the [current implementation](../../../../../../../burn/src/_adam/cube.rs). The [reference patch](../separate.patch) restores the separate gradient check. Both workers run Rust and Burn. The [supervised experiment](../README.md) evaluated an earlier prototype. Neither comparison measures JAX.

## Workloads and Timing

The [controller](qa_rolling.py) runs both methods on each [finite decision process](../../../../../../../burn/bench/q_control/problem.rs). FrozenLake has stochastic movement, inventory control has uncertain demand and state-dependent legal orders, and CliffWalking has a large penalty for falling. Replay covers shuffled state and legal action pairs with sampled outcomes. Each task uses a different shape, so differences between tasks cannot isolate the effect of batch size.

| Task | Batch | Hidden Units |
| --- | --- | ---: |
| lake | 17 | 31 |
| inventory | 1 | 33 |
| cliff | 128 | 127 |

Each case uses six seeds from 8501 through 8506. The controller shuffles cases within each seed and starts each build first three times per case. Workers run one at a time. Both builds and both methods share the replay, feature map, legal order, and initial weights for each task and seed. The learning rate is 0.004 and the discount is 0.95.

Each [fit](../../../../../../../burn/bench/q_control/rolling.rs) starts from the same initial state and performs 64 updates in eight groups of eight. The target network follows the online network every seven updates, so the last copy occurs at step 63. Inputs stay on the device. Each worker reuses a CUDA graph and reads the losses together after all eight groups. The [timer](../../../../../../../burn/bench/q_control/timing.rs) includes state initialization for the replay, group input refreshes, and completion. It excludes the separate weight export, CPU policy evaluation, and communication with Python.

## Fit Latency and Throughput

The first three fits warm up each worker. The next 41 fits give a process P50 at rank 21 and a P95 at rank 39. Times show the median over six processes per build in milliseconds. Throughput divides the number of training rows in one fit by that median P50 before rounding. Timing and throughput columns list **reference / candidate**. Paired ratios divide candidate by reference within each seed and then take the median. Ratios and lower counts list **P50 / P95**. Counts give the number of pairs with a ratio below one.

| Task | Method | P50 | P95 | Rows per Second | Paired Ratios | Lower Counts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lake | DQN | 2.885 / 2.796 | 2.921 / 2.808 | 377,090 / 389,148 | 0.9727 / 0.9608 | 6 / 5 |
| lake | Double DQN | 3.430 / 3.324 | 3.481 / 3.384 | 317,237 / 327,313 | 0.9702 / 0.9718 | 6 / 6 |
| inventory | DQN | 1.684 / 1.584 | 1.795 / 1.665 | 38,009 / 40,402 | 0.9371 / 0.9129 | 6 / 5 |
| inventory | Double DQN | 1.996 / 1.901 | 2.043 / 1.938 | 32,071 / 33,662 | 0.9538 / 0.9486 | 6 / 6 |
| cliff | DQN | 4.049 / 3.944 | 4.134 / 4.036 | 2,023,232 / 2,077,291 | 0.9744 / 0.9862 | 6 / 5 |
| cliff | Double DQN | 4.821 / 4.713 | 4.892 / 4.811 | 1,699,385 / 1,738,128 | 0.9763 / 0.9786 | 6 / 6 |

Each metric has six process pairs. The 41 fits in a process share the same graph and replay. The biggest proportional reduction occurs for single-row inventory updates, where the reference took about 1.7 ms per DQN fit.

### Sensitivity to Worker Order

All three P95 increases occurred in ordinary DQN. This post hoc split shows the median paired P95 ratio for each startup order and identifies every slower candidate. Each order has only three seeds. Their median ratios all favor the candidate, but on CliffWalking with the candidate first, the difference is below 0.3%. The two orders use different seeds, so this split cannot isolate the cause.

| Task | Method | Reference First | Candidate First | Slower Seed and Ratio |
| --- | --- | ---: | ---: | ---: |
| lake | DQN | 0.9668 | 0.9500 | 8504 (1.0138) |
| lake | Double DQN | 0.9704 | 0.9734 | none |
| inventory | DQN | 0.9171 | 0.9087 | 8501 (1.0102) |
| inventory | Double DQN | 0.9488 | 0.9485 | none |
| cliff | DQN | 0.9712 | 0.9977 | 8506 (1.0076) |
| cliff | Double DQN | 0.9825 | 0.9718 | none |

## Setup and Memory

Setup starts after constructing the decision process and replay. It covers model creation, input preparation, graph recording, exporting the initial weights, and a device wait. First fit is the first warmup fit. Both columns report process medians in milliseconds. These timings exclude process launch and data generation. The experiment did not clear persistent caches between processes. Median setup exceeded 500 ms in every case, much longer than one warm fit. A service must reuse the recording to spread this cost across fits.

Peak RSS and reserved memory show maxima across processes in MiB. The worker reads the host high-water mark and samples the device allocator after the timing block, before the separate weight check. Reserved bytes include unused capacity in the pool. They cannot establish peak device use.

| Task | Method | Setup | First Fit | Peak RSS | Reserved |
| --- | --- | ---: | ---: | ---: | ---: |
| lake | DQN | 742.53 / 734.60 | 40.099 / 40.099 | 459.32 / 459.25 | 22.00 / 22.00 |
| lake | Double DQN | 764.72 / 715.61 | 40.621 / 39.759 | 455.30 / 455.38 | 22.00 / 22.00 |
| inventory | DQN | 627.94 / 596.28 | 39.711 / 39.441 | 453.31 / 453.37 | 22.00 / 22.00 |
| inventory | Double DQN | 615.81 / 602.30 | 39.495 / 37.170 | 449.33 / 449.32 | 22.00 / 22.00 |
| cliff | DQN | 768.37 / 765.91 | 39.745 / 40.098 | 442.98 / 442.12 | 26.00 / 26.00 |
| cliff | Double DQN | 774.38 / 781.33 | 41.276 / 42.608 | 425.65 / 425.67 | 26.00 / 26.00 |

## Policy and Numerical Checks

The worker returns all 64 step losses and every legal Q value for the last fit of each block. The controller compares the warmup and measured outputs, then checks the builds against each other. A separate `verify` request repeats the same fit and exports the online and target weights. Comparisons use the f32 bits. The second worker evaluates both policies and identifies any states with different greedy actions. Both workers must agree on the scores.

Start and Mean show expected discounted return over 256 transitions, respectively from the initial state and uniformly over states with legal actions. Q RMSE measures the root mean squared error over legal actions against value iteration. Scores average the six seeds. Start Range gives the minimum and maximum across seeds. Matched counts pairs passing all checks.

| Task | Method | Matched | Start | Start Range | Mean | Q RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lake | DQN | 6 | 0.0600354 | 0.0000000 to 0.1152623 | 0.1924606 | 0.1405621 |
| lake | Double DQN | 6 | 0.0600354 | 0.0000000 to 0.1152623 | 0.1924606 | 0.1369669 |
| inventory | DQN | 6 | 2.2671967 | -5.1934102 to 9.0649744 | 1.6081478 | 10.3643673 |
| inventory | Double DQN | 6 | 2.2671967 | -5.1934102 to 9.0649744 | 1.6081478 | 10.3647751 |
| cliff | DQN | 6 | -19.9999603 | -19.9999603 to -19.9999603 | -18.5785036 | 27.2625822 |
| cliff | Double DQN | 6 | -19.9999603 | -19.9999603 to -19.9999603 | -18.5785036 | 27.2599555 |

For both methods, every CliffWalking policy received approximately −19.9999603 from the start. This is the discounted cost of 256 steps at −1 each, given by `-(1 - 0.95^256) / 0.05`. In this [deterministic environment](../../../../../../../envs/src/grid.rs), a fall would reset the agent to the start and a goal would end the episode. The observed return indicates that the greedy policy reached neither. The inventory returns also vary widely with the seed. Matching the reference after 64 updates establishes numerical agreement only for these trajectories.

The [1,024-update comparison](../../../../quality/README.md) continues the same replay prefixes and checks final policies against JAX. The [target controls](../../../../quality/targets/README.md) distinguish training on fixed labels from learning a moving bootstrap target.

## Check the Archive

The [archive](../../../../../../measurements/index.md#supervised-controls) has uncompressed SHA-256 `9ec5e25255f09f63217a9ca1f7712f9d57d49c8bb31ebee4c1abd16bb6d6324a`. It keeps timings, scores, legal orders, loss traces, Q values, weights, memory readings, and the digests of both binaries, replay data, and initial parameters. The [reviewer](review.py) stores the weights as little-endian f32 hexadecimal strings. It rebuilds the original JSON and checks each pair against its original SHA-256 before computing the tables. The [tests](test_review.py) cover missing trials, altered weights, changed policies, and the direction of paired ratios.

Run the [shared archive checks](../README.md#verify-the-archive) from the repository root with Python 3.11 or later. They restore both reports from `supervised-controls` and run both reviewers and test suites without a GPU. In the same shell, use `python3 -BS "$out/tree/crates/$d/control/review.py" --raw DIR --readme` to check the original worker records against this archive.

## Reproduce on One A16

Use Bash from the repository root with Git, Python 3.11 or later, and an idle A16 with CUDA 13 and `nvidia-smi`. The recorded run used Rust 1.100.1 and driver 580.178.04. The [worker](../../../../../../../burn/bench/q_control.rs) requires a release build. Build the current production code first. For the reference, apply only the [six files that change the gradient check](../README.md#reproduce-the-two-builds). Both builds use the same current lockfile and features. Later source changes can affect worker digests and timing.

```bash
set -euo pipefail
out=$(mktemp -d)
echo "$out"
python3 -BS scripts/measurements.py sources --current --output "$out/tree"
study=$out/tree/crates/bench/compare/training/supervised/controls/guard/control
unset CUBECL_ENVIRONMENT CUBECL_TRACE_GUARDS CUDA_LAUNCH_BLOCKING MCTS_BENCH_PROFILE
(
    cd "$out/tree"
    export GIT_CEILING_DIRECTORIES="$out"
    export CUDARC_CUDA_VERSION=13000 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$out/build"
    cargo fetch --locked --manifest-path crates/burn/Cargo.toml --target x86_64-unknown-linux-gnu
    for arm in candidate reference; do
        if [[ $arm == reference ]]; then
            git apply --directory=crates \
                --include=crates/burn/src/{_adam/{check,check/cuda,cube,cube/rolling},_capture/groups,_parallel}.rs \
                "$study/../separate.patch"
        fi
        cargo build --locked --offline --release --manifest-path crates/burn/Cargo.toml \
            --no-default-features --features profile-rolling,cube-blas --example q_control
        cp "$CARGO_TARGET_DIR/release/examples/q_control" "$out/$arm"
    done
)
python3 -BS "$study/qa_rolling.py" "$out/reference" "$out/candidate" "$out/run"
python3 -BS "$study/qa_rolling.py" --review "$out/run"
```

The last command rechecks the saved results without a GPU. Use a new directory for each run. The controller checks for other GPU processes before the experiment and after each pair. These samples cannot rule out short overlaps or changes in clock frequency.
