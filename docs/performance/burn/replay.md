# Replay a Fit or an Update

A search learner can revisit the same observations with new targets. A fixed training schedule and an individual update expose different work to the compiler. The [comparison protocol](../burn.md#compare-the-same-observable-work) distinguishes them. The GPU control runs use [HW5](../../../crates/bench/measurements/hardware.md) and two logical CPUs. The Burn build uses eager execution with the graph, row loss, Adam, root, and matrix product extensions. The JAX peer uses its native Adam powers unless specified. All ratios divide Rust time by peer time within a pair, then take the median across pairs. Ratios below one favor Rust.

The [CPU experiments](cpu/README.md) compare changes to Burn and its allocator traffic. The [single update tests](updates/README.md) cover host scheduling, [memory over time](updates/roots.md), and [fit length](updates/scaling.md).

## A Fixed Sequence of Updates

Double DQN selects a legal action with the online network and reads its score from a delayed copy. Immediately after a scheduled copy, both predictions in the **next** update are equal. The [fit loop](../../../crates/burn/src/dqn/_prepared.rs) can use a single prediction for both roles. It forgets this fact at the next update. A newly started fit knows nothing about earlier synchronization. In particular a restored target may differ from the online model.

The Double DQN fits on lake, cliff, and inventory used 35 steps of 17 rows, hidden width 31. The [traces](../../../crates/bench/measurements/samples.md) (`traces.csv`) count 1,016 kernels in the previous fit, including 315 matrix products. Synchronizing every step saves two products for each of the last 34 updates. The new counts are 880 and 247. Synchronizing every eight saves eight products. The new counts are 1,000 and 307. Each trace covers 11 fits. A copy on the last step cannot save work within that fit.

| Device | Sync Every | Median Ratio | P95 Ratio | Cases |
| --- | ---: | ---: | ---: | --- |
| Arm | 1 | 0.897--0.932 | 0.902--0.936 | `copy-1` |
| Arm | 2 | 0.936--0.952 | 0.878--0.953 | `copy-2` |
| Arm | 8 | 0.981--1.000 | 0.967--0.988 | `copy-8` |
| Arm | 64 | 0.973--0.995 | 0.974--0.991 | `copy-64` |
| HW5 | 1 | 0.843--0.877 | 0.847--0.875 | `reuse-vs-joint-1` |
| HW5 | 8 | 0.983--0.984 | 0.982--0.989 | `reuse-vs-joint-8` |
| HW5 | 64 | 0.997--1.002 | 0.967--1.002 | `reuse-vs-joint-64` |

The reference uses the same algorithm before sharing the prediction. On [Arm](../../../crates/bench/measurements/index.md#burn-control), each task and interval used one logical CPU and 14 fresh pairs of workers. The workers in each pair coexisted and ran 41 timed fits apiece. On the [HW5](../../../crates/bench/measurements/samples.md) (`ab.csv`), each of the nine cases reused two workers for ten pairs of blocks, alternating which worker ran first. Each worker spent at least 800 ms on warmup fits before each block of 39 timed fits. All 90 training pairs had identical readings at the four clock endpoints.

The two builds agreed exactly on every loss, final parameter, and legal score. With a 64-step interval there is no copy. The Arm controls with plain DQN and fixed returns at interval eight also moved by about 1--2%. Treat differences of that size cautiously.

### Check against JAX

The [`seeded-primary` series](../../../crates/bench/measurements/samples.md) (`control.csv`) ran 14 fresh isolated process pairs per task. A fixed seed determined which worker ran first in each pair. Each worker made two warmup calls per operation and spent at least 1,100 ms on additional training before each timed block. The first block contained 45 fits and the second contained 51 predictions. Both workers used the same replay on the device, started each fit from the same initialization with new Adam moments, and returned the entire loss vector. The table pools timed fits within each task. Times are in microseconds and rates are in rows per second, using 595 transitions per fit.

| Task | Rust Median | JAX Median | Rust P95 | JAX P95 | Rust Rate | JAX Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | 2,238 | 2,588 | 2,258 | 2,767 | 265,861 | 229,869 |
| Cliff | 2,514 | 2,668 | 2,543 | 3,245 | 236,686 | 223,015 |
| Inventory | 2,458 | 2,701 | 2,480 | 2,828 | 242,073 | 220,264 |

All 42 training pairs passed the 5% endpoint clock check. Paired median ratios were 0.866--0.942. Paired P95 ratios were 0.846--0.920. The largest absolute Q difference was 0.0000062. All greedy actions matched.

An earlier series with alternating order (`sync-primary`) gave 0.867--0.939 and 0.845--0.926. Both series used JAX 0.12.2, worker `ba6b181ee2ac`, and the same three replay digests. The Rust executable changed from `49e396a46cdf` to `ce05b237b80a`, so the comparison cannot isolate the effect of order.

For `seeded-primary`, peak RSS ranged from 350 to 351 MiB for Rust and 786 to 789 MiB for JAX. Resident GPU memory was 146 and 376 MiB respectively. The [driver](../../../crates/bench/compare/training/control.py) reads memory after training and prediction, before weight verification. The [report](../../../crates/bench/compare/training/control_results.py) takes the maximum of each reading across workers per task. GPU snapshots can miss temporary allocations.

On [Arm with two logical CPUs](../../../crates/bench/measurements/index.md#burn-control), each implementation used 14 isolated pairs per task and 115 timed fits per worker. The `mix-burn-primary` ratios were 1.736--2.353 and 1.497--2.145 with inline JAX dispatch. The separate fixed MLP implementation (`mix-schedule-primary`) took 0.337--0.403 and 0.276--0.330 times its own JAX peer. It uses a packed transfer format and covers a narrower class of workloads. The general Burn training loop still costs more than a compiled scan on this CPU.

```sh
python3 crates/bench/compare/training/control.py "$bin" --cuda --workers 2 \
    --engine graph --inference graph --task lake cliff inventory --method double \
    --steps 35 --batch 17 --hidden 31 --sync 8 --first-operation train \
    --precondition-with-training --warmup 2 --warmup-ms 1100 \
    --blocks 14 --repeat 45 --infer-repeat 51 --order-seed 76210 \
    --diagnostics --max-clock-spread 0.05 --gate --json /tmp/fixed.json
```

The command runs the same protocol on the supplied executable. See the [build command](../burn.md#reproduce-the-fit) and [paired timing guide](../regression/pairs.md). The scope excludes problem generation, compilation, and capture from warm calls. Each result separately records setup and first-call time.

## Place the Host Threads

Can a CPU scheduling delay explain the [original large gap](../burn.md#why-the-original-run-was-so-slow)? Compare one binary against itself. Both processes have two logical CPUs available. After setup but before warmup, pin the caller to one CPU and both CubeCL service threads to the other. The peer either places those three threads on the same CPU or keeps the original two-CPU masks. Leave driver threads alone. Use fresh isolated pairs. The core index is zero on cliff and one on lake. All networks, loss vectors, and scores agreed exactly on the two sides of each pair. The table uses milliseconds.

| Work | Task | Separate Median | Together Median | Service Runnable Wait per Block | Clock Matches |
| --- | --- | ---: | ---: | ---: | ---: |
| 12 eager updates | Cliff | 6.47 | 55.76 | 14 → 1,058 | 0/8 |
| 12 eager updates | Lake | 6.62 | 54.97 | 3 → 1,039 | 0/8 |
| 35 recorded updates | Cliff | 2.51 | 2.48 | 9 → 146 | 12/12 |
| 35 recorded updates | Lake | 2.24 | 2.21 | 21 → 122 | 12/12 |

These are medians of block medians in [placement.csv](../../../crates/bench/measurements/index.md#burn-control). The wait column sums runnable time across sampled service threads within a block before taking its median. With eager submission the caller repeatedly needs work from the service thread it competes with. On a shared CPU, the median cliff block lasted 1,409 ms. Median caller CPU time was 1,054 ms and median service wait was 1,058 ms. The clock endpoints also changed, so the latency ratio cannot isolate placement alone. The [CPU queue experiment](../burn.md#a-queue-boundary-reproduces-the-delay-without-a-model) removes that confound.

One replay submits the entire schedule. Waiting can overlap execution on the GPU. The extra runnable time in the recorded trials did not predict a longer median fit. Against the unpinned peer, recorded training median ratios were 1.000 on cliff and 1.001 on inventory. For eager cliff, forcing separate CPUs was slower than leaving both masks unchanged, with only two matching pairs. No default affinity change follows from these diagnostics.

```sh
python3 crates/bench/compare/cubecl/placement.py "$bin" --client 0 --pair together \
    --engine burn --task cliff --steps 12 --method double --first-operation train \
    --precondition-with-training --warmup 2 --warmup-ms 900 --order-seed 76210 \
    --blocks 8 --repeat 25 --infer-repeat 512 --max-clock-spread 0.05 \
    --check-trace --json /tmp/placement.json
```

For `seat-*`, change the engine to `graph` and set 35 steps, 12 blocks, and 89 repeats. For `issue-*`, use the eager command above. Each engine runs four combinations of client, placement, and task. Those are `0 together cliff`, `1 together lake`, `0 default cliff`, and `1 default inventory`. See [ab.csv](../../../crates/bench/measurements/samples.md) for the other timings including inference. The diagnostic rejects regression gates.

## Refresh the Supervised Data

See the [paired update measurements](updates/README.md) for a step comparison with JAX, host scheduling effects, and the cost of grouping safety checks.

The [single-update interface](../../design/learning.md#replay-a-supervised-update) stages parameters and inputs in private slots. It records supervised forward and backward operations including gradient validation. The learner can change the data, labels, and learning rate between calls. Adam state stays live. DQN continues to select and evaluate successor actions with the current networks. The policy learner can change masks or train the value head on separate observations.

The [profile](../../../crates/bench/measurements/samples.md) (`traces.csv`) of nine 12-step Q fits (`safe-grad`) shows 108 launches of the backward graph, 3,348 kernels, 972 matrix products, and 108 downloads totaling 432 bytes. No data traveled from the host to the GPU in the measured window. A graph can retain old input data if a device copy fails. Check every destination before replay. A successful read of the loss alone also cannot establish whether the subsequent optimizer kernels launched.

The [policy experiment](../../../crates/burn/bench/graph/planning.rs) alternates eager and recorded updates in one process. Each side starts at the same weights and cycles through seven prepared batches with changing inputs, masks, and labels. It warms a separate learner for at least 350 ms before timing 64 steps. Both modes read a loss and synchronize after every update. Each pair checks all losses and final weights to absolute tolerance 0.00002.

| Model | Rows | Value Inputs | Median Ratio | P95 Ratio | Recorded Rate | Eager Rate | Pairs with Both Clocks Covered |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| MLP, width 7 | 1 | Shared | 0.347 | 0.486 | 1,576 | 644 | 6/10 |
| MLP, width 31 | 17 | Separate | 0.378 | 0.407 | 1,871 | 618 | 8/10 |
| MLP, width 95 | 63 | Shared | 0.431 | 0.572 | 1,854 | 757 | 7/10 |
| Residual | 17 | Separate | 0.270 | 0.321 | 1,282 | 347 | 7/10 |

The table includes all [80 blocks](../../../crates/bench/measurements/index.md#burn-control) labeled `policy-safe`. Rates are medians of updates per second across blocks. The sampler covered 66 blocks and both sides of 28 pairs. Coverage requires readings before and after the block, at least two inside, no missing readings, and no gap above 12 ms.

Of those 28 pairs, 26 had a lowest clock reading at least 95% of the highest across both blocks, including the two readings bracketing each block. Restricting the calculation to those pairs gives median ratios of 0.436, 0.399, 0.438, and 0.275 in table order. These are within-process diagnostics. They cannot establish a speedup against JAX.

```sh
python3 crates/bench/compare/cubecl/gradient_clocks.py --interval-ms 6 \
    --json /tmp/supervised.json -- cargo test --release --locked \
    --manifest-path crates/burn/Cargo.toml --no-default-features \
    --features profile-graph,resident,mlp-plan,cube-adam,cube-root,cube-loss,cube-blas \
    --lib -- --test-threads=1 --ignored --nocapture measure_recorded_supervised_updates
```

## Check the Policy after 128 Steps

The [quality records](../../../crates/bench/measurements/index.md#burn-precision) cover lake, cliff, and inventory on seeds 76200 through 76209. The original `qlearn-*` trials ran Burn and the fixed MLP on Arm at 1 × 7, 17 × 31, 23 × 61, and 63 × 95. HW5 ran recorded fits at 17 × 31 and 63 × 95 with target intervals one and eight respectively. All 240 CPU and 60 GPU comparisons matched JAX on greedy actions and starting returns.

**Matching Adam powers reduced the worst HW5 weight gap from 0.0352 to 6.26e-7.** The original HW5 trials used Rust executable `ce05b237b80a`. To test sensitivity to rounding, we repeated the wide case with both power conventions on one executable, `ec25bd3d39c4`. The Arm comparisons used `18e2e70019b0`. All six series below used JAX 0.12.2 and worker `ba6b181ee2ac`. Within each pair of series, all 30 replay digests matched and Rust returned identical loss vectors and legal Q values.

Rust uses integer powers for Adam bias correction. Native JAX computes the corrections inside the scan. With [`--jax-powi`](../burn.md#which-differences-affect-the-policy), the worker prepares two float32 coefficients per step using integer powers. This changes the inputs to the compiled scan. Keep native JAX as the primary comparison.

Each row covers 30 Double DQN fits of 128 updates with 63 rows, 95 hidden units, and a target copy every eight updates. The columns give maximum absolute differences over final legal Q values, all 128 losses, and final online and target weights. Different cases can set each maximum.

| Device and Learner | Trial | JAX Powers | Q | Loss | Weight |
| --- | --- | --- | ---: | ---: | ---: |
| HW5 graph | `qnative-gpu-wide` | Native | 9.992e-3 | 4.921e-4 | 3.520e-2 |
| HW5 graph | `qpow-gpu-wide` | Integer | 3.815e-6 | 4.768e-6 | 6.258e-7 |
| Arm Burn | `qlearn-burn-wide` | Native | 9.985e-3 | 4.919e-4 | 3.520e-2 |
| Arm Burn | `qpower-burn-wide` | Integer | 5.722e-6 | 3.815e-6 | 4.768e-7 |
| Arm fixed MLP | `qlearn-schedule-wide` | Native | 9.987e-3 | 4.921e-4 | 3.520e-2 |
| Arm fixed MLP | `qpower-schedule-wide` | Integer | 6.161e-4 | 2.575e-5 | 4.331e-3 |

Inventory seed 76203 accounted for all three native HW5 maxima. With integer powers its Q gap fell to 1.907e-6 and its weight gap to 1.788e-7. Both gaps shrank in every HW5 case. The loss gap shrank in 27 cases, stayed equal in two, and grew from 2.861e-6 to 4.768e-6 on cliff seed 76208.

The [Arm trajectories](../../../crates/bench/measurements/index.md#burn-precision) estimate the inputs to ReLU in float64 from the weights before each update. On inventory seed 76203, Rust and native JAX first gave opposite signs at update 92. Matching powers removed that split on Arm. The fixed MLP still showed a split at update 100 on cliff seed 76207. These estimates cannot identify the first differing operation on HW5.

All 610 greedy choices per row agreed across the ten seeds and 61 live states. The [policy evaluator](../../../crates/burn/bench/q_control/problem.rs) also reported equal returns at the start and averaged over live states. The policy gate checks these returns across seeds and repeated results within each worker. The runs omit `--check-trace` so they can measure differences in Q values, losses, and weights across workers. Equal choices here give no guarantee for other masks or longer fits.

To repeat the HW5 comparison, use the [public CUDA build](../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies) with two logical CPUs. The workers coexist. Each operation has two warmup calls and one block of two calls. The seed is the unit of comparison. This protocol makes no latency claim.

```sh
bin="$target/cube-blas"
check_policy_powers() {
    python3 crates/bench/compare/training/control.py "$bin" --cuda --workers 2 \
        --task lake cliff inventory --method double \
        --seed 76200 76201 76202 76203 76204 76205 76206 76207 76208 76209 \
        --steps 128 --batch 63 --hidden 95 --sync 8 --boundary fit \
        --engine graph --inference graph --first-operation train \
        --warmup 2 --blocks 1 --repeat 2 --infer-repeat 2 \
        --diagnostics --policy-gate "$@"
}
check_policy_powers --json qnative-gpu-wide.json
check_policy_powers --jax-powi --json qpow-gpu-wide.json
```

Check `program_sha256`, `jax_worker_sha256`, and each case's `replay_sha256` before comparing `train.gap`, `weight_gap`, and `train.policy_difference.states` across the reports.

For the Arm rows, build `q_control` in release mode with `--no-default-features --features cpu-fast,mlp-plan` and set `bin` to that executable. Replace `--cuda --workers 2` with `--workers 1 --jax-cpu-dispatch inline`. Set `--inference resident`, run both power conventions for each of `--engine burn` and `--engine schedule`, and save separate reports.
