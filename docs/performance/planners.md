# Rust, JAX, and Mctx on the Same Decisions

The [benchmark](../../crates/device/bench/planners.py) runs the native Rust extension, the project's [JAX implementation](../design/accelerator.md), and [Mctx](https://github.com/google-deepmind/mctx) 0.0.71. It compares complete calls from Python with the results on the host. This comparison uses a table. See [learned dynamics](latent.md#device-search) for recurrent matrix workloads where the relative speeds change. For game engines, see the separate [OpenSpiel comparison](../paired-benchmarks.md).

## Controls

- Generate a deterministic cyclic task with 1,024 states. Use Python 3.12, seed `123 + width`, random successor indices, independent uniform rewards from -1 to 1, and discount 0.8. Every state has the same legal slots. Use different roots in each batch. The first estimate is the highest immediate reward.
- Use double precision, tracking below the root, the Gumbel value transform, a limit of 16 root candidates, and zero random noise. Use the same table in all engines. JAX 0.12.1 and Mctx get ready arrays and root predictions. The Rust extension receives host state indices and prepares the batch on each call. Keep the table resident. Start every call with empty trees.
- Return the action, visits, value, improved policy, policy value, and Q on the host. Synchronize JAX results with `device_get`. Use `arrays=True` in Rust. The optional lists column includes conversion back to arrays.
- Compare Rust with the project's JAX code on every field. Require identical actions and counts and an absolute tolerance of `2e-6` for floating-point fields. Mctx exposes its own tree summary, including its own convention for unvisited values. Check legality, total visits, finiteness, normalized probabilities, repeatability, and move quality separately. Do not assume identical training labels.
- Evaluate each selected action by independent value iteration to a maximum change below `1e-12`. Regret is the optimal Q minus the Q of that action, assuming optimal continuation. A match in moves does not imply that the agents solve the task.
- Each container requested four CPUs and 8 GiB of memory. The GPU is [HW6](../../crates/bench/measurements/hardware.md). Use a release wheel. Separate the first call per shape. Rotate the order for seven more calls and report median milliseconds. The first 32-root GPU calls took 969 ms for Rust, 1,905 ms for JAX, and 2,171 ms for Mctx. Compilation can be reused across shapes.

## Results

The three implementations agreed on every recommendation in these batches. The wide case can eliminate strong actions before evaluation because at most 16 of 32 equal-prior slots enter the first round. The depth-one case has a different batch size and different roots from the unrestricted eight-action case.

| Roots | Actions | Visits per Root | Depth Limit | Optimal Moves | Mean Regret |
|---:|---:|---:|---|---:|---:|
| 32 | 2 | 32 | None | 93.75% | 0.0143 |
| 1,024 | 2 | 128 | None | 92.09% | 0.0186 |
| 256 | 8 | 64 | None | 65.23% | 0.0981 |
| 256 | 32 | 64 | None | 17.97% | 0.2457 |
| 1,024 | 8 | 64 | 1 | 80.57% | 0.0244 |

### CPU

Rust defaults to a single worker. JAX and Mctx use their runtime scheduling. The last three columns repeat the comparison in a fresh process restricted to one logical CPU. The unrestricted process saw 20 logical CPUs in its affinity mask, with a four-CPU request.

| Roots × Actions | Rust | Rust with 4 Workers | JAX | Mctx | Rust Pinned | JAX Pinned | Mctx Pinned |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 × 2 | 0.58 | 1.18 | 1.58 | 2.64 | 0.52 | 1.24 | 2.12 |
| 1,024 × 2 | 173.02 | 45.27 | 314.68 | 1,329.17 | 170.35 | 309.64 | 1,289.68 |
| 256 × 8 | 16.16 | 5.99 | 46.64 | 76.11 | 17.37 | 21.52 | 78.40 |
| 256 × 32 | 26.33 | 9.17 | 122.29 | 257.12 | 28.58 | 71.74 | 148.65 |
| 1,024 × 8, depth 1 | 3.01 | 2.19 | 3.11 | 108.99 | 3.06 | 3.58 | 55.05 |

Parallelism costs more than it saves on the smallest Rust batch. Constraining CPU affinity helped JAX on the two wider unrestricted cases. The CPU range for depth one was 2.66 to 3.26 ms in single-worker Rust and 2.96 to 4.19 ms in JAX. Their distributions overlap.

### HW6

| Roots × Actions | Rust Arrays | Rust Lists | JAX | Mctx |
|---|---:|---:|---:|---:|
| 32 × 2 | 1.27 | 1.35 | 16.80 | 18.91 |
| 1,024 × 2 | 14.99 | 19.33 | 225.49 | 350.04 |
| 256 × 8 | 10.13 | 12.56 | 40.00 | 45.74 |
| 256 × 32 | 20.52 | 26.82 | 25.77 | 33.82 |
| 1,024 × 8, depth 1 | 0.95 | 9.18 | 1.46 | 12.12 |

## Compare the Visit Schedule with Unequal Priors

Keep the cyclic task, give each slot prior weight `exp(z)` with independent standard normal draws from NumPy seed `2851 + width` and use log weights in Mctx. All slots are legal. No action count exceeds 16. These two controls avoid differences in range normalization and initial shortlists. See [the board experiment](residual.md#account-for-mctx) for the separate effect of illegal slots.

When halving reduces the width to `k`, all previous survivors have the same visit count. The default Rust rule chooses the top `k` at once. The [Mctx schedule](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/seq_halving.py) lets the old survivors compete again for each of those `k` visits. The scores can change as a result of the previous visits. In the [host allocator](../design/root.md) and [device kernel](../../crates/device/src/kernel/policy.rs) `Config::reconsider` delays the cut by one round of the new width. At its end, exactly the newly selected actions lead by one. This needs only the original list of phase boundaries. At depth one the Rust kernel executes the first round of each new width and still adds subsequent complete rounds in bulk.

The [test](../../crates/device/bench/planners.py) checks all 1,536 recommendations and root visit vectors exactly against Mctx. It checks root values, improved policies and visited Q within `0.000002`. Missing Q and policy value follow each library's own convention. For JAX all six fields must match Rust. The table shows CPU milliseconds per batch, with the number of moves that changed from the original Rust rule. The first two Rust columns use one worker.

| Roots | Actions | Visits | Depth | Fixed | Reconsider | Reconsider with 4 Workers | JAX | Mctx | Changed |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | 3 | 5 | None | 0.66 | 0.77 | 1.01 | 1.21 | 1.41 | 2 |
| 256 | 5 | 12 | None | 1.18 | 1.40 | 1.43 | 2.78 | 3.62 | 4 |
| 256 | 8 | 64 | None | 20.34 | 20.43 | 6.46 | 22.57 | 82.92 | 0 |
| 256 | 15 | 50 | None | 15.29 | 15.27 | 5.34 | 28.63 | 75.58 | 1 |
| 256 | 8 | 65 | 1 | 0.90 | 1.32 | 1.54 | 3.23 | 15.66 | 0 |

On HW6 all five cases also passed. The following medians use seven repetitions. Times are milliseconds per batch including the transfer of all result arrays to the host.

| Roots | Actions | Visits | Depth | Fixed | Reconsider | JAX | Mctx |
|---:|---:|---:|---|---:|---:|---:|---:|
| 512 | 3 | 5 | None | 0.61 | 0.60 | 2.07 | 2.08 |
| 256 | 5 | 12 | None | 0.75 | 0.78 | 4.04 | 4.10 |
| 256 | 8 | 64 | None | 10.87 | 10.91 | 37.90 | 43.42 |
| 256 | 15 | 50 | None | 9.79 | 9.68 | 21.48 | 25.29 |
| 256 | 8 | 65 | 1 | 0.60 | 0.73 | 3.65 | 10.09 |

Reconsidering ties changed mean regret from 0.093591 to 0.093293 with three actions and from 0.215324 to 0.216124 with fifteen. Neither variant improved the number of optimal moves in these five cases. The option is useful for matching a reference. It makes no guarantee of stronger play.

## Repeat Both Schedules on HW5

On [HW5](../../crates/bench/measurements/hardware.md) with two visible CPUs, Python 3.13, JAX 0.12.2 and Mctx 0.0.71, the following commands measured warm milliseconds per complete call. Each row reports the median of 23 calls, including host results. The first call for each shape, including compilation, is separate.

```sh
python3 crates/device/bench/planners.py --cuda 0 --repeat 23
python3 crates/device/bench/planners.py --cuda 0 --repeat 23 --reconsider
```

| Prior | Roots | Actions | Visits | Depth | Rust Fixed | Rust Reconsider | JAX | Mctx |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Equal | 32 | 2 | 32 | Full | 1.765 | n/a | 23.681 | 30.058 |
| Equal | 1,024 | 2 | 128 | Full | 22.919 | n/a | 321.872 | 792.924 |
| Equal | 256 | 8 | 64 | Full | 13.671 | n/a | 51.378 | 67.523 |
| Equal | 256 | 32 | 64 | Full | 27.085 | n/a | 37.646 | 85.140 |
| Equal | 1,024 | 8 | 64 | 1 | 0.975 | n/a | 1.647 | 24.467 |
| Unequal | 512 | 3 | 5 | Full | 1.209 | 1.319 | 3.974 | 3.864 |
| Unequal | 256 | 5 | 12 | Full | 1.688 | 1.686 | 8.347 | 8.695 |
| Unequal | 256 | 8 | 64 | Full | 13.895 | 13.907 | 42.636 | 56.961 |
| Unequal | 256 | 15 | 50 | Full | 12.313 | 12.196 | 28.727 | 42.089 |
| Unequal | 256 | 8 | 65 | 1 | 1.173 | 1.344 | 6.290 | 23.685 |

The Rust schedule used for each comparison agreed with JAX and Mctx on all 4,128 recommendations. With unequal priors, reverting to fixed shortlists changed two, four, and one actions at widths 3, 5, and 15. The optimal count stayed the same for each width. Mean regret fell from 0.110543 to 0.108544 on reconsidering at width 5 and rose from 0.215324 to 0.216124 at width 15. The decision to reopen the shortlist can matter even when accuracy ties.

## Where the Wide Search Loses Quality

The [quality experiment](../../crates/device/bench/quality.py) scores exactly the same first 256 states at width 32. For each root, subtract the best true Q of a visited action from the optimal Q to measure the cost of missing candidates. Subtract the chosen Q from that best visited Q to measure ranking error. Their sum is the regret.

At 64 visits with the default 16 candidates, 46.88% of roots visited an optimal action. The mean cost of omission was 0.07945 and the ranking loss was 0.16629. With 32 candidates every root visited an optimal action, but the optimal move rate only rose to 26.56% and ranking still cost 0.15890. Limiting the same 32 candidates to one transition gave 81.64% optimal actions at 32, 64, 128, and 256 visits. The fixed action returns pass an independent check against one Bellman sweep.

A first visit to a successor uses its estimated value, here the **maximum** immediate reward. The second visit expands an action at that successor. With no preference among actions, the first interior choice follows slot order. Its reward can be far below that maximum. The tree backs up the observed return and then **averages** the samples. At a small number of visits per action the gap between the assumed continuation policy and the policy actually followed can dominate differences between good root actions.

To separate these effects, give the root a separate state ID with identical outgoing edges. Keep its priors uniform. Change only estimates and priors at later states. The slight preference adds `1e-6` to the weight of the action with the best immediate reward before normalization. The informative prior uses a softmax of one-step returns with temperature 0.125 and the original estimates. The rows with exact values pass the converged values to the model for diagnosis only.

| Estimate | Interior Prior | Depth 1 at 32 | Depth 2 at 64 | Unlimited at 64 | Unlimited at 256 |
|---|---|---:|---:|---:|---:|
| Immediate | Uniform | 81.64% | 34.38% | 26.56% | 23.83% |
| Immediate | Slight preference | 81.64% | 84.77% | 83.20% | 77.34% |
| Immediate | Informative | 81.64% | 87.89% | 91.02% | 87.50% |
| Exact | Uniform | 100% | 44.53% | 45.31% | 59.77% |
| Exact | Informative | 100% | 97.27% | 93.75% | 93.75% |

Even exact state values can lose quality after the first sweep. A tiny change in the first interior preference recovers much of the loss with ordinary estimates. The tweak can also affect later comparisons. This test isolates the effect of the prior but cannot attribute each reversal to the first interior move.

### Vary the Weight of Deeper Samples

Keep uniform priors, the immediate estimates, and all 32 candidates. Use [lambda backups](../design/equivalence.md#use-lambda-returns-in-a-tree) at every decision. The script also builds transformed rewards and discounts independently with NumPy and compares all six outputs with the original table using `trace_decay`.

| Lambda | Optimal at 64 | Optimal at 256 | Regret at 64 | Regret at 256 |
|---:|---:|---:|---:|---:|
| 0 | 81.64% | 81.64% | 0.00654 | 0.00654 |
| 0.25 | 67.58% | 75.39% | 0.01982 | 0.01038 |
| 0.5 | 51.17% | 56.64% | 0.05057 | 0.03425 |
| 0.75 | 37.11% | 37.89% | 0.09560 | 0.08591 |
| 1 | 26.56% | 23.83% | 0.15890 | 0.16322 |

At zero, every return at the root stays at the first estimate. Uniform priors and a positive multiplier keep its ranking. When the prior is informative, even an unchanged Q can lead to [different choices](latent.md#separate-q-from-its-weight). Changing lambda can affect both the sampled paths and the value of each path. This table favors a low weight on samples beyond the first step. [Hidden CartPole](latent.md#limit-the-influence-of-distant-predictions) favored an intermediate setting.

### Use the Same Prior at Every Decision

`Table.from_columns(**data, lookahead=0.125)` replaces the priors at all decisions with the same softmax, including at the root. It checks against NumPy at zero visits. Use the original immediate estimates and the 16-candidate cap. No exact values enter this policy.

| Visits | 0 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| Optimal moves | 81.64% | 81.64% | 84.77% | 85.16% | 85.55% | 87.50% |
| Mean regret | 0.00654 | 0.00654 | 0.00469 | 0.00446 | 0.00424 | 0.00321 |

A full sweep over all 32,768 edges costs work before the first search. At zero visits this is already a strong policy. The gain due to further search at 64 visits is 3.52 percentage points. The experiments use a fixed synthetic table and one chosen temperature. Other tasks may favor different scales, and total regret can still rise with more visits.

## Compare on One x86 Core

The first halving round visits the entire shortlist. After full coverage, scoring a cut needs no estimate for missing actions. [Policy improvement](../../crates/device/src/kernel/policy.rs) now computes the mixed value only on reaching an unvisited legal slot. Partial first rounds still receive the same estimate. The [cut](../../crates/device/src/kernel/halving.rs) keeps the already ranked winner and stops comparing a candidate once enough others rank ahead of it. This works with noise and unequal priors because selection and elimination break ties in the same order.

Pin the release extension and both references to the same logical CPU on [HW9](../../crates/bench/measurements/hardware.md). Use JAX 0.12.2 and Mctx 0.0.71. Alternate execution order for 60 warm calls. These are medians and nearest-rank 95th percentiles in milliseconds, including array results on the host. With a fixed shortlist, compare latency with the matching JAX search. With `--reconsider`, compare with both references. The other Mctx schedule remains a quality comparison.

| Schedule | Roots | Actions | Visits | Depth | Rust | JAX | Matching Mctx |
|---|---:|---:|---:|---|---:|---:|---:|
| Fixed | 32 | 2 | 32 | Full | 0.65 / 1.02 | 1.14 / 2.25 | |
| Fixed | 1,024 | 2 | 128 | Full | 173.57 / 237.75 | 464.18 / 771.17 | |
| Fixed | 256 | 8 | 64 | Full | 11.52 / 20.21 | 20.44 / 31.24 | |
| Fixed | 256 | 32 | 64 | Full | 27.95 / 48.21 | 59.37 / 85.65 | |
| Fixed | 1,024 | 8 | 64 | 1 | 2.84 / 4.21 | 3.07 / 4.59 | |
| Reconsider | 512 | 3 | 5 | Full | 0.66 / 1.15 | 1.14 / 2.05 | 1.25 / 2.20 |
| Reconsider | 256 | 5 | 12 | Full | 1.04 / 1.32 | 1.78 / 2.22 | 2.35 / 3.10 |
| Reconsider | 256 | 8 | 64 | Full | 13.30 / 24.54 | 21.54 / 33.67 | 93.20 / 139.98 |
| Reconsider | 256 | 15 | 50 | Full | 14.56 / 29.01 | 20.91 / 32.15 | 80.16 / 117.48 |
| Reconsider | 256 | 8 | 65 | 1 | 1.03 / 1.56 | 2.96 / 3.90 | 15.44 / 19.64 |

In an earlier 36-call run the fixed depth-one tail exceeded JAX and the five-visit tail exceeded Mctx. Alternating the two Rust builds alone reduced the fixed depth-one median from 2.80 to 2.43 ms. Gains varied with the tree. The width-32 median moved from 30.82 to 30.94 ms. Tail ordering can change with host load.

```sh
for option in '' --reconsider; do
  taskset -c 0 python3 crates/device/bench/planners.py --workers 1 --repeat 60 \
    --require-no-slower $option
done
```

## When JAX Wins

- At depth one JAX [stores counts and fixed returns](../../research/jax/arbolearn_jax/_bandit.py). It can add whole halving rounds without another rollout. With Rust arrays but a full set of outgoing edges at every child, an earlier run took 4.13 ms on one CPU worker and 2.10 ms on HW6 against JAX at 3.28 and 1.69 ms. The [Rust kernel](../../crates/device/src/kernel.rs) now keeps outgoing edges only at the root for this horizon. It skips child priors, shares batch preparation, and recomputes rankings at every cut. The [sequential check](../../crates/device/src/kernel/_tests.rs) compares against choosing every visit individually. The before and after timings come from separate runs.
- Even with these changes JAX wins on HW6 against the nested-list interface at depth one and at width 32. Within the same run the two Rust output choices use identical search code. Avoiding scalar Python objects cuts much of the cost. The array option still transfers data and uses NumPy on the host.
- These are host applications with a small fixed table. JAX can also feed its output straight into another device operation or run a large batched neural evaluator. This benchmark measures neither path. A single Rust device thread per tree can become expensive as width grows. Separate the cost of model construction, choice quality, and device transfers when deciding which implementation to use.

## Frozen Neural Evaluator

[Train a small network](../../crates/burn/examples/train_take_away.rs) and use the same exported parameters for each implementation in a comparison. Rust evaluates it once per decision state in the 32-state table. JAX evaluates it during expansion. Both use 128 visits and return the entire report. This changes how often inference runs. The direct [recurrent comparison](standard.md#device-search) measures a different question.

| Device | Roots | Rust Setup | Rust | Rust with 4 Workers | JAX Double | JAX Single |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 256 | 0.18 | 16.76 | 5.42 | 59.70 | 31.99 |
| CPU | 1,024 | 0.22 | 73.92 | 21.37 | 296.84 | 171.49 |
| HW6 | 256 | 0.29 | 7.12 | N/A | 98.25 | 77.72 |
| HW6 | 1,024 | 0.35 | 8.22 | N/A | 99.99 | 77.73 |

The setup column includes construction of the native table after the first smaller batch. The CPU and HW6 runs trained separate checkpoints. CPU and HW6 scores should only be compared within each row. Rebuild the table after changing the model. If most states are never visited or cannot be enumerated, computing the whole table can be impractical.

## Precision and Ties

The [precision probe](../../crates/device/bench/precision.py) checks both JAX precisions at all budgets from 0 through 128 for each start with 8 through 15 stones. It encodes a path in a third utility coordinate that neither player reads and checks the instrumented choices and counts against ordinary runs. Of 1,032 cases, 18 recommendations and 9 visit rows changed on CPU. On HW6 we saw 16 recommendations and 8 visit rows change.

For 11 stones on CPU, the first split occurs at visit 115 with 57 visits on each side. Exact arithmetic gives two zeros. Double precision also gives two zeros, but single precision leaves a positive residual of `5.59e-9` on the second action. For 10 stones the first split is below the root at visit 116 with an error of `3.73e-9`. Standardized scaling can amplify this error in a state with very little estimated noise. Even when the final root counts match, one unit of cumulative return changes the reported mean by `1 / 129`, about 0.007752. Single precision can save time, but it changes decisions here. The example defaults to double precision and retains explicit JAX single precision.

The [native probe](../../crates/device/bench/precision.py) also runs three independent Rust searches at every prefix. On an Arm CPU, ordinary single precision changed 18 actions and 9 visit rows relative to double precision. With nine stones, after 62 visits the two moves have 31 visits each and equal rational means of `1 / 31`. The online averages round to about `0.03225806355` and `0.03225806728`. The difference changes the next visit. With [compensated backups](../design/accelerator.md#choose-table-precision), both means round to the same number and the first move wins the tie. All 1,032 recommendations and visit rows then match double precision. That agreement is specific to this example with integer payoffs. See the [cost of compensation](tables.md#single-precision-trees).

The Rust-only probe gives every path an independent row, then checks this tagged model against the original shared table. The NumPy replay uses exact rational sums and running means in both precisions on the paths actually taken by Rust. This also reconstructs the decision below the first edge at ten stones, with counts of 23 and 33 before the split. It isolates the rounding effect with the paths fixed. Use `--compare-native` for two real JAX searches as well. In the paired run on CPU, every double-precision path and all six result fields matched Rust exactly. On HW6 all paths matched and the largest field difference was `2.78e-17`.

### Isolate a Difference on CUDA

On HW5, JAX 0.11.1 and Rust again agreed on all double-precision paths to 128 visits. Across the 1,032 cases, switching to single precision changed 16 recommendations and 8 visit rows in JAX, and 18 and 9 in Rust. Compensated Rust kept the double-precision actions and visit rows in this test.

Even at the same precision the two single-precision searches differed on eight decoded paths, two recommendations, and one visit row. At eight stones the first split was at visit 79 after move 1. The two edges had 20 and 18 samples. Both means were exactly `-1/2`. Replaying the first edge, ten zeros followed by ten losses, gave the following results.

| Update | JAX Replay | Single-Precision Division |
| --- | ---: | ---: |
| 12 | -0.166666671634 | -0.166666656733 |
| 20 | -0.500000000000 | -0.499999970198 |

A [controlled run](../../crates/device/bench/_division.py) found that the JAX replay matched multiplication by a rounded reciprocal on every sample of both edges. That observation alone cannot establish which machine instruction ran. To test the effect on the whole tree, the probe recomputed only the incremental mean's quotient in double precision and rounded it back to single before the addition. It reran the standard and instrumented JAX searches. All eight path differences disappeared. Every action and visit count matched ordinary Rust single precision and the largest numerical gap was `5.96e-8`. Widening the quotient explains the difference between implementations here. Compensation also addresses accumulated error within each implementation. Neither test implies that more visits must improve the policy.

## Reproduce

Build the [native wheel](../design/device.md#call-rust-from-python). Install JAX for the device and Mctx for the three-way comparison. With NumPy alone, use `--native-only` in the planner benchmark and the precision probe.

```sh
export PYTHONPATH=research/jax:examples/accelerator:crates/bench/compare/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python3 crates/device/bench/planners.py --workers 4 --lists
python3 crates/device/bench/planners.py --workers 4 --reconsider
python3 crates/device/bench/quality.py --workers 4
python3 crates/device/bench/precision.py --native-only --workers 4
python3 crates/device/bench/precision.py --compare-native --workers 4
# Optional experiment on CUDA
python3 crates/device/bench/precision.py --compare-native --isolate-division --cuda 0
mkdir -p target
cargo run --quiet --manifest-path crates/burn/Cargo.toml --example train_take_away > target/take-away.json
python3 crates/device/bench/tables.py --weights target/take-away.json --compare-f32 --workers 4
```

For GPU comparisons add `--cuda 0` to each Python command and omit `--workers 4`. To train the network there too, pass `--no-default-features --features cuda` to Cargo. For the single-core control, start the process with `taskset -c` and one CPU from its allowed affinity mask.
