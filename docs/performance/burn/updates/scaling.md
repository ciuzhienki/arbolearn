# How Fit Length Changes HW5 Comparison

On lake, **Burn had the lower paired median at 35 updates and JAX at 128** for both tested batch and hidden layer sizes. At 63 × 95 and 128 updates, Burn also took longer on cliff and inventory. At one row the result depended on the task. Inventory still showed a substantial slowdown.

## Compare the Same Programs

The first five trials used the same Burn executable (`ec25bd3d39c4`) and JAX 0.12.2 worker (`ba6b181ee2ac`), identified by their digest prefixes in the [timing records](../../../../crates/bench/measurements/samples.md) (`../control.csv`). They ran Double DQN on [HW5](../../../../crates/bench/measurements/hardware.md) with two logical CPUs, seed 41, and a target refresh every eight updates. Each fit started with the same weights and fresh Adam state on both sides. Burn replayed one fixed CUDA graph. JAX compiled a scan over dense batches. Both kept replay on the device, returned every loss, and finished the update before the timer stopped.

The two workers in each pair ran one at a time in fresh processes. The order seed was 76210. Each worker made two warmup fits, then trained for at least another 1.3 seconds for one row or 1.4 seconds otherwise. The three lake-only trials used eight pairs of 31 timed fits. The 128-update trial across all tasks used ten pairs of 29 fits per task. The one-row trial used twelve pairs of 79 fits per task.

All 90 training pairs passed the 5% clock check. All four SM clock readings per pair were 1,590 MHz. Endpoint sampling can miss changes inside a block. Across the nine cases the largest absolute differences were below 0.0000573 in Q values, 0.00000573 in losses, and 0.00000427 in weights. Every reported greedy action agreed.

The first two time columns pool calls and show **Burn / JAX** in milliseconds per fit. The rates use thousands of transitions per second, computed from rows times updates divided by pooled median time. Each ratio takes the median of the Burn to JAX ratios within worker pairs, using each block's own median or P95. Ratios below one favor Burn.

| Task | Rows × Hidden | Updates | Median | P95 | Median Ratio | P95 Ratio | Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lake | 17 × 31 | 35 | 2.233 / 2.567 | 2.264 / 2.888 | 0.868 | 0.846 | 266.4 / 231.8 |
| lake | 17 × 31 | 128 | 8.684 / 7.810 | 8.708 / 8.389 | 1.112 | 1.096 | 250.6 / 278.6 |
| lake | 63 × 95 | 35 | 2.710 / 2.918 | 3.002 / 3.054 | 0.929 | 0.902 | 813.5 / 755.8 |
| lake | 63 × 95 | 128 | 11.086 / 8.991 | 11.120 / 9.138 | 1.235 | 1.217 | 727.4 / 896.9 |
| cliff | 63 × 95 | 128 | 11.754 / 9.352 | 11.783 / 10.318 | 1.260 | 1.209 | 686.0 / 862.2 |
| inventory | 63 × 95 | 128 | 11.254 / 9.504 | 11.275 / 9.685 | 1.183 | 1.172 | 716.5 / 848.5 |
| lake | 1 × 7 | 35 | 1.488 / 1.535 | 1.505 / 1.835 | 0.973 | 0.912 | 23.5 / 22.8 |
| cliff | 1 × 7 | 35 | 1.641 / 1.637 | 1.661 / 1.933 | 1.002 | 0.943 | 21.3 / 21.4 |
| inventory | 1 × 7 | 35 | 1.612 / 1.330 | 1.637 / 1.518 | 1.218 | 1.154 | 21.7 / 26.3 |

The [one-sided sign tests](../../../../crates/device/bench/_regression/paired.py) check for Burn slowdowns. Holm correction covered training and prediction medians and P95s within each invocation, with 12 tests for three tasks or four for lake alone. The five trials were separate families. At the 5% level the results were as follows.

* At 63 × 95 and 128 updates, both metrics regressed on **all three tasks**. Burn was slower in every pair for each metric (adjusted p = 0.0117).
* At 17 × 31 and 128 updates, the lake median regressed (p = 0.0156). The P95 ratio was 1.096 with p = 1. Neither 35-update lake comparison at these two sizes triggered the gate.
* At 1 × 7, **only the inventory median** regressed after correction (12 of 12 pairs slower, p = 0.00293). The P95 ratio of 1.154 came from 10 of 12 slower pairs (p = 0.212). The other one-row tests found no regression. These tests establish neither equivalence nor a speedup.

Burn used less memory throughout. Across cases, peak process RSS ranged from 351.0 to 378.3 MiB for Burn and 774.3 to 796.7 MiB for JAX. GPU residency ranged from 144 to 162 MiB and 376 to 380 MiB respectively. The [runner](../../../../crates/bench/compare/training/control.py) reads memory after training and prediction. Each case retains the maximum across workers. GPU snapshots can miss temporary allocations.

## Does a Longer Fit Spread a Fixed Cost?

Dividing the pooled time by the number of updates gives a useful check on lake. At 17 × 31 the JAX median fell from 73.35 to 61.02 microseconds per update, while Burn rose from 63.80 to 67.84. At 63 × 95 JAX fell from 83.36 to 70.24, while Burn rose from 77.44 to 86.61. A fixed expense per fit could explain part of the JAX decrease. It cannot by itself explain the Burn increase. Two lengths do not identify a fixed cost or locate the crossover. Batch size and hidden width also changed together.

### What the GPU Recorded

The [node traces](../../../../crates/bench/measurements/samples.md) (`../traces.csv`) cover lake at two opposite corners of the grid. The small runs used 35 updates at 17 × 31. The wide runs used 128 at 63 × 95. Counts and times in milliseconds are capture totals divided by the number of fits. Each trace had three or four SM samples, all at 1,590 MHz. Each fit downloaded one loss vector of 140 or 512 bytes, with no host uploads. JAX also issued 45 or 138 device-to-device copies per fit.

| Trace | Fits | Graph Launches per Fit | Kernels per Fit | Matrix Kernels per Fit | Matrix Sum | Kernel Sum | GPU Span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small-rust` | 11 | 1 | 1,000 | 307 | 1.034 | 2.159 | 2.734 |
| `small-jax` | 11 | 36 | 880 | 245 | 0.922 | 1.871 | 3.994 |
| `wide-rust` | 3 | 1 | 3,653 | 1,122 | 5.649 | 11.721 | 13.059 |
| `wide-jax` | 3 | 129 | 3,205 | 896 | 3.934 | 8.035 | 10.305 |

Burn recorded 1,000 and 3,653 distinct kernel nodes. JAX reused 30 distinct kernel nodes in each capture. A single compiled scan issued many graph launches. Burn's [product check](../../../../crates/bench/compare/training/control_profile_checks.py) counted nine products per live Double DQN update, saving two after each target refresh that had a following update. That gives 307 and 1,122. JAX ran seven matrix kernels per update. The wide Burn fit also spent 1.500 ms in separate reductions and 1.153 ms in Adam kernels. JAX fused multiple operations, including reductions. A symbol cannot isolate Adam time within a fused kernel.

The [gap and kernel totals](../../../../crates/bench/measurements/samples.md) (`scaling.csv`) retain nanoseconds across each capture. The table uses milliseconds per fit. The GPU span runs from the first activity to the last, including intervals between calls. The active column takes the union of kernels, copies, and fills. The three gap columns partition time outside that union. On one stream, adjacent graph nodes with the same submission form a within-graph gap. Different submission identifiers give a between-submission gap. Cross-stream and ambiguous boundaries go to Other.

| Trace | Active | Within Graph | Between Submissions | Other | Total Gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| `small-rust` | 2.160 | 0.363 | 0.211 | 0 | 0.574 |
| `small-jax` | 1.926 | 0.444 | 0.387 | 1.238 | 2.068 |
| `wide-rust` | 11.722 | 1.258 | 0.078 | 0 | 1.337 |
| `wide-jax` | 8.200 | 1.026 | 0.373 | 0.706 | 2.105 |

On the small case, JAX spent less time in kernels yet had a longer measured fit. Its 2.068 ms of gaps per fit in the trace exceeded Burn's 0.574 ms. On the wide case JAX still had more gaps by duration, while its kernel sum was 3.686 ms lower. Ignoring copies would give 1.661 and 1.087 ms between JAX kernel submissions. Those intervals include transfers. The `kernels_gap` rows preserve that separate view. Neither measure isolates host scheduling. The two traces also vary length and shape together.

Tracing nodes changes execution. A separate `wide-span` capture measured three whole Burn graphs averaging 11.099 ms each, including internal gaps. It exposes no kernel timings. The 11.721 ms kernel sum alone in the node capture exceeds the 11.086 ms median from the regular timer. Use the paired runs for latency and the traces to identify the work.

## Does the One-Row Slowdown Recur?

**Yes, for the inventory training median.** The [repeat trial](../../../../crates/bench/measurements/samples.md) (`../control.csv`) (`single-new`) used a different Burn executable (`b637e3b40391`) with the same reported build options, JAX worker, and replay data as `merged-single`. It repeated the 1 × 7 case at 35 updates with 12 fresh process pairs per task. Each worker timed 79 fits and 359 predictions. All 36 pairs passed the clock check for both operations. The endpoint readings were 1,590 MHz.

Times below are pooled **Burn / JAX microseconds per call**. Each prediction returned the scores for all evaluation states, 11 on lake, 37 on cliff, and 13 on inventory. The last three columns give the median result first and the P95 result second. The ratios use paired blocks. The counts show how often Burn took longer out of 12 pairs.

| Task | Operation | Median | P95 | Paired Ratios | Slower Pairs | Holm P |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lake | Train | 1487.23 / 1558.07 | 1517.31 / 1866.31 | 0.9536 / 0.9117 | 0 / 2 | 1 / 1 |
| cliff | Train | 1642.50 / 1657.73 | 1675.32 / 1773.75 | 0.9906 / 0.9467 | 2 / 1 | 1 / 1 |
| inventory | Train | 1617.70 / 1336.68 | 1644.36 / 1592.55 | 1.2074 / 1.1556 | 12 / 10 | 0.00293 / 0.21216 |
| lake | Predict | 39.86 / 432.67 | 56.34 / 522.75 | 0.0900 / 0.1049 | 0 / 0 | 1 / 1 |
| cliff | Predict | 39.57 / 452.94 | 54.49 / 557.46 | 0.0843 / 0.0982 | 0 / 0 | 1 / 1 |
| inventory | Predict | 38.96 / 426.84 | 56.45 / 503.40 | 0.0923 / 0.1093 | 0 / 0 | 1 / 1 |

The inventory median slowdown went from 21.8% to 20.7%. Only this metric passed the 5% threshold for a slowdown in the repeat trial's own family of 12 one-sided tests. Burn had lower prediction medians and P95s in every pair. The tests only check for slowdowns.

For inventory training, one JAX block contributed 34 of the 47 times above its pooled P95. Dividing the pooled P95s gives 1.033. Taking the median of the 12 block ratios gives 1.156. Burn had a higher P95 in ten pairs, too few after Holm correction.

### Why Read the Inventory Trace Separately?

The [inventory captures](../../../../crates/bench/measurements/samples.md) (`../traces.csv`) used the repeat trial's executable, worker, and replay (`1f1430f58a17`). Each ran once after 875 warmup fits. **The GPU span over 13 fits was shorter for Burn**, reversing the timing comparison. Taking just the first 13 timed fits from each ordinary block still gave a longer sum for Burn in all 12 pairs. The median sums were 21.041 and 17.464 ms. This check matches the call count. The warmup, instrumentation, and timer boundaries still differ.

All times below are **milliseconds over 13 fits**. Each capture had two SM samples at 1,590 MHz. Both workers returned 140 bytes of losses per fit. JAX also made 80 device copies per fit.

| Trace | Kernel Sum | Active | Within Graph | Between Submissions | Other | GPU Span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `slim-one` | 20.505 | 20.520 | 4.347 | 1.824 | 0 | 26.690 |
| `slim-one-jax` | 9.041 | 10.274 | 2.664 | 4.741 | 16.095 | 33.774 |

All 25 JAX gaps in Other touched a loss download on a different stream. The 13 gaps from the preceding device copy to the download totaled 8.770 ms. The 12 gaps from the download to the next fit totaled 7.325 ms. Burn used one stream, so its corresponding gaps counted between submissions and totaled 1.824 ms. The downloads themselves took about 0.015 ms in each capture. The gaps show where activity stopped. They cannot separate host delays, stream dependencies, and profiler overhead.

The [kernel counts](../../../../crates/bench/measurements/samples.md) (`scaling.csv`) suggest a way to investigate the training slowdown. Burn ran 930 kernels per fit in one graph launch. Its 237 matrix-vector and 70 matrix-matrix kernels took 0.568 ms per fit, 36% of its kernel time. JAX ran 355 kernels in 36 graph launches per fit. All its symbols indicated fusion and none identified a separate matrix kernel. The traces cannot isolate JAX matrix time.

Burn made 101 forward passes per fit. A useful comparison would fold the bias and optional ReLU into the matrix kernel in both layers. Count the remaining launches and repeat the paired timings with the same gradient checks and loss downloads.

## Reproduce the Runs

Build the [public CUDA provider](../../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies) and keep its `target` directory in the same shell. Run from the repository root. Keep each JSON report. The [runner](../../../../crates/bench/compare/training/control_report.py) can exit with status 1 on either a numerical mismatch or a timing regression. Continue only when the report covers every requested task and shows a timing regression after Holm correction. The last four numbers before the task names are worker pairs, fits per block, predictions per block, and minimum training warmup in milliseconds.

```sh
set -eu
bin="${target:?Set target to the provider build directory}/cube-blas"
out=$(mktemp -d)
compare_fit() {
    name=$1
    rows=$2
    hidden=$3
    steps=$4
    pairs=$5
    fits=$6
    predictions=$7
    warm=$8
    shift 8
    report="$out/$name.json"
    test ! -e "$report" || return 1
    python3 crates/bench/compare/training/control.py "$bin" --cuda --workers 2 \
        --method double --seed 41 --sync 8 --engine graph --inference graph --boundary fit \
        --batch "$rows" --hidden "$hidden" --steps "$steps" --task "$@" \
        --first-operation train --precondition-with-training --warmup 2 \
        --blocks "$pairs" --repeat "$fits" --infer-repeat "$predictions" \
        --warmup-ms "$warm" --order-seed 76210 --max-clock-spread 0.05 \
        --gate --diagnostics --json "$report" || {
        status=$?
        test "$status" -eq 1 || return "$status"
        python3 - "$report" "$pairs" "$@" <<'PY' || return "$status"
import json
import sys
from pathlib import Path

path, pairs, *tasks = sys.argv[1:]
data = json.loads(Path(path).read_text())
gates = data.get("gates", {})
results = data.get("results", {})
if (
    data.get("complete") is False or "failure" in data
    or gates.get("timing") is not True or gates.get("policy") is not False
    or data.get("clock_mismatches") != [] or data.get("blocks") != int(pairs)
    or set(results) != {f"{task}-double-41" for task in tasks}
):
    sys.exit("Expected a complete timing report")

tests = [
    trial[op]["paired"][metric]
    for trial in results.values()
    for op in ("train", "infer")
    for metric in ("median", "p95")
]
for row in tests:
    if row["family_size"] != len(tests) or len(row["ratios"]) != int(pairs):
        sys.exit("Incomplete paired timings")
    p = row["holm_p"]
    if type(p) not in (int, float) or not 0 <= p <= 1:
        sys.exit("Invalid Holm probability")
    if row["regression"] is not (p <= 0.05):
        sys.exit("Inconsistent Holm decision")
if not any(row["regression"] for row in tests):
    sys.exit("No timing regression")
PY
        echo "Timing gate failed for $name" >&2
    }
}
compare_fit cross-small-short 17 31 35 8 31 71 1400 lake
compare_fit cross-small-long 17 31 128 8 31 71 1400 lake
compare_fit cross-wide-short 63 95 35 8 31 71 1400 lake
compare_fit merged-wide 63 95 128 10 29 67 1400 lake cliff inventory
compare_fit merged-single 1 7 35 12 79 359 1300 lake cliff inventory
```

Collect the five lake captures separately. The [timeline reader](../../../../crates/bench/compare/cubecl/timeline.py) retains integer counts and durations for each symbol family and gap category. The only unclassified kernel in these runs was `wrapped_concatenate_1` in JAX.

```sh
profile_fit() {
    name=$1
    shift
    python3 crates/bench/compare/training/control_profile.py --program "$bin" \
        --workers 2 --engine graph --inference graph --operation train --boundary fit \
        --method double --seed 41 --sync 8 --sample-clocks \
        --output "$out/$name" "$@" > "$out/$name.json" &&
    python3 crates/bench/compare/cubecl/timeline.py --sqlite "$out/$name.sqlite" \
        > "$out/timeline-$name.json"
}
set -- --task lake --batch 17 --hidden 31 --steps 35 --warmup 387 --repeat 11
profile_fit small-rust "$@" --gemm-symbol gemm,gemv
profile_fit small-jax "$@" --jax
set -- --task lake --batch 63 --hidden 95 --steps 128 --warmup 115 --repeat 3
profile_fit wide-rust "$@" --gemm-symbol gemm,gemv
profile_fit wide-jax "$@" --jax
profile_fit wide-span "$@" --whole-graph
```

Use the same `bin` for the repeat trial and both inventory traces. Record its digest to distinguish builds. To check the first 13 calls, sum the first 13 entries of each inventory training block in `blocks_ns` for each worker and compare corresponding sums.

```sh
compare_fit single-new 1 7 35 12 79 359 1300 lake cliff inventory
set -- --task inventory --batch 1 --hidden 7 --steps 35 --warmup 875 --repeat 13
profile_fit slim-one "$@" --gemm-symbol gemm,gemv
profile_fit slim-one-jax "$@" --jax
```

In [the inventory rows](../../../../crates/bench/measurements/samples.md) (`scaling.csv`), `symbol` splits the matrix family into its two kernel names. To reproduce `readback_gap`, sort kernels and copies by GPU start time. These two captures had no overlap. For each download, measure the time from the previous activity's end and the time until the next activity starts, if present. These gaps already count toward `gpu_gap`.
