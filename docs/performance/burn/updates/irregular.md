# Irregular Double DQN Fits on HW5

The [measurements](../../../../crates/bench/measurements/samples.md) (`irregular.csv`) cover 37 updates of 23 transitions with 53 hidden units. The public gradient replay had a lower paired median time than JAX on all three tasks. **Pooled training P95 was 8.0% higher on lake and 0.7% higher on inventory.** These tails matter for callers waiting on a single fit.

The fixed CUDA graph had lower warm medians and P95s in the two whole-fit trials. It always replays the same starting state, batches, and optimizer schedule. **It cannot continue training from the result.** These trials leave the performance of a continuing learner with grouped updates open.

## Match the Observable Work

Each pair ran one fresh worker at a time on [HW5](../../../../crates/bench/measurements/hardware.md) with driver 580.82.07 and two logical host CPUs. All three reports use the same inputs, legal action order, and initial weights per task. The seed was 41, the discount was 0.95, and the learning rate was 0.004. Double DQN copied the target after every eighth update. Both sides checked gradients, used resident inputs, and returned 37 losses to the host. Each timed call restarted from the initial state. Model export and policy scoring took place outside timing.

| Trial | Rust | JAX 0.12.2 | Host Barrier | Pairs per Task | Extra Warmup | SM Endpoints |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `publicOdd` | Public gradient replay | JIT update, compact successors | Each update | 10 | 2,100 ms | 585 MHz |
| `oddStudy` | Fixed CUDA graph | Dense scan, unroll 1 | End of fit | 10 | 1,300 ms | 1,590 MHz |
| `staticOdd` | Fixed CUDA graph | Static fit, compact successors | End of fit | 4 | 1,300 ms | 1,590 MHz |

The [public path](README.md) reuses the supervised forward and backward recording. Selection, target refresh, and Adam remain live. Both workers wait for the updated state and read the loss at every step. The [fixed graph](../../../../crates/burn/bench/q_control/graph.rs) captures a complete fit. The [JAX scan](../../../../crates/bench/compare/training/control_jax.py) uses one rectangular successor batch shape. The static JIT specializes on the live row counts and refresh schedule while taking the input values as arguments. This changes both loop compilation and successor packing. Four pairs provide a sensitivity check only. They cannot rank JAX compilation strategies in general.

Each worker ran two warmup calls per operation and then at least the listed duration of extra training before each block. There were 43 training calls and 93 inference calls per worker, training first. All 72 pairs matched the 5% clock limit for each operation. The four endpoint readings per pair were identical. They bracket worker requests and cannot establish the clock throughout a kernel. Clock, warmup, and execution boundaries differ across trials. Compare Rust and JAX **within each trial**.

## Warm Training Latency

Times in milliseconds pool all calls for one worker type and task. Rates are transitions per second, computed as 851 divided by the pooled median in seconds. Each slash separates Rust and JAX. Ratios divide Rust time by JAX time. The paired columns take the median of the per-pair ratios. The last column divides the two pooled nearest-rank P95s.

| Trial | Task | Median in Milliseconds | P95 in Milliseconds | Transitions per Second | Paired Median | Paired P95 | Pooled P95 Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `publicOdd` | Lake | 26.449 / 32.662 | 41.804 / 38.692 | 32,176 / 26,055 | 0.793 | 0.939 | 1.080 |
| `publicOdd` | Cliff | 25.724 / 32.968 | 37.999 / 43.224 | 33,082 / 25,813 | 0.773 | 0.638 | 0.879 |
| `publicOdd` | Inventory | 27.093 / 32.610 | 40.667 / 40.394 | 31,411 / 26,097 | 0.839 | 0.850 | 1.007 |
| `oddStudy` | Lake | 2.053 / 2.779 | 2.073 / 2.920 | 414,550 / 306,253 | 0.738 | 0.724 | 0.710 |
| `oddStudy` | Cliff | 2.183 / 2.852 | 2.205 / 3.059 | 389,782 / 298,353 | 0.766 | 0.753 | 0.721 |
| `oddStudy` | Inventory | 2.139 / 2.871 | 2.157 / 3.006 | 397,835 / 296,397 | 0.746 | 0.732 | 0.718 |
| `staticOdd` | Lake | 2.053 / 2.924 | 2.079 / 3.733 | 414,580 / 291,021 | 0.704 | 0.666 | 0.557 |
| `staticOdd` | Cliff | 2.183 / 2.740 | 2.216 / 3.162 | 389,760 / 310,534 | 0.797 | 0.764 | 0.701 |
| `staticOdd` | Inventory | 2.144 / 2.811 | 2.162 / 2.965 | 397,012 / 302,783 | 0.765 | 0.736 | 0.729 |

The two ten-pair trials tested for regressions across 12 timing metrics each. Neither triggered the one-sided Holm gate. At the first Holm threshold all ten pairs would have to be slower to detect a regression. All six training ratio intervals for `publicOdd` include 1. The upper bound for cliff P95 is 1.0004 when rounded to four decimals. The gate gives little assurance about rare stalls. The four-pair report has no timing gate or finite two-sided 95% sign interval.

### Where the Slow Calls Landed

In `publicOdd` the 409th of 430 sorted calls sets each task's pooled P95. The median of ten block P95 ratios gives the same weight to each worker pair. A few workers can contribute most of the slow calls to the pooled tail even when that typical ratio favors Rust.

| Task | Pairs with Slower Rust P95 | Pairs with Rust Wait Share Above 30% | Rust Calls Above Pooled P95 from Those Pairs |
| --- | ---: | ---: | ---: |
| Lake | 5/10 | 4/10 | 18/21 |
| Cliff | 2/10 | 2/10 | 16/21 |
| Inventory | 3/10 | 4/10 | 19/21 |

The [scheduling diagnostic](README.md#check-the-service-and-the-clocks) divides runnable wait by wait plus scheduled CPU time across worker threads. It covers the whole request, including work outside the timer. The split is exploratory. All calls remain in the comparison. Host contention is a candidate explanation for the concentration of slow calls. A controlled placement experiment would be needed to separate it from device and runtime delays.

To audit the split in a raw report, take each trial's `train` object. Sum `rust.pooled_p95.above_by_block` at indices where `scheduler.rust.share` exceeds 0.30. Count entries above 1 in `paired.p95.ratios` separately.

## Startup, Memory, and Inference

Ranges span tasks. Setup and first-call times are medians across workers, measured separately from warm calls. Setup includes Rust graph preparation. JAX first use can include compilation. The memory columns take the maximum over workers for each task. Peak host RSS and a GPU residency snapshot were read after both operations, before weight verification. The snapshot includes runtime allocations and cannot measure peak device use.

| Trial | Setup in Milliseconds | First Fit in Milliseconds | Peak RSS in MiB | Resident GPU Memory in MiB |
| --- | ---: | ---: | ---: | ---: |
| `publicOdd` | 559--648 / 574--582 | 124--162 / 1,463--10,227 | 354--374 / 782--821 | 138 / 376 |
| `oddStudy` | 688--787 / 524--532 | 2.18--2.31 / 1,366--1,463 | 355--366 / 780--785 | 144 / 376 |
| `staticOdd` | 760--898 / 584--586 | 2.37--2.96 / 18,712--21,268 | 352--356 / 1,123--1,174 | 144 / 382 |

Inference used the same resident graph mode for Rust in all three trials. Both workers copied the entire dense prediction head to the host for the initial model. The heads contained 11 × 4, 37 × 4, and 13 × 5 scores for lake, cliff, and inventory. Pooled median times were 37.3--46.6 µs for Rust and 451.3--507.5 µs for JAX. Pooled P95s were 55.3--62.7 µs and 535.3--629.2 µs. This measures small resident predictions after sustained training. Uploads and policy scoring are outside the timer.

## Numerical and Policy Checks

All greedy actions matched across the 72 training pairs. Both mean and start-state policy returns agreed. The largest absolute differences across training requests were 1.29e-5 in legal Q scores, 1.91e-6 in losses, and 7.45e-7 in exported online or target weights. Rust repeated the same scores and losses. The largest within-JAX repeat differences were 4.77e-7 and 9.54e-7 respectively. The worker returns the last result of each request. Repeating seed 41 checks replay consistency and says little about learning stability across seeds or longer training.

## Reproduce

Use the release `cube-lt` build from the [public CUDA service instructions](../../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies). Set `bin` to that `q_control` executable. The original Rust binary fingerprints were `572b9ce4a46a` for the public and static trials and `89d3306bd16f` for the scan comparison. All used JAX worker `658460038667`. Rebuilds have their own fingerprints. Keep the GPU idle except for the workers and check the clocks again.

```sh
set -eu
run_irregular_control() {
    python3 crates/bench/compare/training/control.py "$bin" --cuda --workers 2 \
        --task lake cliff inventory --method double --seed 41 --sync 8 \
        --steps 37 --batch 23 --hidden 53 --inference graph \
        --first-operation train --precondition-with-training --warmup 2 \
        --repeat 43 --infer-repeat 93 --order-seed 95254 \
        --max-clock-spread 0.05 --diagnostics "$@"
}
run_irregular_control --engine gradient --boundary step --warmup-ms 2100 \
    --blocks 10 --gate --json publicOdd.json
run_irregular_control --engine graph --boundary fit --warmup-ms 1300 \
    --blocks 10 --gate --json oddStudy.json
run_irregular_control --engine graph --boundary fit --warmup-ms 1300 \
    --blocks 4 --check-trace --jax-static --json staticOdd.json
python3 crates/bench/compare/training/control_table.py --same-workloads \
    --phase 'T4 irregular' publicOdd.json oddStudy.json staticOdd.json \
    > irregular.csv
```
