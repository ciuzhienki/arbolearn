# CPU Search on Continuous Affine States

On 26 December 2026 (UTC), Rust took 26% to 29% longer than JAX at the median on [HW7](../../../crates/bench/measurements/hardware.md) (x86-64) with 1,023 roots and 45 visits. Shuffling preserved the gap. On the same host the gap appeared at 65 roots when the budget rose from 17 to 45. Rust had lower median latency throughout on [HW1](../../../crates/bench/measurements/hardware.md) (AArch64).

## Warm Latency

Cells show Rust/JAX ratios for median latency and P95. Each is the median of 16 block ratios. Bold marks a slowdown after a one-sided sign test and Holm correction at 5%. Each host had three [test families](../regression.md#tests-and-intervals). The original cases contributed six tests. The order panel and the budget comparison each contributed twelve.

| Case | Roots × Visits | Intel | Arm |
| --- | ---: | ---: | ---: |
| `single-tree` | 1 × 16 | 0.136 / 0.156 | 0.092 / 0.122 |
| `forest` | 65 × 32 | **1.123** / **1.202** | 0.591 / 0.590 |
| `parallel` | 1,024 × 32 | **1.533** / **1.531** | 0.622 / 0.614 |
| `ordered-65` | 65 × 17 | 0.828 / 0.824 | 0.496 / 0.497 |
| `shuffled-65` | 65 × 17 | 0.819 / 0.837 | 0.492 / 0.488 |
| `ordered-257` | 257 × 31 | 1.336 / **1.609** | 0.756 / 0.753 |
| `shuffled-257` | 257 × 31 | **1.332** / **1.611** | 0.750 / 0.746 |
| `ordered-1023` | 1,023 × 45 | **1.257** / **1.267** | 0.569 / 0.568 |
| `shuffled-1023` | 1,023 × 45 | **1.287** / **1.270** | 0.582 / 0.581 |

For `parallel` on the Intel CPU, dividing pooled medians gives 10.684 ms / 7.907 ms = 1.351. Dividing within pairs first gives 1.533 overall, 1.614 in the first half, and 1.398 in the second. Workers stayed alive across blocks. Drift can weaken the independence assumption behind the tests.

## Vary Roots and Visits Separately

A separate run crossed three batch sizes with two budgets on the same shuffled states for each size. Repeated cases used fresh workers. With 17 visits, increasing the batch from 65 to 257 roots exposed a slowdown on the Intel CPU. With 1,023 roots a larger budget narrowed the median gap there. The timings show no single threshold that transfers across hosts.

| Roots | Visits | Intel | Arm |
| ---: | ---: | ---: | ---: |
| 65 | 17 | 0.951 / 0.937 | 0.500 / 0.500 |
| 65 | 45 | **1.333** / **1.311** | 0.652 / 0.648 |
| 257 | 17 | **1.578** / **1.549** | 0.766 / 0.755 |
| 257 | 45 | **1.722** / **1.677** | 0.746 / 0.737 |
| 1,023 | 17 | **1.386** / **1.890** | 0.808 / 0.797 |
| 1,023 | 45 | **1.267** / **1.411** | 0.577 / 0.576 |

The budget affects compilation as well as work. [JAX](../../../research/jax/arbolearn_jax/_search.py) omits depth tracking when the budget is at most the depth limit. It keeps the check for 45 visits. Neither workload reaches the limit.

## Work and Limits

* The [original generator](../../../crates/device/bench/affine.py) gives `forest` 64 negative states and one positive state. The new panel mirrors stratified positive samples on a 24-bit grid and adds a tie at zero. Each shuffled case permutes the same states in new workers. Load changes can affect comparisons across cases.
* Both actions have positive priors and their visit counts differ by at most one. Paths reach at most 23 edges, below the depth limit of 24. Every visit expands a new edge. The [tests](../../../crates/bench/compare/tests/test_affine_panel.py) check ties, independent scalar dynamics, and invariance to row order.
* Both workers prepare predictions and matrices before timing. JAX takes these as runtime arguments and can specialize on shapes. Rust processes root indices on each call. Timing includes all six host arrays. Actions and counts matched exactly. The largest absolute float64 difference was 4.44 × 10⁻¹⁶.
* Each worker used logical CPU 2, even for `parallel`. Both hosts ran JAX 0.12.2 and each kept one Rust build. The Intel host used Python 3.13.13 and NumPy 2.5.5. The Arm host used Python 3.14.4 and NumPy 2.3.5.

The [allocation panel](allocation/README.md) repeats the comparison with two root schedules, three rules, and two model representations on both machines.

## Reproduce

From the checkout root, recompute ratios and Holm probabilities from the [CSV](../../../crates/bench/measurements/index.md#regression-affine) with the [checker](affine-check.py). It reads each block's median and nearest-rank P95 in nanoseconds. An asterisk marks a slowdown. The original reports supply pooled times, first call, maximum error, and peak process RSS. RSS includes startup and compilation.

```sh
python3 -B -S docs/performance/regression/affine-check.py
```

Follow the [release setup](../regression.md#reproduce) and choose an available CPU. Each worker makes one initial call and five warmups before 16 paired blocks of 57 calls. The first engine alternates. A slowdown exits with status 1 after saving the JSON. The final measurement command uses the Arm run order. Append `--reverse` to that command to reproduce the Intel run order.

```sh
out=$(mktemp -d)
export PYTHONPATH="research/jax${PYTHONPATH:+:$PYTHONPATH}"
taskset -c 2 python3 crates/device/bench/regression.py --seed 20261225 \
    --blocks 16 --repeat 57 --gate --json "$out/original.json" \
    --case single-tree forest parallel
taskset -c 2 python3 crates/device/bench/regression.py --seed 20261225 \
    --blocks 16 --repeat 57 --gate --json "$out/panel.json" \
    --case ordered-65 shuffled-65 ordered-257 shuffled-257 ordered-1023 shuffled-1023
taskset -c 2 python3 docs/performance/regression/affine-check.py --measure-cross "$out/cross.json"
python3 -B -S docs/performance/regression/affine-check.py \
    --reports "$out/original.json" "$out/panel.json" "$out/cross.json" > "$out/affine.csv"
python3 -B -S docs/performance/regression/affine-check.py --csv "$out/affine.csv"
```
