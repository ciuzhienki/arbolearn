# Supervised Quality with the CPU Plan

The [CPU plan](../../archive/plan/README.md) matched the [ordinary Burn panel](../README.md) exactly on every saved held-out metric before training and after 129 updates. Across 91 pairs, this includes cross entropy, accuracy, root mean square error, and mean absolute error where applicable. The JAX results and the counts of class disagreements also matched. The original quality tables apply unchanged.

The same three pairs failed through update 33 and the same 18 failed at update 129. All 39 odd cases passed. With native JAX powers, wide classification passed at 129 on 3 of 13 seeds and wide regression on 8. The integer power controls passed on 12 and 11 respectively. They repeat the Rust runs on the same fixtures, leaving 65 distinct Rust workloads across 13 seeds.

## What Changed

At all four checkpoints, the parameter and score comparisons with JAX retained identical maxima and first mismatches. These summaries cannot establish equality of every tensor element. All 91 JAX worker digests matched and all 91 Rust worker digests changed.

The training loss summaries changed in 88 pairs at one or more checkpoints. Each peak gives the maximum absolute gap between Rust and JAX over that prefix. Largest Peak Change compares those peaks across runs. Loss Failures counts pairs with a loss beyond tolerance. All first failures occurred at the same steps as before. Changed First Values counts changes in the Rust loss at those steps.

| Updates | Changed Summaries | Changed Peaks | Largest Peak Change | Loss Failures | Changed First Values |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 72 | 72 | 5.36442e-07 | 0 | 0 |
| 33 | 73 | 73 | 5.96046e-07 | 0 | 0 |
| 129 | 80 | 79 | 5.96046e-07 | 11 | 10 |

The original reports confirm that Rust quality also matched at updates 1 and 33. They allow a direct comparison of the two Rust traces at 129 updates. Training losses differed in 91 pairs at 9,055 of 11,739 updates. The largest absolute difference was 8.34465e-07. It occurred at update 23 in wide classification on seed 406, below the absolute tolerance of 5e-6. The counts include the integer power controls.

## Verify and Repeat

Run the [reader](../review.py) from the repository root. It uses the Python standard library. The first command checks both archives against this comparison. The second requires the original report directories and compares individual training losses. Adjust their paths as needed. The [plan archive](../../../../../measurements/index.md#supervised-quality) and the [ordinary archive](../../../../../measurements/index.md#supervised-quality) omit those traces.

```sh
dir=crates/bench/compare/training/supervised/quality
python3 -BS "$dir/review.py" "$dir/plan/seeds.jsonl" --readme
python3 -BS "$dir/review.py" "$dir/plan/seeds.jsonl" --readme \
    --raw cq492 --baseline-raw quality282 quality282-mse-powi
```

The SHA-256 digests identify the archives and measured executable.

```text
4b5c6106fa83c45b16b0bc0e16ac55a37e2795c2827370ed2bf1ecf8a5c66a62  seeds.jsonl
e9f9d2867ca60b699ce5cda3f271e6a12d1488f560ed49cd1f51649739662b02  ../seeds.jsonl
63626b060a3a763898c7c004f9b1299f41e8c1184c468f03b7286e281f24a0ef  fit485/supervised
```

Use the [plan build and environment](../../archive/plan/README.md#verify-and-repeat) with the [original seed loop](../README.md#repeat-the-panel). Set the worker to the plan executable and add `--cpu-plan` to `--group --pairs 1 --repeat 1`. Keep `--powi` only on the two wide controls. Use logical CPU 7 throughout. The ordinary panel used CPU 12 for 78 pairs and CPU 10 for the 13 wide regression controls. The worker versions and CPU assignments both changed. These measurements assess numerical agreement and held-out quality.
