# Where CPU Affine Search Spends Time

The [rollout loop](../../../crates/device/src/kernel/model/driver.rs) accounted for 96.24% to 99.17% of instrumented wall time across seven batches on Arm and 95.80% to 97.37% across three on Intel. This includes tree descent, prediction, backup, and final policy computation. Two UCT shortcuts showed lower median UCT latency across the panel. Both failed the regression gate. Neither shipped.

A later [round leader study](cpu-search/rounds.md) checks the larger binary search on two x86-64 hosts and compares the selector across fresh process groups. [Two attempts to reuse serial search buffers](cpu-search/serial/README.md) reduced the requested storage but missed their latency targets.

## Timing Perturbation on Arm

The [driver](../../../crates/bench/compare/cpu/search/cpu_segments.py) ran two independent processes A and A2 with the same release extension, a separate instrumented build P, and JAX. It rotated their order across 12 blocks of 41 calls after one first call and five warmups. A shows the pooled P50/P95 in microseconds. Each ratio gives the median of 12 paired block ratios at P50/P95. A2/A measures variation between identical builds.

| Case | A (Microseconds) | A2/A | P/A | Rollout | Tail Rollout | Workspace | Outside |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uct-multi` | 6,295.2/6,346.1 | 0.9993/0.9991 | 1.0034/1.0051 | 97.19% | 96.62% | 0.64% | 1.02% |
| `root-uct-multi` | 5,907.3/5,951.2 | 0.9980/0.9990 | 0.9998/1.0007 | 97.37% | 96.65% | 0.69% | 1.10% |
| `tracking-multi` | 10,960.7/11,022.5 | 1.0006/1.0006 | 0.9975/1.0024 | 98.26% | 97.93% | 0.39% | 0.65% |
| `puct-multi` | 6,274.0/6,335.0 | 1.0002/1.0011 | 0.9966/0.9976 | 97.11% | 96.43% | 0.64% | 1.07% |
| `single-tree` | 20.2/32.6 | 0.9990/1.0375 | 1.1069/1.1109 | 23.21% | 18.34% | 1.35% | 63.61% |
| `uct-wide` | 3,411.2/3,470.3 | 1.0038/1.0028 | 1.0086/1.0059 | 96.24% | 95.06% | 0.76% | 1.50% |
| `root-puct-multi` | 5,724.1/5,781.2 | 1.0128/1.0134 | 1.0017/1.0012 | 97.21% | 96.43% | 0.72% | 1.17% |
| `root-tracking-multi` | 21,537.9/21,627.8 | 1.0005/1.0009 | 1.0025/1.0022 | 99.17% | 98.98% | 0.19% | 0.37% |

Shares divide summed phase time by summed P wall time. Tail Rollout restricts both sums to the same 25 calls at or above the whole-call P95. The [patch](../../../crates/bench/compare/cpu/search/segments.patch) timestamps each group of up to eight roots. For 255 roots × 64 visits this takes 200 phase readings across 32 groups. Outside is the remaining time around the native method, including Python argument conversion and array views. The single tree with 16 visits shows a large residual and 10.7% median perturbation. Its phase shares give only a rough guide.

## Samples from the Unmodified Extension

The [sampler](../../../crates/bench/compare/cpu/search/pc_sample.py) ran A separately for three windows of two CPU seconds per case. The same symbol led each window of its case. Percentages use all samples inside the extension, including unresolved hits. The 10 ms CPU sampling clock can also land outside the extension, for example in system math routines. These release builds had no source line information, so each symbol may include inlined code.

| Case | Leading Symbol | Hits | Share | Unresolved |
| --- | --- | ---: | ---: | ---: |
| `root-uct-multi` | [index::explore](../../../crates/device/src/kernel/index.rs) | 182/539 | 33.8% | 0 |
| `tracking-multi` | [tracking::decide](../../../crates/device/src/kernel/tracking.rs) | 194/475 | 40.8% | 2 |
| `uct-wide` | [affine::decision](../../../crates/device/src/nn/affine.rs) | 77/499 | 15.4% | 1 |

## Independent `x86-64` Check

The four Intel workers repeated three 255-root cases with the [inputs](../../../crates/device/bench/_regression/workloads.py) used on Arm. A/J and A2/J compare the unmodified extension with JIT-compiled JAX. The P50 and P95 ratios stayed below one when grouped by which worker ran first. This smaller panel on a different CPU leaves the [earlier x86 slowdowns](allocation/masks/full.md) open.

| Case | A/J | A2/J | P/A | Rollout | Tail Rollout | Workspace |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `root-uct-multi` | 0.9430/0.8458 | 0.9548/0.8431 | 0.9950/0.9954 | 96.05% | 95.29% | 1.01% |
| `uct-multi` | 0.9673/0.8839 | 0.9691/0.8808 | 0.9912/1.0027 | 95.80% | 94.86% | 0.95% |
| `tracking-multi` | 0.9827/0.9389 | 0.9782/0.9277 | 1.0027/0.9985 | 97.37% | 96.94% | 0.57% |

Both diagnostics used seed 20261227 on 27 December 2026 UTC and JAX 0.12.2. Arm used Python 3.14.4 and NumPy 2.3.5. Intel used Python 3.13.18 and NumPy 2.5.5. Extension SHA-256 prefixes for A and P were `537004855291` and `f2ceb494a8ea` on Arm, `9da96c0642d5` and `cd73a921ebba` on Intel. All six native columns agreed byte for byte. JAX matched actions and visits exactly, with maximum absolute error 2.22 × 10⁻¹⁶ in floating outputs.

## Rejected UCT Shortcuts

An interior node spends its first visit on its own prediction. When its incoming count is at most the number of legal actions, at least one child is unvisited. UCT prioritizes those actions and breaks ties by prior, then slot order. Both shortcuts skip Q, logarithms, and square roots in this case.

* B widened the [first-choice branch](../../../crates/device/src/kernel/policy.rs) shared by several rules.
* C set the existing `unseen` flag inside [UCT index evaluation](../../../crates/device/src/kernel/index.rs) before scanning actions. It matched the full scan in focused tests with both tree precisions. We tested C on Arm only.

Each [native gate](../regression.md#how-the-gate-decides) compared a candidate with an uninstrumented control A using seed 20261228, five warmups and 16 alternating blocks of 31 calls. Ratios are medians across three action widths (2, 5 and 17) and two root schedules. Flags count P50/P95 regressions after Holm correction over 36 tests per run. All 54 pairs matched byte for byte across six native outputs and passed the NumPy transition check.

| Rule | Arm B/A | Arm B Flags | Intel B/A | Intel B Flags | Arm C/A | Arm C Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UCT | 0.9799/0.9822 | 0/0 | 0.9827/0.9805 | 0/0 | 0.9942/0.9940 | 1/0 |
| PUCT | 1.0082/1.0096 | 5/1 | 1.0032/1.0026 | 2/0 | 0.9934/0.9944 | 2/1 |
| Tracking | 1.0037/1.0056 | 4/1 | 1.0014/0.9861 | 0/0 | 0.9997/0.9988 | 1/0 |

All 18 flagged ratios remained above one when split by run order. On Intel, B slowed `root-puct-binary` at P50 in every block. B/A was 1.0537 with A first and 1.0529 with B first. The 95% family interval was 1.0345 to 1.0648. On Arm, C slowed `root-uct-wide` at P50 in every block, with a ratio of 1.0183 and a family interval of 1.0158 to 1.0199.

Four of C's five flags repeated B's PUCT and Tracking regressions on Arm. The two runs used separately built controls. For `root-puct-binary`, where C's shortcut never runs, its pooled median of 971.4 µs fell between the controls at 949.8 and 1,039.5 µs.

## Same-Source Controls on Arm

Three clean release builds used identical control sources. Changing only Cargo's target directory reproduced the entire extension byte for byte (SHA-256 prefix `742c689c3202`). Moving the sources to a different path of equal length and reusing the original, emptied target path changed the binary (`c2036a571b96`). Its `.text` grew by 320 bytes. These fingerprints cannot locate a change in the hot loop.

We ran the same 18 inputs on one core with four successive groups of fresh workers per case. Each group had two processes loading the original extension and one for each rebuild. They ran four [balanced blocks](../../../crates/device/bench/_timing.py) of 21 calls after five warmups. All 288 workers agreed byte for byte on the six native outputs within each case.

Comparing each of the other workers with the first gave 108 two-sided sign tests across 16 paired blocks per case. After Holm adjustment, only three P50 differences were flagged. The relocated build was slower on `uct-multi` (0.29%), `puct-wide` (0.54%) and `tracking-multi` (0.46%). None repeated C's flags. On `uct-multi`, switching to the second process running the original binary reversed the observed difference to −0.22%.

Blocks within a group share process state. On `root-uct-wide` the two processes loading the same file gave median P50 ratios of 0.9999, 0.9979, 1.0287 and 0.9706 across restarts. This span includes C's 1.0183. The four pooled medians on `root-puct-binary` ranged from 973.0 to 985.9 µs, leaving the larger historical spread unexplained. With four independent groups the smallest two-sided sign probability is 0.125. Treat the block flags as diagnostics. Future comparisons should hold source paths fixed and use fresh process pairs as the sampling unit.

## Reproduce

The commands reproduce the profiling procedure and pairwise gate on current builds. The rejected candidates and four-way control experiment used temporary code. For a pairwise process check, copy A to a separate directory B with distinct files, verify matching hashes and repeat the gate with fresh processes.

Start at the repository root on Linux with the [release environment](../regression.md#reproduce) and `maturin` installed. Use a quiet CPU. Both tools select the first allowed CPU or accept `--cpu N`. The sampler requires glibc, one thread, an unused SIGPROF timer, `addr2line` and an unstripped control extension. It verifies the control binary, workload, seed, and CPU against the timing report.

```bash
set -eo pipefail
probe=crates/bench/compare/cpu/search
work=$(mktemp -d)
mkdir "$work/tree"
tar --exclude=target --exclude=.venv --exclude=__pycache__ -cf - \
    Cargo.toml src crates/bench/{Cargo.toml,src} envs validation device/{Cargo.toml,src,python} |
    tar -x -C "$work/tree"
install=(python3 -m pip install --no-build-isolation --no-cache-dir --no-deps)
"${install[@]}" --target "$work/A" "$work/tree/device/python"
patch -s -F0 -d "$work/tree" -p1 < "$probe/segments.patch"
"${install[@]}" --target "$work/P" "$work/tree/device/python"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 "$probe/cpu_segments.py" --control "$work/A" --probe "$work/P" --jax \
    --output "$work/segments.json" --case uct-multi root-uct-multi tracking-multi \
    puct-multi single-tree uct-wide root-puct-multi root-tracking-multi
for name in root-uct-multi tracking-multi uct-wide
do
    python3 "$probe/pc_sample.py" --control "$work/A" --segments "$work/segments.json" \
        --case "$name" --output "$work/pc-$name.json"
done
```

For the x86-64 timing subset, use `--case root-uct-multi uct-multi tracking-multi` and skip symbol sampling. For a separate rule comparison, install the uninstrumented candidate in `$work/B` and run the full panel against A. The gate writes its report before returning a failure status on regressions.

```bash
PYTHONPATH="$work/B:$PYTHONPATH" python3 crates/device/bench/regression.py --native-only \
    --against-native "$work/A" --gate --seed 20261228 --blocks 16 --repeat 31 \
    --json "$work/rules.json" --case {,root-}{uct,puct,tracking}-{binary,multi,wide}
```
