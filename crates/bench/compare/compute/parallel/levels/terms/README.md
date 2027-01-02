# Preserving a Continuation When Rewards Cancel

This [overlay](build.py) keeps the original [level evaluator](../README.md) intact. It uses the revised packed module for normalization. The [CUDA kernel](device.rs) and [host simulation](host.rs) compute separate compensated sums for rewards and signed continuations. They combine the high parts and their errors at the end. Equal outcome weights permit summing before division. The earlier weighted calculation remains available if the revised sum overflows. Single outcomes use a direct return. The CUDA implementation rounds each weighted term with `fma(w, x, 0)` before compensated addition. In the inspected compiler output the addition remained separate.

## Reproduction

First reproduce the failure of the previous kernel. Then test the correction. The [boundary diagnostic](../boundary.py) intentionally exits with a failure status when the old implementation loses a decision. Its original status is part of the evidence.

```sh
d=crates/bench/compare/compute/parallel/levels
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/terms.XXXXXXXX")
python3 -BS "$d/build.py" --work "$w/previous"
python3 -BS "$d/boundary.py" --worker "$w/previous/levels" --save "$w/failure"
```

```sh
python3 -BS "$d/terms/build.py" --work "$w/updated"
python3 -BS "$d/terms/probe.py" --worker "$w/updated/levels" --save "$w/check"
```

These commands use only CPU arithmetic. For a CUDA run in fresh directories, add `--deps "$RSP"` to each build and `--backend cuda` to each probe, using the same dependency setup as the original evaluator. The [extended check](probe.py) compares the complete reports in both launch orders against the independent scalar reference. It records binary32 errors separately.

## Targeted Check

The same [HW4](../../../../../measurements/hardware.md) used for the [initial check](../numerics.md) evaluated a new packed revision. The revised builder preserves log probabilities before rounding subnormal priors. With weights `[3u, 2]`, `u = 2^-1074`, scores `[744, 0]`, and unit penalty, both CUDA versions returned 0.4913491600410569 for the first forward probability in binary64. Both chose slot 1. Binary32 rejected the input.

Another case gave action 0 two outcomes of weights 1 and 3, rewards `3 × 2^60` and `−2^60`, and a common continuation of 1. Action 1 paid 0.5. The previous level kernel rounded away the continuation within each outcome. It scored action 0 as zero and chose the wrong maximum in both precisions. The updated packed CPU calculation returned 1. The earlier device kernel failed five root readouts per schedule and precision. It retained agreement between schedules even while both were wrong.

The correction recovered the score and choice in both precisions. The seven targeted graphs comprised the two cases above, the wide and chance fixtures, a negative continuation, a near tie, and cancellation with weights 1 and 2. Binary64 met the [reference check](../../factor/protocol.md) on all seven in each schedule. The largest scaled error in scores or values was 2.04e-14. In binary32 the two schedules retained the same five internal readout changes on the wide forest. A difference of `2^-40` in the near tie caused five root readout changes including a complete switch of the one-hot policy.

The first diagnostic used four CPU checks and 14 completed CUDA processes with 176 level launches. It took 5.60 seconds of wall time, 1.41 seconds of user time, and 3.19 seconds of system time. The correction used seven CPU checks and 26 completed CUDA processes with 272 launches. It took 10.17, 2.76, and 5.61 seconds respectively. Each run also had two expected binary32 rejections. The highest observed memory use across both runs was 299,532 KiB process RSS and 108 MiB sampled device memory. The workloads differ. These checks support no speed comparison or universal accuracy claim.

| Item | SHA-256 |
| --- | --- |
| Updated packed source | `4ac390e8a2c3e500693a0113a9317cc1bc61a6e9b6a87bc4aef5a338c1ba170d` |
| Updated normalization with previous kernel | `49a9dda37086015c1f9cc57ecc7ce98b8b4815b618b53cc35ef6f3fdeda5b151` |
| Corrected executable | `445da7f5fc2adee72e2ed5c774f5ea6482a9bfeec43d5f56a7af06f993252729` |
| Corrected build manifest | `536b7569356846a6f2dcb589640d0d663aefe3af68d7667455af46ce2bd04ff2` |
