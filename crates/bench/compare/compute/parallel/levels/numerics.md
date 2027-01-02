# Level Evaluation on CUDA

One immutable [packed graph](../factor/packed.md) supplied the prior, max, and forward KL rules. Each rule kept its own values, action scores, policy, first best slot, and first modal slot. This public check tested a numerical implementation. It measured no new model, environment, or decision quality. The costs below describe the check and support no speed claim.

## Results

[HW4](../../../../measurements/hardware.md) evaluated all 20 [fixtures](../factor/fixtures.py) plus the [wide forest](compare.py) with seven roots and up to 257 actions. Nineteen graphs had one root, one had four, and one had seven. The graphs spanned 1 to 65 levels. The wide forest had 17 states, 1,857 actions, and 3,711 outcome records. It shared children across roots and included signed discounts and links that skipped a level.

The [reference](../factor/reference.py) used rational weights and high precision exponential evaluation. Each process calculated all three rules twice and required equal bits on the repeat. Running all three rules together at each level gave byte-identical reports to finishing one rule at a time. Each row below counts one schedule once. Numeric entries count values, scores, and probabilities. Readouts count both indices, including the missing indices of leaves.

| Format | Accepted Graphs | Numeric Entries | Largest Scaled Value or Score Error | Largest Probability Error | Changed Readouts | Changed Readouts at Roots With Actions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f64 | 21 | 14,418 | 4.13e-16 | 3.05e-16 | 0 of 1,908 | 0 of 168 |
| f32 | 18 | 14,358 | 2.03e-7 | 1 | 5 of 1,872 | 0 of 150 |

Errors are absolute differences divided by the greater of one and the reference magnitude. The binary64 comparisons followed the [factor tolerance](../factor/protocol.md). Binary32 reported differences without a closeness requirement. Of the readouts, 1,272 and 1,254 respectively belonged to states with actions. The three rejected inputs in each binary32 schedule were `small`, `mixed`, and `large`. Conversion failed before uploading a graph.

All five changes occurred at the same internal state in the wide forest. Its two action returns were 1 and `1 + 2^-28`. Binary32 rounded them to a tie. All three rules changed their best slot, and max and forward changed their modal slot. Max switched its entire unit mass. This deliberate example illustrates a failure mechanism. Its frequency estimates nothing about natural tasks.

## Limits and Cost

The original comparison missed a separate failure of the shared binary64 prior normalization. With `u = 2^-1074`, weights `[3u, 2]`, and unit penalty, rounding the smaller normalized prior to `2u` can materially change forward KL. For scores `[−ln(u) − ln(1.5), 0]`, the original packed CPU solver and the host simulation both returned about 0.57143 on the first action. The reference gave about 0.5. This diagnostic came after the device check. The table covers the original graphs only.

A preliminary wide check used four processes, eight solves, and 48 level launches in 2.27 seconds. The full check used 84 processes, including six expected conversion failures, 156 solves, and 1,936 level launches in 29.60 seconds. These totals include Python validation. User and system CPU totals were 0.74 and 1.06 seconds for the preliminary check, then 6.11 and 18.07 seconds. Maximum process RSS was 300,392 KiB across both checks. At 200 ms intervals the highest observed device memory use was 108 MiB including an 11 MiB baseline. Sampling can miss short peaks.

The [build](build.py) used rustc 1.101.0 on x86-64 Linux. The following SHA-256 digests identify the original check. Rebuilding after a source change produces a new experiment.

| Item | SHA-256 |
| --- | --- |
| Reference module before adding the view | `16acf9018388237244ab057744fcd98aba667db44e3b90a7782fe06f8e5b5abd` |
| CUDA executable | `3133fe125443b486147f0210b5d071b08a4eab25fd4cea8c965cb21eaa9678f8` |
| Build manifest | `c5085d4c01e72eb9728b22ca11c2a27c683a87b493a915331b23cda76126df36` |
| Comparison script | `6797e427a97adc490e014e39d521c0f99a8284364b961c1e1f5ef34e6822a88b` |
| Original fixtures | `e12323debc0f6f2c4eee80a4388ccc926dccb59888b8d7ecccb22372e725e530` |

The [targeted follow-up](terms/README.md) records a second failure from canceling rewards, the original disagreement, and a separate correction.
