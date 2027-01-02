# Does the Tracking Speedup Survive a Change of Library Order?

**Keep the existing implementation.** The [candidate](../tracking/mask.patch) cleared the speed criterion in 30 of 32 applicable configurations, including all 18 game settings. Three of those 30 failed controls comparing identical sources. That leaves 27 of 32, including 17 of 18 game settings, clear of both checks. The net timing benefit remains unresolved. One configuration with unchanged UCT code missed the safety criterion. The [registered decision](../../../../measurements/samples.md) (`decision.tsv`) requires all these checks to pass.

## What Stayed the Same

A 32-bit mask reduces the number of candidate comparisons inside a Tracking decision. It preserves the scalar order of the normalizing sum. See the [argument and first test](../tracking/README.md) and the [individual branch check](../selection/build.md). On this [HW4](../../../../measurements/hardware.md) and the host, that check returned the same 18 rows. Eleven exercised the branch. Both 679-byte outputs have SHA-256 `7df9a8369f8569321c4065544f0c933bc1da6f3022459eb5bd62ce861e30f0df`. This additional check uses synthetic inputs and a separate build.

In the main comparison all complete reports matched within each process before timing. Every timed action agreed with the corresponding report. Digests also agreed across processes. These tests cover the recorded outputs. They cannot prove identical internal trees for all possible data.

## Time per Batch

The [protocol](protocol.md) used the original and modified libraries in both orders, with original versus original and candidate versus candidate as controls. We ran 32 processes in sequence on four panels with 48 configurations each. Each process tested one family of configurations, one panel, and one library pair. The measured session took about 27 minutes. We did not use a neural model.

These [clocks](../../../../measurements/samples.md) (`clocks.tsv`) show the median across 32 blocks of the mean milliseconds per call in forward order, with 128 visits and a cap of 16. The timer includes returning the chosen actions. The [setup costs](../../../../measurements/samples.md) (`setup.tsv`) are separate. The last column gives the median of the [stress ratios](../../../../measurements/samples.md) (`ratios.tsv`) across 32 paired blocks. This ratio uses the less favorable order and also charges for positional differences in the controls.

| Game | Roots | Original | Candidate | Candidate Roots per Second | Stress |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tag | 1 | 6.703 | 6.230 | 161 | 0.921 |
| Tag | 1,024 | 22.539 | 16.224 | 63,116 | 0.724 |
| Stations | 1 | 19.062 | 8.688 | 115 | 0.458 |
| Stations | 1,024 | 55.048 | 34.172 | 29,966 | 0.643 |

The 1,024-root Stations trees took 58,122,240 bytes per arm. The action read took 4,096 bytes. The optimization changes neither allocation. On synthetic dense tables only the 32-visit tests at widths three and 16 missed acceleration. At width three the pooled stress ratio was 0.954. At width 16 the median in panel C was 0.973 despite a pooled median of 0.835. Both exceed the 0.95 limit on at least one required statistic.

## What Blocked Adoption

All three [control failures](../../../../measurements/samples.md) (`checks.tsv`) occurred with two copies of the candidate. The [ratios](../../../../measurements/samples.md) (`ratios.tsv`) identify the affected comparisons.

- In Stations at 32 visits and 64 roots the pooled control ratio was 1.020179. The upper limit was 1.02.
- With gaps in a width of 16, 32 visits, and one root, the panel C median reached 1.0692. The limit was 1.05.
- With gaps in a width of 32, 128 visits, and one root, the panel C median was 1.0535. The upper endpoint of 1.0523 also exceeded the limit.

Separately, in Stations with UCT, 128 visits, and one root, the forward ratio in panel C reached 1.0672. It exceeded the 1.05 safety limit despite a maximum panel drift of 0.31% in the controls. Its pooled endpoints of 0.9944 and 1.0001 leave the direction uncertain. No configuration met the criterion for a directional slowdown.

The narrower two percent warning applied to 11 of 384 control medians in seven configurations. An [exploratory count](tails.py) found 83 of 3,072 control blocks outside five percent, 56 in panel C. Among the 30 settings that cleared acceleration, each order had two reversals in 960 blocks. Both worst cases were Tag at 32 visits and cap 16. In forward order the candidate took 1.709 times as long at one root in panel D. In reverse it took 1.097 times as long at 64 roots in panel C. Eight stress ratios exceeded one and six exceeded 1.05.

The simultaneous intervals use values six and 27 in sorted order. They rely on independent signs about a common median within each comparison. Correlation within a process and changes between panels limit that interpretation. The family bound concerns those intervals alone. It gives no guarantee about the error rate of the adoption decision. Preserve the full result. A second device or a workload with substantial inference cost could answer different questions. More repetitions of this panel would not repair the failed controls.

**Clarification on 30 December 2026.** With a control ratio of 1.02 the protocol's illustrative threshold for the effect E is exactly `0.95/1.02`, about 0.93137. The rounded 0.932 in the text is too high for an acceptance test. The implemented check uses the exact inequalities.

## Reproduce

Run `scripts/test/compute crossover` with the [offline records](../../../../measurements/README.md). It recomputes all five tables and the reversal counts. The archive includes input and report digests, elapsed times, and the [build identities](../../../../measurements/samples.md) (`binaries.json`). Recreating the reports themselves requires rebuilding and running on CUDA. See [both library orders](build.md) and [the layout checks](../holes/build.md).
