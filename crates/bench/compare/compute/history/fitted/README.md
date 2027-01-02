# Fitted Q and H14 on the Same Histories

**Fitted Q improved average return in all four comparisons. It failed every
paired risk check.** Keep the existing defaults and stop before spending a
fresh training or timing budget. This retrospective [screen](protocol.md)
compares complete procedures on previously published tasks and histories.
The old results informed the question. These observations cannot qualify a
new method for deployment.

## Paired Decisions

The [Triangle archive](../triangle/) supplies 224 histories each for Recovery
and Throughput. Each training step observes one fixed action at each of 30
states, with all three actions available to the deployed policy. Each history
pauses twice at unannounced dates. The same five anchors, masks, binary
outcomes, and pauses feed both methods. The earlier [linear study](../lspi/)
contributes its eight-step fitted Q iteration (FQI) rule and verification
code. All observations here come from Triangle.

Triangle averages one H14 neural trajectory as it runs. FQI accumulates counts
and refits 18 coefficients from zero at each pause. Both use the observed
reward, successor and discount .95. FQI sums the rewards in cents and uses
binary64 arithmetic. H14 trains in single precision. The comparison includes
the effects of parameterization, precision, and update rule. It evaluates
decisions at the 30 observed starts only.

The following [paired changes](../../../../measurements/samples.md) (`pairs.tsv`) subtract Triangle from FQI.
A change of at least 0.025 in either direction counts as large. There were
no ties. Each row has 224 pairs.

| Task | Stop | Mean | Paired SE | Wins / Losses | Large Gains / Losses | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Recovery | Early | +0.02818 | 0.00326 | 175 / 49 | 106 / 23 | −0.11345 |
| Recovery | Late | +0.02466 | 0.00304 | 177 / 47 | 101 / 25 | −0.11275 |
| Throughput | Early | +0.01325 | 0.00297 | 136 / 88 | 70 / 35 | −0.11775 |
| Throughput | Late | +0.00965 | 0.00285 | 119 / 105 | 60 / 30 | −0.11598 |

Both halves cleared +0.0005 and the full mean exceeded that margin by more
than one paired standard error in each cell. Each also exceeded the limit of
two severe losses. [Across either stop](../../../../measurements/samples.md) (`summary.tsv`), 29 Recovery histories
and 40 Throughput histories lost at least 0.025. In 19 Recovery and 25
Throughput histories, the loss reached that threshold at both stops. The worst Recovery change occurred on history 73 at
both dates. Longer training can leave the same decisions vulnerable.

[Action regret](../../../../measurements/samples.md) (`policies.tsv`) fell and the optimal action hit rate rose in
every cell. The proportion of unsupported choices rose on Recovery and fell
on Throughput. Descriptive comparisons with Best (the prior H14 choice that
knows the horizon) and Quadratic (the highest-mean published planner in
each cell) also passed the mean checks and missed every risk check.

## Post Hoc Distribution Checks

Two definitions of poor performance give different answers. The first four
numeric columns below average the **lowest 10% of each method's own returns**.
Those columns may select different histories. The last column takes the
**lowest 10% of paired FQI minus Triangle differences**. It measures how far
the candidate fell behind the comparator on the same histories.

| Task | Stop | FQI | Triangle | Best | Quadratic | Paired Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Recovery | Early | 0.88968 | 0.87521 | 0.87511 | 0.88695 | −0.05676 |
| Recovery | Late | 0.89197 | 0.88022 | 0.88080 | 0.88747 | −0.05715 |
| Throughput | Early | 0.05715 | 0.01662 | 0.01832 | 0.00502 | −0.05874 |
| Throughput | Late | 0.05862 | 0.02595 | 0.02169 | 0.00312 | −0.05921 |

For example, on late Throughput, ranking histories by paired change gives
mean returns of 0.07252 for FQI and 0.13173 for Triangle in the bottom tenth.
Triangle performed above its own overall mean of 0.11495 on these histories.
The registered rule protects histories where the current policy performs well
even when the candidate's own lower tail improves.

[Distribution details](../../../../measurements/samples.md) (`tails.tsv`) use 22.4 observations of mass per column,
sharing any boundary weight equally across ties. Paired quantiles interpolate
linearly at zero-based position `p × (n − 1)` for probability p. The medians
were +0.02370, +0.02291, +0.00949 and +0.00367 in row order. The 10th
percentiles ranged from −0.03440 to −0.02482.

Splitting by [the fifth anchor](../../../../measurements/samples.md) (`layouts.tsv`) leaves 112 histories per layout.
For x = 1/8 and 7/8, severe loss counts were 12 and 11 on early Recovery,
13 and 12 on late Recovery, 19 and 16 on early Throughput, and 18 and 12
on late Throughput. Both layouts had persistent losses. The repeated
`severe_both_stops` column counts a single intersection per layout. Layout
tracks offset parity here, so this split cannot isolate a causal mechanism.
These distribution checks were added after the decision.

## Engineering Scope

[Work counts](../../../../measurements/samples.md) (`work.tsv`) cover 7,845,600 reused observations through the late
stop, including every early prefix once. The original H14 fits used 261,520
optimizer steps and 18,469 copies. FQI takes 7,168 linear solves, reusing a
factorization through each group of eight. A solve and a neural update have
different costs. The two historical machines and instrumentation differ.
There is no matched speed estimate.

A deployed FQI model uses 144 bytes of coefficients, versus 908 bytes of
parameters in the H14 model. These exclude feature construction, training
state and scratch space. For just these 30 known starts either policy can
also use a 30-byte action table. The smaller parameter payload alone gives
no serving advantage on that interface.

## Reproduction

On 2026-12-29 UTC the [protocol](protocol.sha256) was frozen at 17:24:32 and
the [reader](lock.sha256) at 17:27:33. The first paired replay began at
17:27:48. It reused only the three files in [compute-triangle](../triangle/records.sha256).
No separate data archive is required.

From the project root use Python 3.11 or newer with the standard library.
The two tests run without archived data. Set `r` to the restored records
directory for a full review.

```sh
g=crates/bench/compare/compute/history/fitted
r=crates/bench/compare/compute/history/triangle/records
python3 -BS "$g/test_fitted.py"
python3 -BS "$g/test_tails.py"
python3 -BS "$g/review_fitted.py" --records "$r" | diff -u "$g/summary.tsv" -
python3 -BS "$g/tails.py" --records "$r"
```

The reader verifies the archive hashes and committed job order, then solves
three six-dimensional blocks with 44-digit arithmetic. The registered native
check also compiled the original Rust 1.101.0 [worker](../lspi/worker.rs).
All 7,168 greedy vectors agreed across the two calculations. Coefficients
and final scores matched within 1e−8. All control means matched the published
values within 1e−10. To repeat the native check, add `--native` to the
`review_fitted.py` command. The worker receives reconstructed observations
in memory. The ordinary reader requires no Rust build or neural training.
