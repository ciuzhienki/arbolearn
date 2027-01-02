# Can a Better Value Forecast Replace Search?

**Keep the search budget.** On the 48 validation maps every sampled root had lower mean absolute successor error with the trained model. Choosing the largest reward plus forecast still lost 0.029 ticks per decision to the local estimate and 0.390 to the tuned search at 128 transitions. The two [routes](../../../../measurements/samples.md) (`routes.tsv`) both stopped at the [validation screen](../../../../measurements/samples.md) (`screen.tsv`). Neither [confirmation panel](seeds.sha256) opened.

## What Changed

[Stations](../waves/world.md) has eight turns, known fares, and 32 possible destinations. Each result scores the first decision followed by optimal play. One tick is 1/32 of a return unit. The [protocol](protocol.md) holds the prior fixed. L forecasts the best immediate reward at a state. N uses a single [frozen network](../neural/training.md) trained on separate public schedules. A evaluates all 32 actions once. AL uses L on the successors, and AN uses N.

The [development choices](../../../../measurements/samples.md) (`selection.tsv`) used 24 new maps. Both forecasts received the same 16 search configurations at each budget. The strongest fixed control C could also use the prior Z, AL, or cheaper searches. Each of the 48 independent validation maps contributed 32 matched starts. The [paired effects](../../../../measurements/samples.md) (`effects.tsv`) below use means over maps. Bounds add or subtract **one** standard error for screening. The tail averages each map's two largest losses, filling empty places with zeros.

| Proposal | Control | Mean Gain | Lower Bound | Mean Tail | Upper Tail Bound | Regressions | Worst Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AN | AL | −0.029 | −0.079 | 1.979 | 2.162 | 176 | −6 |
| AN | C32 = N32.R4 | −0.298 | −0.344 | 2.510 | 2.688 | 263 | −6 |
| AN | C128 = N128.M4 | −0.390 | −0.437 | 2.625 | 2.794 | 340 | −6 |
| N32.R4 | L32.T4 | +0.085 | +0.066 | 0.906 | 1.000 | 80 | −4 |
| N128.M4 | L128.Q16 | +0.059 | +0.045 | 0.542 | 0.613 | 51 | −3 |

AN needed a gain of at least 0.125 over AL with a positive lower bound, preservation within 0.125 of each C, and upper tail bounds at most two. It failed all three comparisons. The two searches with N passed the tail criterion but fell short of 0.125 mean gain. The long-budget L control left only 0.148 ticks of regret. Reaching the gain criterion would have required eliminating about 84% of it. Smaller benefits remain plausible. See the [development sensitivity](../../../../measurements/samples.md) (`sensitivity.tsv`) for the projected precision conditional on the chosen controls.

Each tuned comparison changes the search rule as well as the forecast. R4 uses Regularized allocation, T4 uses Tracking, M4 backs up a maximum, and Q16 uses PUCT. [Holding T16 fixed](../../../../measurements/samples.md) (`context.tsv`), the change to N cost 0.064 ticks at 32 edges and gained 0.018 at 128. No result here establishes transfer to other tasks, other training runs, or sequences of approximate decisions.

## Why the Absolute Error Misled

The [successor diagnostics](../../../../measurements/samples.md) (`errors.tsv`) cover 49,152 action values on validation. The raw mean absolute error fell from 15.799 to 1.897 ticks. L only looks one turn ahead and its mean signed error was −15.799. A common offset cannot change an argmax. After subtracting the mean error at each root, the absolute error rose from 1.048 to 1.078. The error in the top-two gap rose from 0.988 to 1.007. Agreement on strictly ordered true pairs, giving half credit for estimated ties, fell from 94.69% to 94.57%.

All 1,536 roots [improved in raw error](../../../../measurements/samples.md) (`relation.tsv`). AN improved return at 179 of them by 322 ticks in total. It tied at 1,181 and lost 367 ticks across 176 others. On map 1900610820, state 444, action 20 earned 14 ticks. AL and both selected controls chose action 27 for the optimum of 20. Losses of at least four ticks relative to AL occurred at 25 starts on eight maps. Even with N and 128 edges, M4 lost to Q16 with L on 51 starts. The absence of four-tick losses in that pairing cannot establish safety. See the [paired losses](../../../../measurements/samples.md) (`losses.tsv`).

The [full matrix](../../../../measurements/samples.md) (`quality.tsv`) separates missed coverage from regret inside the visited set. AN covered every action but incurred 0.480 ticks of regret. N128.M4 covered only four actions per root. It lost 0.031 ticks to coverage and 0.059 inside the set. N128.K1 covered everything and lost 0.306 ticks. The exact solver averaged 21.063 ticks, and Z left 0.603 ticks of regret. At 128 transitions the depth-four rollout with N lost 2.482 ticks. Depth eight always ends at the zero sink and shares one observation across forecasts.

## Time and Work

The [serial clocks](../../../../measurements/samples.md) (`latency.tsv`) below give validation medians in milliseconds. The batch column times one pass over 32 starts with the specified inputs ready. The service illustrations include table construction, any required solve or neural preparation, and a resident model. They scale each map's observed per-root work linearly, with board construction once per on-demand batch. These estimates use no deduplication across starts. They cannot predict other machines, concurrent requests, or accelerators.

| Method | Batch | One Start | 32 Starts | 1,024 Starts |
| --- | ---: | ---: | ---: | ---: |
| Z | 0.001 | 5.172 | 5.174 | 5.245 |
| AL, cached | 0.004 | 5.172 | 5.176 | 5.308 |
| AL, on demand | 0.031 | 5.173 | 5.203 | 6.163 |
| AN, cached | 0.004 | 13.804 | 13.808 | 13.933 |
| AN, on demand | 1.021 | 5.205 | 6.184 | 37.813 |
| L32.T4 | 1.865 | 5.229 | 7.038 | 64.723 |
| N32.R4 | 1.982 | 13.865 | 15.756 | 76.866 |
| L128.Q16 | 6.442 | 5.370 | 11.545 | 211.399 |
| N128.M4 | 8.610 | 14.064 | 22.320 | 289.805 |
| Exact DP | 0.003 | 5.900 | 5.903 | 5.996 |

The [preparation ledger](../../../../measurements/samples.md) (`preparation.tsv`) explains why a cheap lookup can hide expensive preparation. Building the common table took a median 5.172 ms for 4,293,132 bytes of payload. Dynamic programming (DP) inspected 262,144 edges in 0.728 ms with 294,916 bytes for values and root scores. Building the feature rows took 3.362 ms, 262,144 local gain calculations, and 3,146,112 bytes. Filling the 65,544-byte value cache took 5.305 ms for 8,192 live predictions. Loading the 50,180-byte model took 0.113 and 0.177 ms once per stage. The experiment also paid for copying and switching between forecasts. A single deployment would omit these switches. A solver built directly on fares could avoid the common table.

The [work ledger](../../../../measurements/samples.md) (`work.tsv`) counts transitions into the sink separately from subsequent padding. The tree counts include a root forecast. For example, on validation N128.M4 spent 196,608 edges including 16,461 idle steps and 8,028 entries into the sink. Without caching or reuse it would need 173,655 live predictions. The searches used the cache throughout. The extra on-demand AL and AN passes each used 1,024 edges per map. AL read 32,768 rewards and AN computed 32,768 local gains plus 1,024 predictions. Both matched the corresponding cached scores and choices exactly.

| Panel | Decision Edges Including Extra Passes | Padding | Exact Solver Edges | Collection Seconds | CPU Seconds | Audit Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 3,907,584 | 231,655 | 6,291,456 | 6.024 | 6.003 | 5.765 |
| Validation | 7,815,168 | 441,066 | 12,582,912 | 12.393 | 12.336 | 11.292 |

Collection includes output and compression. A separate shared training run took 1.459 seconds, using 33,554,432 exact label transitions, 2,097,152 feature gains, 65,536 targets, and 4,096 Adam updates. The 68 batches on each map ran in a shuffled order on logical CPU 10 of the shared machine [HW4](../../../../measurements/hardware.md) with niceness 15. The host ran Linux x86-64, glibc 2.44, Rust 1.101.0 with AVX2 and FMA, and Python 3.15.3.

## Reproduce

The first test needs only source and Python 3.11 or newer. The remaining commands rebuild the model and regenerate both eligible panels in a fresh directory, without any archive.

```sh
set -eu
g=crates/bench/compare/compute/parallel/forecast
python3 -BS "$g/test_review.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/forecast-repeat.XXXXXXXX")
python3 -BS "$g/build.py" --work "$w/build" --trainer --lint
"$w/build/train" "$w/model"
python3 -BS "$g/report.py" --build "$w/build" --weights "$w/model/stations.f32" \
  --records "$w/records" --retrained
```

For the original five files use `python3 -BS "$g/report.py" --records "$records"` with the directory containing `records.sha256`. This command needs no network weights. It verifies [source inputs](source.sha256), [record identity](receipt.sha256), exact payoffs, each one-step and Flat action, every K allocation, and all summaries including timings. It also checks the K policy on the first sampled root of every map and budget with an independent decimal solver.

A fresh build reproduced the exact model and [all non-timing observations](observations.sha256), including every tree choice. Both builds use the same Rust algorithms for the conventional trees. During collection, an independent Python calculation reconstructed two cache rows per map, using exact integer products and binary32 rounding in the hidden layer. The Python 3.11 archive check took 16.3 seconds.
