# Deploying One Model Under Changed Dynamics

**Keep the current default.** Neither the uniform average (U) nor the exponential average with incoming weight 1/4 (EMA) met the [deployment criteria](protocol.md#paired-screen). Both improved some mean returns. Across eight settings each, neither method held the upper limit on severe losses below 5% against the final model or the tuned single checkpoint.

The [two panels](../../../../measurements/samples.md) (`panels.tsv`) covered 512 new training histories per task. Each fit trained on the original lake or inventory process with one action sampled per state at each update. The deployment law changed after training. All seven methods used the same observations. We evaluated a single model or table under the original law and under two changes. No new deployment label entered model selection.

## Why the Direction Matters

The selected [paired differences](../../../../measurements/samples.md) (`summary.tsv`) below compare each proposed average with the final Huber model. Positive values favor averaging. Each row includes all 512 fits. The intervals cover a family of 240 estimates, including reset and interaction differences. They use a Student approximation and can be sensitive to extreme losses. Severe losses exceed 0.05 on the lake or 1 on inventory. At most ten events in 512 fit the registered risk limit.

| Task and Change | Updates | Average | Return Difference | Simultaneous Interval | Severe Losses |
| --- | ---: | --- | ---: | ---: | ---: |
| Lake, higher control probability | 1,536 | EMA | +0.01265 | +0.00162 to +0.02369 | 59 |
| Lake, lower control probability | 1,536 | EMA | +0.00936 | +0.00282 to +0.01589 | 27 |
| Inventory, higher demand | 768 | U | −1.534 | −2.638 to −0.430 | 91 |
| Inventory, higher demand | 768 | EMA | −1.079 | −2.067 to −0.090 | 71 |
| Inventory, lower demand | 1,536 | EMA | +0.589 | +0.099 to +1.078 | 84 |

The [optimal actions](../../../../measurements/samples.md) (`shifts.tsv`) changed at seven of eleven lake states when the intended direction became more likely. After 1,536 updates EMA gained 0.01095 on the original law and 0.01265 with higher control probability. The extra gain from the change was only 0.00171, with an interval from −0.00640 to +0.00982. The evidence supports an advantage on that law. It leaves the effect of the shift uncertain.

Higher demand changed the optimal action at three of thirteen inventory states. Under lower demand all original optimal actions remained optimal. After 1,536 updates EMA lost 0.079 to Final on the old law and gained 0.589 under lower demand. The paired difference between those effects was +0.667, with an interval from +0.093 to +1.241. Even here the upper limit on severe losses reached 22.25%. The empirical planner outscored EMA by 0.410 on average.

All [80 comparisons](../../../../measurements/samples.md) (`summary.tsv`) missed at least one [requirement](../../../../measurements/samples.md) (`gates.tsv`). On the lake EMA and the previously selected fixed average used the same weights. At 768 updates the tuned single read also matched Final on the lake. On inventory at 1,536 updates Single and Final coincided. Those repeated controls count once per specified comparison and supply no independent replication. The [calibration](../../../../measurements/samples.md) (`single.tsv`) used the earlier development and validation histories.

## A Large Loss Despite Better Action Ranking

At 768 inventory updates under higher demand, EMA improved [pair concordance](../../../../measurements/samples.md) (`metrics.tsv`) from 0.7058 to 0.7090 and reduced mean optimal action regret from 0.2531 to 0.2509. Mean return still fell by 1.079. Ranking averages give every eligible pair equal weight. Repeated visits can give one decision much greater importance to return.

The [largest inventory loss to Final](../../../../measurements/samples.md) (`case.tsv`) illustrates this difference. After 1,536 updates in panel A, offset 117, U ordered nothing at zero stock. The training history contained one example of that action and three of ordering three units. With no order, zero stock persists regardless of demand. U returned −9.732 under higher demand and Final returned +18.132. The policies disagreed at stock levels zero, one, and nine. Changing just the action at zero to the final model's order of three raised U to +14.728. This retrospective substitution uses an outcome selected after scoring. It diagnoses one failure and gives no prospective estimate of an intervention.

## What Was Measured?

We used the original [support learner](../../stream/support/worker.rs) on a private CPU kernel with four workers, [HW3](../../../../measurements/hardware.md), x86-64, and glibc 2.39. The two [panels](../../../../measurements/samples.md) (`panels.tsv`) took 40.49 seconds combined. Worker CPU time totaled 140.68 seconds and the controller used 15.34 CPU seconds. The clocks exclude setup of the remote session, a separate compatibility run, and the later analysis. The [cost table](../../../../measurements/samples.md) (`costs.tsv`) sums component times across 512 fits per task. The two training prefixes overlap. Use the 1,536-update training column alone for the total training time. The two horizons have 15 distinct reads between them. Each average uses nine. All eight averages run together in the measured worker. Their timing cannot isolate the cost of adding just one.

One running average needs 2,671 double precision parameters on the lake or 2,418 on inventory. These occupy 21,368 or 19,344 bytes, plus counters, temporary exports, and the shared action counts. The final single precision parameters occupy 10,684 or 9,672 bytes. Planning uses the same observations and a table. Neither the training time nor the storage of this comparison measures end-to-end deployment latency.

The [current manifest](collector.sha256) binds the [protocol](protocol.md), [seeds](../../../../measurements/samples.md) (`seeds.tsv`), [single reads](../../../../measurements/samples.md) (`single.tsv`), [collector](panels.py), and prior inputs. The [original files](records.sha256) include the registered protocol and its original manifest. The published protocol has minor editorial changes. The reader checks both versions against their own hashes and requires the other inputs to be identical. These local digests have no external timestamp. The executable came from the earlier support experiment. The collector records SHA-256 digests for the original build and for a copy stripped of symbols and local build paths. The first old development seed reproduced the entire archived pair byte for byte after removal of timings on both CPUs. The kernel received the stripped program and the collection procedure. The original measurement files stayed local.

## Reproduce

Run the ordinary checks with Python 3.11 or newer from the repository root. They need no external packages or measurements.

```sh
study=crates/bench/compare/compute/history/deploy
python3 -BS "$study/test_deploy.py"
```

For the full check, point `records` at the directory containing the [five archived files](records.sha256). The [reader](review.py) reconstructs all training draws, menus, masks, parameter projections, and empirical plans before scoring both panels. Supply `--support` with the [old records](../../stream/support/records.sha256) to reproduce the calibration as well. The stored measurements contain action scores and projections. Verifying the training trajectory itself requires retraining.

```sh
python3 -BS "$study/review.py" --records "$records"
python3 -BS "$study/review.py" --records "$records" --support "$support"
```

For new training use Linux with the [measured CPU sources](../../stream/support/rust.sha256) and a populated Cargo dependency cache. Build in a separate directory. Use the original support sources if the working tree has since changed. A different toolchain or arithmetic path can change a policy. The collector requires an exact match on the old development witness before starting.

```sh
out=$(mktemp -d)
export CARGO_TARGET_DIR="$out/target"
python3 -BS crates/bench/compare/compute/stream/support/prepare.py "$out/build"
python3 -BS "$study/panels.py" "$out/build/worker" "$out/records" --jobs 4
python3 -BS "$study/review.py" --records "$out/records" --retrained --write "$out/tables"
```
