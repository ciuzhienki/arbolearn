# Can Training Replay Choose an Average?

Choosing one of eight parameter averages helped on lake and inventory at both budgets. It beat both a tuned fixed reference and an exchange of choices between neighboring fits. Exchange preserves choice frequencies while breaking the link to the current fit. Its contrast tests that link. Use the fixed reference to measure the gain.

Each row compares 768 new fits to the fixed reference. Changes and corrected Student intervals use mean return across live starts. The last two columns isolate the reset state. Return units differ across tasks.

| Task | Updates | Fixed Reference | Change | Interval | Wins | Losses | Worst | Reset Losses | Reset Worst |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cliff | 768 | Last 7 | +0.005403 | −0.001533 to 0.012340 | 11 | 0 | 0 | 0 | 0 |
| Cliff | 1,536 | Uniform | +0.001103 | −0.001507 to 0.003712 | 2 | 0 | 0 | 0 | 0 |
| Lake | 768 | Last 5 | +0.019032 | 0.016808 to 0.021257 | 541 | 4 | −0.005033 | 22 | −0.031205 |
| Lake | 1,536 | Uniform | +0.007525 | 0.006347 to 0.008702 | 378 | 1 | −0.000628 | 7 | −0.026872 |
| Inventory | 768 | Uniform | +0.038156 | 0.022062 to 0.054249 | 103 | 21 | −0.311153 | 21 | −0.309279 |
| Inventory | 1,536 | Uniform | +0.071489 | 0.052573 to 0.090404 | 187 | 7 | −0.188801 | 7 | −0.187835 |

The split selector incurred no severe loss relative to the fixed reference. Assuming independent, identically distributed pairs, the upper bound per cell is 1.65% for a pair with at least one severe loss. On inventory the improvement over the reference grew with training, but mean return of the selected model fell from 11.1423 to 11.1346. The longer run's reference was weaker.

In short inventory runs, 21 of 124 switches lost return. The worst 39 changes across all 768 fits averaged −0.0905. In the worst case, both halves estimated a gain above 0.13 for exponential averaging with incoming weight 1/2. Actual return fell by 0.311 against uniform averaging on short run 271 in panel A.

## Does Splitting Replay Help?

The split rule [switched less often](../../../../measurements/samples.md) (`frequencies.tsv`) than pooling on both stochastic tasks. On short lake runs it changed models 561 times against 602 for pooling. It lost 0.000523 mean return to pooling, including three serious drops from reset. Matching the switch count on calibration still gave 574 switches in the blind sample and a descriptive advantage of 0.000489 over splitting. The frequency comparison cannot explain the cause. Splitting won no cell. On cliff the two selectors chose identical models throughout.

On short lake run 205 in panel A, the two halves estimated changes of −0.00045 and +0.03397 for the last two checkpoints. Keeping the last five cost 0.03226 actual return.

The tabular planner needs no learner. On the same samples it matched mean return on long cliff runs and exceeded it in the other five cells. It won on 677 short lake fits and tied on the other 91. The neural selector incurred 337 severe losses in this comparison. On short cliff runs only three fits differed. The selector still won 89 short and 38 long inventory runs. These descriptive means carry no intervals. Complete state-action coverage makes planning practical here.

Of [30 comparisons](../../../../measurements/samples.md) (`summary.tsv`), 17 showed gains, one showed harm, and 12 were inconclusive. Counting repeated fixed references once per cell leaves 13 gains, one loss, and ten unresolved comparisons. All 30 cleared the risk ceiling. Choosing per fit met the [criteria for further study](../../../../measurements/samples.md) (`gates.tsv`) in four cells across two tasks and both budgets. These seeds test training variation on known tasks with unchanged rewards. Keep the defaults. Pooled selection against a tuned fixed reference remains an untested hypothesis. Compare them on incomplete histories and new states.

## What Was Tested

The [protocol](protocol.md) and [extra controls](checks.md) use one Huber trajectory with nine checkpoints per horizon. Odd and even sweeps of training transitions separately estimate each policy's advantage over a tuned fixed reference. A switch requires improvement on both halves. Both halves contributed to training. Reusing them can bias selection.

On the preceding [calibration fits](../guard/README.md), selection changed mean return relative to the tuned reference on 6 and 0 pairs for cliff, 89 and 66 for lake, and 28 and 40 for inventory. The counts use 96 pairs per cell, shorter budget first. A change by either member counts. Five cells qualified. All six continued. The [screen](../../../../measurements/samples.md) (`screen.tsv`) also fixes a pooled gain threshold for each cell. Calibration matched the split rule's switch count exactly. The thresholds use no blind outcomes.

Each comparison uses 384 adjacent pairs. Positive changes favor splitting. The correction counts all five controls even when their choices coincide. The short cliff bootstrap excluded zero against the fixed reference. Its Student interval included zero. The two panels and both interval procedures must agree on the direction. Bonferroni correction for mean differences uses 0.05 divided by 60 per tail. The bootstrap endpoints are 167th from each end of 200,000 draws. Both procedures approximate uncertainty. Rare losses absent from the sample can evade both.

Risk uses a separate correction. A drop exceeding 1 on cliff or inventory or 0.05 on lake triggers the severe event on either the live mean or the reset return. Either partner can mark a pair. At most seven affected pairs clear the 5% ceiling using the exact upper limit with tail 0.05 divided by 30. The worst 5% average covers 39 individual changes. The switch matching and tabular comparisons in the [metric matrix](../../../../measurements/samples.md) (`metrics.tsv`) are descriptive.

## Cost

The preceding [calibration](../../../../measurements/samples.md) (`../guard/ledger.tsv`) used 53.56 elapsed seconds and 149.52 worker CPU seconds on 576 shared fits and 72,843,264 training rows. Both fixed references share those fits across budgets. The screen reused their predictions and regenerated replay without retraining. Reconstruction and scoring took another 11.22 elapsed seconds and 9.73 worker CPU seconds. The [panel totals](../../../../measurements/samples.md) (`panels.tsv`) count both prefixes once. They exclude compilation and verification. The two blind panels took 254.91 elapsed seconds and 682.43 worker CPU seconds for 2,304 new fits on 291,373,056 training rows. They used 34,560 shared exports, 331,776 accumulator updates, and 36,864 dense forecast batches.

The host used the shared machine [HW4](../../../../measurements/hardware.md) with AVX2 and FMA, Rust 1.101.0, and Python 3.15.3. The release build enabled `cpu-fast` and `mlp-plan`. The [component times](../../../../measurements/samples.md) (`timing.tsv`) use microseconds per fit. Training, table construction, and shared exports accumulate from step one. Use the long horizon for their combined total. Each horizon has nine exports on its own and three coincide. The other components apply to one horizon. The table clock covers allocation and inserts. It excludes the separate completeness assertion, which contributes to total worker time. CPU seconds sum across workers. Peak child RSS in KiB can include the parent footprint and gives only an upper bound for one worker.

A fixed mean needs one accumulator and no probes. Each replay selector maintains eight accumulators and makes eight dense state-batch forecasts at the chosen horizon. The matched experiment charges for all eight averages and both replay estimates, including in the fixed comparisons. Exchange also requires a trained peer. The simultaneous run retains both sets of accumulators. Reported capacities exclude transient snapshots, greedy actions, network workspaces, and optimizer storage. Deploying one chosen f32 model costs a single forward pass per new state. At one horizon, the eight accumulators and replay together occupy 459,416 bytes on cliff, 180,248 on lake, and 172,960 on inventory. The corresponding deployed models occupy 26,940, 10,684, and 9,672 bytes. Tabular planning requires replay and one action per live state.

Across both new panels, training took 530.84 summed elapsed seconds, table construction 6.65, and tabular planning 2.19. Split and pooled scoring added 1.35 and 1.09 respectively. Component clocks sum to 545.20 elapsed seconds across workers. They exclude startup, replay generation, and serialization. Summed elapsed time and CPU time use different clocks, so their difference cannot measure overhead.

## Reproduce

Run synthetic tests offline without records.

```sh
python3 -BS crates/bench/compare/compute/stream/choice/test_review.py
```

Archive review needs both choice and guard data. It checks the [fingerprints](records.sha256), fixed choices, screening decision, menus, physical actions, count inclusion, parameter projections, and both return calculations. The short check recreates stochastic draws for six fixed seeds per panel. The command below covers all draws. For deterministic cliff it checks all transitions against their only possible outcome. The verifier checks physical action numbers against the seed even when menus are shuffled. It reproduces the order of floating-point operations in sampled inventory rewards. At stock 3, order 4, and demand 3, computing in integer cents would hide a residual of about −4.44 × 10⁻¹⁶.

```sh
set -euo pipefail
d=crates/bench/compare/compute/stream
c="$d/choice"
python3 -BS "$c/review.py" --records "$d/records/choice" --every-draw | diff -u "$c/summary.tsv" -
```

To retrain, start in the repository with the Cargo dependency cache for `crates/burn/Cargo.lock`. The following commands need no experimental records. The source export restores the measured descriptions in a private copy.

```sh
set -euo pipefail
d=bench/compare/compute/stream
g="$d/guard"
c="$d/choice"
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/choice.XXXXXXXX")
export CARGO_TARGET_DIR="$PWD/crates/burn/target" CARGO_INCREMENTAL=0
python3 -BS scripts/measurements.py sources --output "$out/source"
cd "$out/source"
python3 -BS "$g/prepare.py" "$out/guard"
for panel in development validation; do
  python3 -BS "$g/train.py" "$out/guard/worker" "$out/records/guard" "$panel" --jobs 3
done
python3 -BS "$c/prepare.py" "$out/build"
"$out/build/worker" stream::choice:: --test-threads=1
r="$out/records/choice"
for panel in development validation; do
  python3 -BS "$c/train.py" "$out/build/worker" "$r" "$panel" --retrained
done
python3 -BS "$c/review.py" --records "$r" --collect "$out/build/worker" --jobs 3 --retrained
python3 -BS "$c/review.py" --records "$r" --every-draw --retrained --write "$out/report" | diff -u "$c/summary.tsv" -
```

The [seed commitment](commitment.sha256), [collector](collector.sha256), and [analysis](analysis.sha256) document the local freeze without external proof of timing. Following independent review, the collection entry point rechecks the exact screen and worker identity before opening either panel. Fresh training permits different binary and record hashes. It still requires identical calibration thresholds down to the last bit. Numerical variation on other toolchains can stop the reproduction.
