# Choosing an Average with Gaps in Action Coverage

Repeated selects an average from biased training data and requires two observations for each changed action. It improved return over a tuned fixed average and met the severe loss limit at both budgets on both tasks. It fell short against other controls. Direct planning from the same observations achieved higher mean return than both selectors in every setting. Keep these selectors experimental.

Each row compares a selector to the tuned fixed average on 1,024 fresh fits. Change and the corrected Student interval use discounted return averaged over live starts. Losses count fits with lower mean return. Severe events also consider the reset state. Upper risk bounds apply to pairs.

| Task | Updates | Selector | Change | Interval | Losses | Severe Fits | Severe Pairs | Upper Risk |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Lake | 768 | Pooled | +0.00396 | 0.00190 to 0.00603 | 220 | 22 | 21 | 7.50% |
| Lake | 768 | Repeated | +0.00201 | 0.00079 to 0.00324 | 101 | 8 | 8 | 4.04% |
| Lake | 1,536 | Pooled | +0.00588 | 0.00367 to 0.00809 | 242 | 12 | 12 | 5.16% |
| Lake | 1,536 | Repeated | +0.00438 | 0.00249 to 0.00628 | 187 | 10 | 10 | 4.61% |
| Inventory | 768 | Pooled | +0.59659 | 0.36948 to 0.82369 | 111 | 21 | 21 | 7.50% |
| Inventory | 768 | Repeated | +0.20332 | 0.08245 to 0.32419 | 35 | 6 | 6 | 3.45% |
| Inventory | 1,536 | Pooled | +0.95274 | 0.66084 to 1.24463 | 126 | 25 | 23 | 8.01% |
| Inventory | 1,536 | Repeated | +0.59469 | 0.37113 to 0.81824 | 81 | 12 | 11 | 4.89% |

The [decision criteria](../../../../measurements/samples.md) (`gates.tsv`) yielded 30 gains, 11 harms, and three unresolved comparisons. Five comparisons met both the return and risk requirements. Four appear above. The fifth reuses the short lake reference, where the wider tuning grid chose the same policy. The two budgets share histories.

Both selectors improved mean return over their own exchanges and over uniform averaging in all settings. All 16 comparisons fell short of the risk requirement. On long inventory runs Repeated gained only 0.077 against the wider grid. Its interval spanned −0.384 to 0.537 and 171 pairs suffered a severe loss. Repeated lost return against Pooled in three settings. The long lake comparison remained unresolved. Testing whether Repeated reduces risk or preserves the gains from Pooled would require separate comparisons.

## Where Selection Falls Short

In the [policy matrix](../../../../measurements/samples.md) (`metrics.tsv`), even picking the best of eight masked averages for each fit using true returns would have averaged only 5.550 on long inventory runs. The planner averaged 8.080. The same ordering held on short inventory and long lake runs. On short lake runs the best candidate averaged 0.1502 against 0.1450 for the planner. These descriptive comparisons point to limits in the available candidates. The planner can choose any action meeting its minimum count in each state. The diagnostic choice `best8` requires true returns. Planning could incur large losses. On short inventory runs Pooled beat it in 446 of 1,024 fits. The planner suffered 331 severe losses against the fixed average.

Ranking agreement and gap errors use all legal actions. Regret and optimal hits use deployed actions. On short inventory runs the unrestricted fixed model chose an optimal action in 59.2% of states and averaged 3.212. Restricting it to observed actions lowered hits to 53.9% and raised return to 4.076.

[Coverage](../../../../measurements/samples.md) (`coverage.tsv`) improved with training. On inventory the share of live states with no observed optimal action fell from 18.7% to 5.5%. Repeated admitted 69% and 82% of the alternatives. The denominator of `eligible_share` is seven other candidates across 1,024 fits. The `blocked` count tracks fits where Repeated excluded the index selected by Pooled. Its [switch rate](../../../../measurements/samples.md) (`choices.tsv`) rose from 17% to 39%. The count rule could still accept a bad switch. On long inventory run 278 of panel A, it replaced the exponential average with the last two reads. The three new actions had five, two, and two observations. Replay estimated a gain of 1.773. Actual return fell by 3.777 across live starts and 3.509 from reset.

On short lake runs, six of the eight severe losses for Repeated against fixed appeared only at reset. Run 388 of panel A lost 0.022 across live starts and 0.134 from reset. The 52 worst changes in mean return averaged −0.0242, reported as `bottom5`.

Applying the recipient's count rule to a transferred Repeated index would reject 152 and 170 exchanges on lake and 64 and 67 on inventory. Falling back to fixed in these cases raised exchange return by 0.00038 and 0.00014 on lake, 0.0674 and 0.0206 on inventory. Repeated still led on average. These comparisons only describe the role of eligibility.

## What Each Method Sees

The [protocol](protocol.md) changes the logger from [full coverage](../choice/README.md). At every training update it samples exactly one action at each live state. It draws uniformly with probability 1/128. Otherwise it takes a preferred action drawn once per fit independently of menu order. The learner backs up over the full legal menu. Both selectors deploy greedy models restricted to observed actions.

Each selector uses all training samples to score eight running parameter averages. Pooled compares the estimated return of each to the tuned reference. Repeated discards a candidate whenever a changed action or the action it would replace has only one sample. Both rules maximize estimated gain over eligible candidates. They keep the reference for gains up to `1e-10`. There is no matching uniform logger. Only seeds change across panels. Only the evaluator uses the true transition model to score decisions. Tests use the same tasks, states, dynamics, and rewards. They cannot isolate missing coverage from sample imbalance or training length.

The [calibration choices](../../../../measurements/samples.md) (`selection.tsv`) use 96 development and 96 validation fits for each task. The fixed reference has the same deployment mask as the selectors. The grid tunes both the mask and the model. The planner tunes its mask separately. Model names beginning with `ema` give the reciprocal of the incoming weight. Names beginning with `swa` give the number of last reads. `read8` denotes the eighth of nine single checkpoints. The number after a slash specifies the minimum action count. Zero allows unseen actions. Both selectors also face uniform averaging, exchange, and a tuned tabular planner. Exchange transfers only the index of an average within a pair. The recipient uses its own parameters and mask. The `modal` baseline chooses the most frequent action at each state with ties in menu order.

The [44 comparisons](../../../../measurements/samples.md) (`summary.tsv`) allow 0.05/88 per tail on return and a separate 0.05/44 per upper risk limit. Gains require both panels to improve and both corrected lower bounds to clear zero. The combined analysis samples 512 independent adjacent pairs with replacement. The percentile bootstrap uses the 113th sorted draw from each end of 200,000. Both it and the Student interval are approximate. All conclusions condition on one calibration.

A drop exceeding 0.05 on lake or 1 on inventory is severe on either the uniform live mean or the reset return. A pair counts once if either measure exceeds the loss threshold in either fit. Individual differences within `1e-10` of zero count as ties. The severe thresholds use strict comparisons without a tolerance band. An exact upper bound below 5% allows at most 11 affected pairs. If the true pair risk is 1%, 2%, or 3%, the chances of passing this risk check alone are 99.4%, 67.0%, and 15.8%. Failure to clear a limit need not establish excess risk.

## Cost

The [panel totals](../../../../measurements/samples.md) (`panels.tsv`) charge the development and validation phases for 34,176 and 7,296 distinct policy scores respectively. The validation count includes shared finalists just once. Calibration scoring time includes independent seed replay and decision checks. Collection time includes worker startup and compression. It excludes compilation, repeated admission checks, and archive review.

Blind collection used 2,048 fits and 37,748,736 sampled transitions. The 30,720 shared exports fed 294,912 accumulator calls across both horizons. The worker made 63,488 dense evaluation passes, including 32,768 for parameter averages, and ran 16,384 tabular plans. No method received extra simulator calls.

Runs used Linux on [HW4](../../../../measurements/hardware.md) with Rust 1.101.0 and Python 3.15.3. The release build enabled `cpu-fast` and `mlp-plan`. Two workers ran with one thread each. Calibration took 30.64 seconds to collect and 70.56 seconds to score. Blind collection took 184.74 seconds, using 208.27 worker CPU seconds and 15.99 controller CPU seconds. Workers ran lake first on a shared host. This order and startup costs limit timing comparisons across tasks.

The [phase measurements](../../../../measurements/samples.md) (`timing.tsv`) use microseconds per fit. Both prefixes include the same setup for all 1,536 updates. The simulator also computes optimal state values during setup. They never enter the sampled Double DQN labels or the selectors. Training, table updates, exports, and direct reads are cumulative. The long prefix therefore counts all 15 distinct read dates. A standalone horizon uses nine. Only the export clock also records the standalone subset. Accumulator updates, mean forecasts, action masks, selection, and each planning threshold apply to the named horizon. The mean forecast timer includes copying weights, starting a fresh plan execution, and probing all states. This took 149 to 212 microseconds for eight forecasts, averaging the two blind panels within each setting. The worker does not time restoration alone. Timers sum elapsed time across workers. They cannot partition CPU time.

A standalone fixed average needs one accumulator, action counts for its mask, and no selection forecasts. A selector also needs the empirical table. It uses eight accumulators, eight dense forecasts, and 256 Bellman backups per candidate. Both selectors share this work. Each deployed neural policy makes one call per state. A single read can stop training at that checkpoint. The experiment retains both horizons and charges all methods for shared work. Exchange needs another fit. A deployed tabular policy needs one action per live state and no training.

The eight running means held 172,096 bytes on lake and 155,904 on inventory per horizon. Deployed model weights took 10,684 and 9,672 bytes respectively. The count buffers took 584 and 556 bytes. The largest empirical table held 7,520 bytes. Transition insertion and count updates share a clock. It cannot isolate count maintenance for a fixed mask. Parameter payloads exclude masks, transient copies, and optimizer state. The accumulator and table sizes include vector capacities. Linux `stage_child_peak_kib` is a cumulative high water mark for any one child of the calibration or blind driver up to that point. It can include the inherited parent footprint and an earlier panel. Never add it across panels or workers.

## Reproduce

Run synthetic tests without a compiler or archive.

```sh
d=crates/bench/compare/compute/stream/support
python3 -BS "$d/test_collect.py"
python3 -BS "$d/test_review.py"
python3 -BS "$d/checks/test_protocol.py"
```

Restore the [eight files](records.sha256) into `records` under this directory. The Python review redraws every menu, behavior choice, and transition. It checks each average through two parameter projections, decodes the recorded model outputs, recovers actions by physical index, and recomputes planning and returns. A separate check agreed on mean and worst changes, wins, losses, and severe counts for all 44 comparisons. The nearest observed difference was over 0.0000036 from a severe cutoff. Retraining is separate.

```sh
set -euo pipefail
d=crates/bench/compare/compute/stream/support
python3 -BS "$d/review.py" --records "$d/records" | diff -u "$d/summary.tsv" -
```

For fresh runs start at the repository root with a Cargo cache matching `crates/burn/Cargo.lock`. No previous measurements are needed. Use a complete checkout matching the [Rust input checksums](rust.sha256). The checksums cover local compiler inputs, staging scripts, and the lockfile. Cargo also checks that declared example files exist, including examples in the validation crate.

```sh
set -euo pipefail
d=crates/bench/compare/compute/stream/support
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/support.XXXXXXXX")
export CARGO_TARGET_DIR="$PWD/crates/burn/target"
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
python3 -BS "$d/prepare.py" "$out/build"
runner="$out/build/worker"
"$runner" stream::biased:: --test-threads=1
python3 -BS "$d/run.py" "$runner" "$out/records" calibration --jobs 2 | diff -u "$d/selection.tsv" -
python3 -BS "$d/run.py" "$runner" "$out/records" blind --jobs 2 --retrained
python3 -BS "$d/review.py" --records "$out/records" --retrained --write "$out/report" | diff -u "$d/summary.tsv" -
for table in gates metrics choices coverage; do
  diff -u "$d/$table.tsv" "$out/report/$table.tsv"
done
```

The [seed commitment](commitment.sha256), [source checksums](source.sha256), and [analysis checksums](analysis.sha256) document a local freeze. They provide no external proof of timing. The retraining flag allows new record and executable hashes. Writing tables alone provides no agreement check. Compare all non-timing tables as above. It still requires the registered inputs and identical validation summary. Other toolchains may produce different results.

An isolated copy of 894 local input files rebuilt the worker offline from the cached dependencies. Copying and checking 7,632,291 source bytes took 1.11 seconds. The build took 193 seconds including the wait for the shared build lock. The executable hash changed. Calibration with one worker and blind collection with two reproduced all four compressed histories and all six tables without timing data byte for byte. Repeating six seeds per panel in reverse order in separate processes reproduced all 48 task histories.
