# Observed Successor Actions in Double DQN

Keep all legal successor actions as the reference for these two neural training rules. After tuning each network's averaging rule, restricting the target to observed actions gave lower sample mean return in 11 of 12 settings. Four comparisons met the harm criterion and eight remained unresolved. The settings share histories and calibration choices. No comparison met the severe loss limit. These two tasks support no change to deployment or library defaults.

Each row compares two calibrated fixed averages on 1,024 paired fits. All uses the full successor menu in training. Prefix uses actions observed through the latest batch. Both deploy only observed actions. Steady uses steady exploration. Transfer applies the same recipes to delayed exploration. Local uses separate tuning for that schedule. Transfer and Local reuse the same delayed test fits. At 1,536 updates on lake they even deploy identical Prefix policies with `ema4/1`, while the All recipe changes.

Change and the corrected Student interval use Prefix minus All in discounted return averaged across live starts. Losses count decreases in that mean. Severe counts also include losses at reset. Best Change compares the two ceilings from choosing the best average for each fit with the help of true returns.

| Calibration and Test | Task | Updates | All | Prefix | Change | Interval | Losses | Severe | Best Change |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Steady | Lake | 768 | 0.13590 | 0.13418 | −0.00172 | −0.00523 to 0.00179 | 482 | 73 | −0.00109 |
| Steady | Lake | 1,536 | 0.14524 | 0.14453 | −0.00071 | −0.00348 to 0.00205 | 456 | 54 | −0.00138 |
| Steady | Inventory | 768 | 4.274 | 4.300 | +0.026 | −0.390 to 0.441 | 347 | 169 | +0.214 |
| Steady | Inventory | 1,536 | 4.738 | 4.578 | −0.160 | −0.589 to 0.270 | 358 | 163 | −0.154 |
| Transfer | Lake | 768 | 0.13351 | 0.13280 | −0.00071 | −0.00477 to 0.00336 | 495 | 82 | −0.00383 |
| Transfer | Lake | 1,536 | 0.14404 | 0.14146 | −0.00258 | −0.00558 to 0.00042 | 523 | 73 | −0.00334 |
| Transfer | Inventory | 768 | 4.322 | 3.634 | −0.688 | −1.219 to −0.157 | 522 | 332 | +0.475 |
| Transfer | Inventory | 1,536 | 4.395 | 3.508 | −0.888 | −1.429 to −0.346 | 465 | 270 | −0.341 |
| Local | Lake | 768 | 0.13673 | 0.13181 | −0.00492 | −0.00892 to −0.00092 | 556 | 106 | −0.00383 |
| Local | Lake | 1,536 | 0.14293 | 0.14146 | −0.00147 | −0.00475 to 0.00181 | 498 | 74 | −0.00334 |
| Local | Inventory | 768 | 4.229 | 3.842 | −0.388 | −0.890 to 0.115 | 435 | 255 | +0.475 |
| Local | Inventory | 1,536 | 4.427 | 3.546 | −0.881 | −1.451 to −0.311 | 477 | 283 | −0.341 |

## Where the Training Rule Falls Short

The [decision criteria](../../../../measurements/samples.md) (`gates.tsv`) found four gains, 65 harms, and 39 unresolved comparisons. Even the smallest severe count was 54, well above the 29 permitted by the risk limit. There were 86 distinct combinations of test data, task, budget, and recipes. All 108 comparisons count toward the correction. The four gains comprise two ceiling comparisons on the same short Late panels, each repeated for both calibrations.

On short Late inventory runs, Prefix raised the ceiling by 0.475 but suffered 206 severe losses against the All ceiling. The Prefix ceiling still fell 0.967 short of planning on average. A higher ceiling can reflect more spread among candidates. Prefix Fixed lost 0.688 with transferred recipes and 0.388 after local tuning. On short Late lake runs, the Prefix ceiling exceeded planning by 0.00631, with 123 severe losses. Neither result offers a way to choose an average without access to test outcomes.

Prefix removed 24% to 61% of successor action projections across the eight training conditions. At the nine checkpoint dates its unrestricted greedy action was more likely to have no observations in all eight conditions. On short Late lake runs this happened in 46.4% of checks against 34.5% for All. The deployment mask still prevents these actions for Fixed. Huber loss averaged over all updates fell on lake and rose on inventory. The `last` columns report only the final update. On short Late inventory runs Prefix had a higher average loss than All (0.744 against 0.619) yet a lower final loss (0.618 against 0.628). The archive has no loss curve between reads. The two training rules use different targets, so loss alone cannot rank the policies.

The learner comparison found no gains when sharing the All averaging rule or when tuning both grids. On long Steady lake runs both recipes used the same exponential average. For fit 79 of panel B, Prefix lowered Huber loss from 0.001348 to 0.001072 and lost 0.194 in mean return. The reset return did not change. Of 54 severe losses in that setting, 28 crossed the threshold only at reset.

On short Late inventory runs both local recipes used the same exponential average. Prefix improved optimal action hits from 55.6% to 56.6%. The worst 52 return changes averaged −13.51. On fit 53 of panel Late B, it changed four actions, two to choices observed only once. It lost 18.32 on average and 24.02 from reset.

Direct empirical planning had higher mean return than All Fixed, Prefix Fixed, and Prefix Grid in every setting. On short Late inventory runs with local tuning it suffered [337 severe losses](../../../../measurements/samples.md) (`metrics.tsv`) against All Fixed. In the reverse direction [All Fixed suffered 530](../../../../measurements/samples.md) (`summary.tsv`) against planning on the same 1,024 fits. One fit can count in both directions if the mean and reset results disagree. The severe loss limit measures the chance of a large paired setback. It gives no estimate of a net change in the underlying failure rate. For small systems with known states and actions, retain planning as a strong control and inspect the losses before deployment.

## What the Comparison Measures

All lets the online network choose any legal successor action. Prefix allows actions observed at that successor through the current batch. Both variants use the target network for evaluation. Every batch includes one sample from each live state. Prefix changes the number of candidates and their support together. This study cannot isolate either effect.

Steady explores uniformly with probability 1/128. Otherwise the logger uses a preferred action sampled once per state and fit. Late explores only in the second half of each 768-update block with probability 1/64. Both loggers expect six exploration draws per state per block. Counts can differ. A uniform draw can also return the preferred action.

[Calibration](../../../../measurements/samples.md) (`selection.tsv`) uses 96 development and 96 validation fits per task and logger. Steady determines the transfer recipes before any Late training. Local tuning uses separate Late calibration histories. Both Late evaluations share test fits. Both budgets read the same training paths. The loggers have independent seeds. The tests change behavior and seeds on two known tasks. There are no new states or dynamics. Calibration needs a simulator that can score decisions accurately.

The [controls](protocol.md) separate training from model selection. Matched applies the All recipe to Prefix. Fixed tunes one of eight averages per variant. Both require an observed action at deployment. Grid also tunes the count threshold and includes nine single checkpoints. In a recipe the suffix after a slash gives the minimum count. Zero permits unseen actions. The number in an `ema` name gives the reciprocal of its incoming weight. The number in an `swa` name gives its window length. Best uses true returns on each test fit to choose among the eight averages at count one. This ceiling excludes single reads and other masks. Deployment cannot use it.

The [policy matrix](../../../../measurements/samples.md) (`metrics.tsv`) compares each policy to All Fixed. Ranking and gap errors use all legal actions. Regret and hits use deployed actions. The [exposure table](../../../../measurements/samples.md) (`exposure.tsv`) counts every target with a live successor. [Both networks](../../../../../burn/bench/q_control/plan/cpu.rs) project each listed action, so double the slot count to get the number of projections. The `removed` column is the fraction of All slots omitted by Prefix. For each budget the unseen counts test the unrestricted greedy choice at every live state after each of nine reads. These checks sample outputs. They cannot measure every choice used in training.

The [paired summaries](../../../../measurements/samples.md) (`summary.tsv`) subtract the right policy from the left. Each cell uses two panels of 512 independent fit pairs. A severe loss means a decrease greater than 0.05 on lake or 1 on inventory in either mean or reset return. Count each pair once. The `bottom5` column averages the 52 worst changes in mean return. Both approximate return intervals use 0.05/216 per tail across 108 comparisons. Gains require a positive standard error, positive lower limits for both intervals, and positive means on both panels. A separate binomial upper limit uses 0.05/108 per comparison. A pass requires a gain and an upper risk limit below 5%. This tests superiority subject to a risk ceiling. It cannot establish a reduction in risk. Uncertainty conditions on one calibration per logger.

## Cost

Two workers ran one thread each on a shared Linux x86-64 host with [HW4](../../../../measurements/hardware.md), Rust 1.101.0, and Python 3.15.3. [Calibration](../../../../measurements/samples.md) (`panels.tsv`) used 1,536 fits and 160,032 policy scores. It took 266 seconds for collection and 557 for scoring with replay. Development charged 174 distinct scores per horizon and paired fit. Validation charged each finalist once, including candidates on two lists. The blind panels used 8,192 fits and took 1,080 seconds to collect, with 895 CPU seconds in the workers and 60 in the driver. Collection includes worker startup, the input check, and compression. Build time, replay before admission, and final archive review are separate.

Blind collection drew 75,497,472 shared observations. The worker regenerated them for the other training variant. Thus `training_rows` counts 150,994,944 simulator draws and the same number of optimizer rows. The order of the two fits alternated by seed. The empirical planner used one of the two identical sample histories.

The [component clocks](../../../../measurements/samples.md) (`timing.tsv`) report elapsed microseconds per fit. Averaged over all four blind panels at 1,536 updates, training took 334 ms for All and 330 ms for Prefix on lake. On inventory it averaged 106 and 98 ms. Building the empirical table and planning with minimum count one averaged 1.30 and 1.43 ms on lake and inventory. These clocks start after acquisition. Lake always ran first. Host load varied. The Steady panels took 354 and 366 seconds to collect against 186 and 175 for Late. Worker CPU time varied much less, from 211 to 232 seconds per panel. Fewer projected actions cannot establish a proportional speedup or separate the effects of contention and exploration timing. Full setup includes sampling, simulator initialization, and input checks over both horizons. Both rows show the same total. The simulator computes unused optimal values that never enter the labels.

Two horizons share 15 checkpoints per fit. A single horizon needs nine. The `solo` clocks cover exports or predictions on those nine dates. Grid also evaluates eight averages. The blind panels used 122,880 checkpoint forecasts, 131,072 average forecasts, and 32,768 plans. A fixed average can keep one accumulator and skip other forecasts. A single checkpoint can stop training early. The final mask still needs counts through the horizon. Table updates include count maintenance. Planning includes building the mask. Neither count maintenance nor one accumulator has a separate clock.

A deployed lake model needs 10,684 bytes for parameters and 584 for counts. Inventory needs 9,672 and 556. The eight accumulators for one budget took 172,096 and 155,904 bytes. The largest empirical tables took 5,336 and 7,456 bytes. Deployment needs one action per live state for a table policy. These sizes exclude scratch and optimizer state. The Linux high water mark reached 76,428 KiB for an individual child. This cumulative maximum for each driver can include the inherited parent footprint and earlier panels. Do not add it across workers or panels.

[Latency](../../../../measurements/samples.md) (`latency.tsv`) uses synthetic inputs and an initialized model with all actions observed. Each method warmed up for 512 calls before 16 alternating blocks of 4,096 calls each. The median block took 1.93 µs per resident model decision on lake and 1.75 µs on inventory. A lookup took about 2.7 nanoseconds at the median with a high of 489 nanoseconds on lake. These timings exclude loading, training, and simulator time. They cannot predict speed on another host.

## Reproduce

Run both synthetic suites from the repository root without a compiler or archive.

```sh
d=crates/bench/compare/compute/stream/menu
python3 -BS "$d/test_menu.py"
python3 -BS "$d/test_review.py"
```

Restore the [16 files](records.sha256) into `records` under this directory. The Python evaluator redraws every sample, checks the digest of both actual successor menus and common transitions, verifies projections of the eight averages, and recomputes planning, calibration, and deployed scores. It uses recorded prediction bits. Reproducing the network itself requires training.

```sh
set -euo pipefail
d=crates/bench/compare/compute/stream/menu
python3 -BS "$d/review.py" --records "$d/records" | diff -u "$d/summary.tsv" -
```

If available, `rustc` builds the small [summation routine](draws/ordered.rs). Python supplies all draw indices on either path. Use the first command below to check both paths on development and synthetic inputs. The second command runs the full review with Python alone.

```sh
set -euo pipefail
d=crates/bench/compare/compute/stream/menu
python3 -BS "$d/draws/check.py" --records "$d/records"
python3 -BS "$d/review.py" --records "$d/records" --python | diff -u "$d/summary.tsv" -
```

Fresh training needs a complete source checkout and a Cargo cache matching `crates/burn/Cargo.lock`. It needs no prior records. Keep the [source inputs](source.sha256), [build inputs](rust.sha256), [seed commitment](commitment.sha256), and [analysis](analysis.sha256) intact. These local hashes provide no external proof of timing. The [seed file](../../../../measurements/samples.md) (`seeds.tsv`) opens the commitment. A new executable may have a different hash. The retraining path requires unchanged calibration choices and new timing files. Compare every table without clocks. A different toolchain may produce different predictions.

```sh
set -euo pipefail
d=crates/bench/compare/compute/stream/menu
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/menu.XXXXXXXX")
export CARGO_TARGET_DIR="$PWD/crates/burn/target"
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
python3 -BS "$d/prepare.py" "$out/build"
runner="$out/build/worker"
"$runner" stream::biased:: --test-threads=1
python3 -BS "$d/capture.py" "$runner" "$out/records" calibration --jobs 2 | diff -u "$d/selection.tsv" -
python3 -BS "$d/capture.py" "$runner" "$out/records" blind --jobs 2 --retrained
python3 -BS "$d/review.py" --records "$out/records" --retrained --write "$out/report" | diff -u "$d/summary.tsv" -
for table in gates metrics exposure; do
  diff -u "$d/$table.tsv" "$out/report/$table.tsv"
done
```

An independent check decoded the predictions, reconstructed counts and choices, and recomputed returns for all 108 comparisons. Wins, losses, and severe counts agreed. The nearest observed change lay more than 0.00000076 from a severe cutoff. A separate check regenerated bootstrap indices from the underlying random words and retained the 46 extreme means at each end. All 216 endpoints agreed within 0.0000000005. The Python and Rust paths also matched on 11 calibration and synthetic vectors with 200,000 draws each.

In an isolated copy without records, the same executable ran the first, middle two, and last seed offsets of each panel in reverse order. Across 32 process launches and 128 model fits, all 2,434,921 bytes of observations matched. This sample used the original binary. A full rebuild and retraining are separate.
