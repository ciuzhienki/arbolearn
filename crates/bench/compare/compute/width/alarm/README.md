# When Can Public Moves Reveal a Policy Change?

**Sharing the detector's initial capital across nine possible start times improved timely detection.** On six specified changes, Mix detected 58.64% in Othello and 78.81% in Hex. Against a single start chosen separately for each game, it gained 2.19 and 2.72 percentage points. Its largest false alarm rate among four controls was 1.39%.

This success depends on the kind of change. In Othello, Mix detected 99.89% of shifts toward the last placement and only 5.33% of shifts toward taking the most discs. A dedicated border detector outperformed Mix on border play while missing every shift toward interior play. A warning alone cannot identify the new rule or show which response would improve play. **This detection study did not measure win rates or search quality.** A [separate development screen](../respond/README.md) checks one possible use of the warning. Search defaults remain unchanged.

## What the Detector Sees

Our [earlier veto](../veto/README.md) used two public choices in a separate game under a stable rule. Here a single monitored player can change policy within a game. Draw the monitored side and a hidden delay C between zero and eight before play. Both sides start from the initial board and choose uniformly. After C opportunities, the monitored player switches to one specified rule. An opportunity is a turn offering that player at least two moves. Stop observing at 24 opportunities or game end. Keep forced moves and passes in the path.

Before seeing the next choice, [the detector](detector.rs) scores each legal square on distance from the center, distance from the last placement, and counts of nearby friendly and opposing stones. For each score take either extreme or the best quarter in either direction, including ties. This gives 16 predictive distributions. Each places three quarters of its mass on its preferred set and spreads the rest uniformly. Each subsequent observation multiplies capital by its predicted probability divided by the conditional reference probability.

- **First** puts equal capital on all 16 predictors from the beginning.
- **Tuned** uses the same predictors after a single chosen delay.
- **Mix** spreads capital evenly over the nine delays from zero through eight. For each predictor, one update handles the combined capital already released.
- **Rim** uses the same nine delays and a single predictor favoring the border.

Each detector stops at its first crossing of 40 times its initial capital. A timely alarm is strictly after C and no later than C + 16. An earlier crossing cannot be corrected by a later one. All opportunities and delays refer to the monitored player's choices. The nine candidate starts match the tested range of hidden delays from zero through eight. The advantage need not hold for later changes, multiple shifts, or other distributions of change times.

The [protocol](protocol.md) gives the exact reference mass for a fresh 64 bit word reduced modulo the legal count. Under that conditional law each predictor has expected multiplier one given the entire public history. Reserved capital stays in the total. Rounding down and capping can only decrease it. Thus the probability of ever crossing is at most 2.5% per detector per game, even if the other player adapts. This argument assumes the specified conditional distribution, without filtering games by future outcomes. It does not establish the law of a deterministic generator, cover a fitted reference, or give an error bound across repeated games.

## Results on New Games

The [selection sample](../../../../measurements/samples.md) (`selected.tsv`) comprised 2,048 streams per game, each played under six rules. Both games selected delay six, so Tuned began at opportunity seven. It scored 6,893 of 12,288 timely detections in Othello and 9,368 in Hex. We [locked the choices](../../../../measurements/samples.md) (`frozen.json`) before either new panel. No outcomes were opened until both panels closed.

Each new panel used 4,096 streams per game. Within a stream, all scenarios shared the monitored side, hidden delay, and random tape. The [ten tests](../../../../measurements/samples.md) (`tests.tsv`) count each stream once. For detection, the stream contributes its average over the six specified changes. For false alarms, the stream contributes a single indicator. Plain keeps both sides uniform. Other changes only the unmonitored side to border play after C opportunities.

All entries below are percentages. Differences use percentage points. Each limit is one sided with error allowance 0.005. We inverted a product test on a grid of 0.01 percentage points. The [decision rule](protocol.md#new-panels-and-decisions) requires each limit and both panel estimates to clear the listed threshold. All ten passed, with family error at most 0.05 under independent streams.

| Game | Mix Endpoint | A | B | Pooled | Limit | Required |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Othello | Timely | 58.74 | 58.55 | 58.64 | ≥58.05 | >50 |
| Othello | Minus First | 9.16 | 9.17 | 9.17 | ≥8.62 | >0.5 |
| Othello | Minus Tuned | 2.23 | 2.14 | 2.19 | ≥1.81 | >0.5 |
| Othello | Plain false alarm | 1.39 | 1.39 | 1.39 | ≤2.05 | <5 |
| Othello | Other false alarm | 1.37 | 1.37 | 1.37 | ≤2.01 | <5 |
| Hex | Timely | 78.96 | 78.66 | 78.81 | ≥78.29 | >50 |
| Hex | Minus First | 8.89 | 8.70 | 8.80 | ≥8.26 | >0.5 |
| Hex | Minus Tuned | 2.78 | 2.66 | 2.72 | ≥2.36 | >0.5 |
| Hex | Plain false alarm | 1.27 | 1.34 | 1.31 | ≤1.93 | <5 |
| Hex | Other false alarm | 1.05 | 1.17 | 1.11 | ≤1.66 | <5 |

The 2.5% bound concerns any alarm in a single game under the stipulated conditional law. The 5% screening threshold tests observed performance against a looser requirement. The separate 0.05 family error allowance controls the chance of a false positive conclusion among the ten directional tests under the sampling assumptions. Passing the screen does not establish those assumptions. If inversion rejects no grid point, the reader returns the lower end of the statistic's range. For each reported limit the product exceeded 200 at that grid point and stayed at or below 200 one step higher on the signed scale. The positive and negative counts in the tests table refer to the displayed statistic. For a false alarm row, a positive stream had an alarm.

### Which Changes Were Visible?

Each rate below is a percentage of all 8,192 games for that scenario. The last two rules in each game were held out of development. These [individual rates](../../../../measurements/samples.md) (`quality.tsv`) are descriptive. Only the first six enter the detection tests. For null controls use the alarm rate at any time.

| Game | Change | First | Tuned | Mix | Rim |
| --- | --- | ---: | ---: | ---: | ---: |
| Othello | Border | 62.83 | 80.74 | 85.00 | 99.89 |
| Othello | Interior | 21.85 | 39.92 | 41.47 | 0.00 |
| Othello | Friendly neighbors | 90.34 | 92.14 | 96.42 | 4.69 |
| Othello | Near last placement | 99.84 | 99.89 | 99.89 | 10.57 |
| Othello | Neighbors on half the turns | 17.99 | 21.22 | 23.75 | 1.68 |
| Othello | Most captures | 4.02 | 4.86 | 5.33 | 5.71 |
| Othello | Near diagonal | 7.62 | 10.24 | 11.12 | 0.95 |
| Othello | Fewest replies | 21.61 | 28.16 | 30.05 | 28.19 |
| Hex | Border | 63.10 | 82.28 | 85.95 | 99.98 |
| Hex | Interior | 16.77 | 24.94 | 27.51 | 0.00 |
| Hex | Friendly neighbors | 98.73 | 99.18 | 99.87 | 0.62 |
| Hex | Near last placement | 99.84 | 99.99 | 99.99 | 0.79 |
| Hex | Neighbors on half the turns | 47.45 | 52.01 | 60.94 | 0.99 |
| Hex | Local connections and goal edges | 94.18 | 98.14 | 98.60 | 4.37 |
| Hex | Near diagonal | 30.13 | 38.51 | 39.21 | 0.05 |
| Hex | Touch most opposing chains | 81.24 | 85.77 | 92.37 | 0.13 |

The neighbors rule maximizes adjacent friendly stones minus opposing stones. The common features count all eight surrounding squares. The Hex rules for local connections and opposing chains use the six game neighbors. Player zero connects the top and bottom edges. Player one connects the left and right edges.

Across the six changes, Mix detected 28.54% in Othello and 53.39% in Hex within eight opportunities. Of 49,152 paths per game, 326 and 2,634 respectively ended before C + 16. All contribute to the denominator. A short game can still contain a timely alarm.

The [first failure examples](../../../../measurements/samples.md) (`cases.tsv`) distinguish early alarms, late or absent alarms, and short records. In Othello panel A, stream 1,046 under the diagonal rule ended after four opportunities with C equal to five. There was no change to observe. In stream zero of the same panel, the captures rule changed after three opportunities, yet Mix stayed silent through 24. In Hex panel B, stream 4,013, Mix fired at six before the change at eight. This one shared prefix explains all six early detections counted as failures in Hex.

## Work and Timing

Two floating point pilots generated 32,768 and 36,864 paths at costs of 1,541,346 and 1,733,013 plies. They informed the range of starts and planning assumptions. An additional 192 paths checked integer arithmetic and clocks at a cost of 9,004 plies. These draws were excluded from the registered study.

Across tuning and both panels, [shared generation](../../../../measurements/samples.md) (`collection.tsv`) played 8,847,031 plies over 188,416 paths, including forced moves. The 4,459,864 opportunities cost 445,752,936 feature evaluations. All detector states combined used 443,412,120 wealth updates and 4,117,752 Rim sets. No tree search or model calls were needed.

The [worker](alarm.rs) records one shared elapsed time per game, including board play, prediction, updating, and keeping public inputs. Shared elapsed time totaled 26.00 seconds, of which preparation took 10.03 and updating took 12.53. It then rotates the order of **11 separate clocks** by stream index. The first nine measure the single starts zero through eight, followed in the record by Mix and Rim. Each timing replays the public inputs until that detector first stops. We check that every replay agrees with the shared crossing. These replays repeated 2,632,880,904 feature evaluations and all counted updates, taking another 66.25 seconds summed across workers. Clock reads, contention, and warm caches affect these times. They exclude replay of the board itself and give no deployment latency guarantee.

The [tuning cost](../../../../measurements/samples.md) (`tuning.tsv`) of running all nine fixed starts separately was 263,478,840 feature evaluations, 43,843,536 updates, and 6.40 seconds. Beyond the selected starts, the other eight cost 240,124,760 evaluations, 39,772,160 updates, and 5.82 seconds. These figures are part of the replay totals. They involve repeated use of the same paths.

Each row below covers all ten scenarios on both new panels, totaling 81,920 paths for that method and game. The [separate costs](../../../../measurements/samples.md) (`work.tsv`) count observed plies and opportunities through the first alarm or the end. Tuned skips feature work on its first six opportunities. Mix and First use four features per legal square and 16 updates per active opportunity. Rim uses one border set and one update instead.

| Game | Method | Plies | Opportunities | Features | Border Sets | Updates | Microseconds per Path |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello | First | 3,288,768 | 1,659,342 | 60,563,396 | 0 | 26,549,472 | 32.05 |
| Othello | Tuned | 3,240,806 | 1,635,413 | 47,366,712 | 0 | 18,302,976 | 22.42 |
| Othello | Mix | 3,180,271 | 1,605,226 | 58,209,080 | 0 | 25,683,616 | 30.57 |
| Othello | Rim | 3,554,240 | 1,792,326 | 0 | 1,792,326 | 1,792,326 | 1.68 |
| Hex | First | 2,724,553 | 1,381,468 | 246,921,596 | 0 | 22,103,488 | 61.14 |
| Hex | Tuned | 2,753,809 | 1,396,247 | 138,550,696 | 0 | 14,475,632 | 35.55 |
| Hex | Mix | 2,584,771 | 1,311,774 | 238,853,292 | 0 | 20,988,384 | 58.80 |
| Hex | Rim | 3,574,388 | 1,804,976 | 0 | 1,804,976 | 1,804,976 | 1.79 |

Mix needed fewer observations than Tuned in both games but spent more on feature preparation and updates. On [HW4](../../../../measurements/hardware.md) with two Linux x86 workers, [wall time](../../../../measurements/samples.md) (`clocks.json`) including job preparation, worker execution, and compression was 6.60 seconds for tuning, 25.04 for A, and 26.40 for B. These times exclude compilation, selection, and analysis. Every group completed on the first attempt.

## Independent Checks and Reproduction

The [registration](../../../../measurements/samples.md) (`registration.json`) binds the [source inventory](source.sha256), executable, and three salt commitments. The draws were committed locally without an external custodian. The [second lock](../../../../measurements/samples.md) (`frozen.json`) binds registration, the complete tuning file, and its selection table. Infrastructure failures would allow only the same tasks to be repeated, preserving failed files.

The [reader](review.py) checks [all nine files](records.sha256) and [replays](audit.py) every 512th stream using sets of squares and exact fractions. That routine check covers 368 paths across 40 distinct game streams. An independent [second reader](cross.py) added after the freeze reconstructed all seven tables from a backup. It treats recorded alarm times as inputs. It checked 61,440 distinct input words and all 32,768 transfer prefixes against Plain through the last observation before the first possible change. It recomputed each product at the required margin, the reported limit, and the adjacent grid point using exact fractions.

We also ran the scalar replay separately on **all 188,416 paths across 20,480 game streams**. We checked the original files for odd stream indices and the backup for even indices. Both halves matched the recorded moves including passes, opportunity counts, legal set sizes, and all 11 crossing times per path. This additional check repeats the board and prediction calculations, including the integer rounding, independently of the Rust implementation.

A second build ran on a four core ARM Linux system with glibc 2.43, pinned to logical CPU 2. We used Rust 1.101.0 for both builds. Zig 0.17.1 linked the ARM target for glibc 2.31. The second machine received only the stripped executable and integer tasks. All 188,416 rows matched by SHA256 after dropping just the clocks. This checks reproducibility across the two builds. The ARM run supplies no comparative timing result.

From a clean checkout, use a path without whitespace for the repository and build directory. The [builder](build.py) splits compiler dependency lists at whitespace. It uses the offline Cargo cache, a release library, and Rust 2024 with optimization. Python needs only its standard library. We collected with Python 3.15.3.

```sh
d=crates/bench/compare/compute/width/alarm
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/alarm.XXXXXXXX")
python3 -BS "$d/test_alarm.py"
python3 -BS "$d/build.py" --work "$work/build" --check
python3 -BS "$d/build.py" --work "$work/build"
python3 -BS "$d/review.py" --collect "$work/build" --workers 2 \
  --records "$work/records" --out "$work/tables" --seeds "$d/seeds.json"
diff -u "$d/tests.tsv" "$work/tables/tests.tsv"
```

Omit `--seeds` and the final comparison for fresh draws. Executable digests, timings, and compressed files can vary. For the historical draw, use `scripts/test/compute alarm` with the measurement archive installed. From the exact measured source tree with records restored separately, run both readers against the restored folder.

```sh
python3 -BS "$d/review.py" --records "$records"
python3 -BS "$d/cross.py" --records "$records"
```

The additional full scalar replay takes longer. To repeat it after the readers above, use the same source and record directories.

```sh
python3 -BS - "$d" "$records" <<'PYTHON'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import audit
import records

path = Path(sys.argv[2])
salts = records.register(path, None, None)
count = 0
for panel in ("tune", "a", "b"):
    for game, i, c, rows in records.read(path, salts, panel):
        inputs = records.stream(salts[panel], game, i)
        for rule, row in rows.items():
            audit.check(game, rule, c, row, inputs)
            count += 1
if count != 188416:
    raise ValueError("incomplete replay")
PYTHON
```
