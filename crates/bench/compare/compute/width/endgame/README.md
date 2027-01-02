# Which Othello Positions Need More Visits?

**Keep Native as the default.** In all four settings the proposed allocation improved mean payoff over a random assignment of the same visits. It never established an advantage over ranking positions by the number of legal moves. At 64 visits per position, moving visits also hurt mean payoff relative to an equal split under the same search schedule. Every [risk check](../../../../measurements/samples.md) (`paired.tsv`) failed.

## What the Comparison Measures

We drew eight independent games per pool. Each game had at least two legal placements. We kept games where every move has the same exact result. Each blind panel contained 2,048 pools with nine empty squares and 2,048 with ten. The two panels give 32,768 paired positions at each size. We reused positions across the two budgets. We checked 416,999 legal move labels over all 67,584 positions, including development and validation. Each chosen move pays 1 for a win, 0 for a draw, and -1 for a loss under optimal continuation.

The [prefix rule](protocol.md#search-and-allocation) searches every graph for half its usual budget B. It gives four positions another B visits, favoring unstable recommendations and small gaps between the best two move values. The other four keep their half budget. We use the same state and seed for each rollout across methods. A proved decision ends the search and leaves any savings unused.

The **Native** control starts a search with B visits. **Equal** starts with the same horizon as the proposal, 3B/2 visits, and pauses at B. Sequential Halving determines quotas at the start, so these controls can play different moves. For **Tuned** we [compared](../../../../measurements/samples.md) (`selected.tsv`) four fixed widths using only eight empty squares. We measured all four at validation and shortlisted only 6 and 16 at both budgets. Width 16 won both times at eight empty squares. Selection did not optimize width for either blind size. This admits every legal move and makes Tuned identical to Native here. We retained both comparisons in the correction. Neither blind panel influenced selection.

## Paired Results

Each comparison cell gives **mean payoff gain over the control** followed by its adjusted probability. Positive gains reduce regret. Shuffle randomly assigns the long searches. Legal awards them to the positions with the most moves. The [full results](../../../../measurements/samples.md) (`paired.tsv`) include both panel means, marginal 95% intervals, and the two-sided Holm correction over 20 tests. We averaged differences within each pool before testing. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) reports optimal play, proof counts, move coverage, and costs per panel.

| Empty Squares | B | Prefix Regret | Shuffle | Legal | Equal | Native and Tuned |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 32 | 0.20163 | +0.00882 (0.000136) | +0.00186 (1) | -0.00629 (0.0537) | +0.00232 (1) |
| 9 | 64 | 0.15610 | +0.00977 (0.00000529) | +0.00089 (1) | -0.01172 (0.000000176) | -0.00311 (1) |
| 10 | 32 | 0.21710 | +0.00888 (0.000275) | +0.00449 (0.169) | +0.00095 (1) | +0.00891 (0.00475) |
| 10 | 64 | 0.17905 | +0.00763 (0.00121) | -0.00067 (1) | -0.01218 (0.000000205) | -0.00247 (1) |

Only ten empty squares at B of 32 gave a significant gain over Native. The difference of 0.00891 splits into 0.00797 from changing Native to Equal and 0.00095 from moving visits under the shared schedule, subject to rounding. The schedule difference is descriptive. We did not register a test of Equal against Native. The data give little support for attributing this particular gain to allocation. Of the three gain checks that passed in that setting, two were the same comparison because Tuned and Native coincided. The family retains 20 rows for 16 distinct contrasts on shared data.

### Schedule Comparison after the Trial

Subtracting the two control means gives the following descriptive estimates. The work ratios use the pooled sums from the two panels in the [matrix](../../../../measurements/samples.md) (`matrix.tsv`). Neither the gains nor the extra work were part of a registered comparison between these controls.

| Empty Squares | B | Equal Minus Native in Payoff | Extra Rollout Steps | Extra Search Time |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 32 | +0.00861 | 2.13% | 7.19% |
| 9 | 64 | +0.00861 | 2.02% | 0.33% |
| 10 | 32 | +0.00797 | 1.81% | 7.08% |
| 10 | 64 | +0.00970 | 1.83% | 0.05% |

Equal spent more rollout steps in every setting. It also paused to record the early choices. A separate trial needs fresh games and one uninterrupted search per schedule to compare decision times.

## What the Prefix Predicted

Every legal move had an estimate by half budget and no game had stopped by then. At B of 32 the first read had only eight visits. A change by half budget could reflect a newly visited move when nine or ten were legal. The missing value fallback never fired. The [prefix counts](../../../../measurements/samples.md) (`prefix.tsv`) let us compare the two groups through the same endpoints. Each cell below reports the mean change in exact payoff from B/2 to 3B/2. Each group contains 16,384 positions. We can measure that change even on skipped extensions because the collector ran all long trajectories.

| Empty Squares | B | Chosen for Extension | Left at Half Budget |
| ---: | ---: | ---: | ---: |
| 9 | 32 | 0.08533 | 0.05371 |
| 9 | 64 | 0.09412 | 0.06177 |
| 10 | 32 | 0.09216 | 0.04926 |
| 10 | 64 | 0.09473 | 0.06317 |

The rule identified groups with larger gains. The other positions also benefited from more search. For instance, at nine empty squares and B of 64 the selected group gained 1,542 payoff units, against 1,012 in the remaining group. Random assignment gives each position a half chance of extension, so the conditional expected gain over Shuffle is `(1542 - 1012) / (2 * 32768)`, about 0.00809. The realized gain was 0.00977. Equal split the visits evenly and outperformed the proposed rule by 0.01172.

Legal also found promising groups. At ten empty squares and B of 64, Prefix gained 1,552 units on selected positions and 1,035 elsewhere. The corresponding totals for Legal were 1,574 and 1,013. We reconstructed the first Legal total after collection by subtracting the paired Prefix gain over Legal times 32,768 from 1,552 and rounding to the nearest integer. Both rules extend the same number of positions. The evidence cannot establish equivalence.

## Wins Lost and Recovered

We treated any game where a control preserved a win and the proposal lost as a severe loss for that pool. We required a simultaneous upper limit below 5%. The [registered limit](protocol.md#sensitivity) allows 166 affected pools out of 4,096. The observed counts ranged from 365 to 652 across controls and settings. The smallest simultaneous upper bound was 10.23%. The event counts losses without subtracting gains elsewhere. Gains and losses can occur in the same pool. Even if independent games each had an equal 0.65% chance of a win turning into a loss or a loss turning into a win, the chance of at least one lost win in eight games would be about 5.08%.

| Empty Squares | B | Native Wins Lost | Native Losses Recovered as Wins | Affected Pools | Upper Bound |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 32 | 699 | 729 | 646 | 17.43% |
| 9 | 64 | 649 | 605 | 607 | 16.44% |
| 10 | 32 | 683 | 827 | 638 | 17.23% |
| 10 | 64 | 711 | 662 | 652 | 17.58% |

At ten empty squares and B of 32, Prefix recovered more wins than it lost to Native. Failing the safeguard in that setting still rules out adoption under the protocol. The event measures exposure to a large reversal regardless of mean return.

The [first worst losses](../../../../measurements/samples.md) (`cases.tsv`) use zero-based pool and slot indices within each panel and empty count. Two examples from panel A show different failure modes.

- At nine empty squares, B of 64, pool 1, slot 5, the short search recommended square 53 at both 16 and 32 visits. Its value tied square 56 at 1. The position stayed at 32 visits. Square 53 loses. Both Equal and Native found a winning move on square 56 at 64 visits.
- At ten empty squares, B of 32, pool 7, slot 5, the early recommendation changed from square 30 to 38. The position received 48 visits. Only square 8 wins. Two early visits gave it a value of -1. It received no more visits and the long search chose square 31. Native gave square 8 thirteen visits and chose it.

## Work and Timing

All 20 comparisons passed the [work requirement](../../../../measurements/samples.md) (`settings.tsv`). Across individual panels the largest excess over any control, rounded up, was 0.016% in visits, 0.061% in evaluation rows, and 0.313% in rollout steps. The 2% threshold limits only excess work by Prefix. In the other direction Equal used 2.81% and 2.33% more rollout steps than Prefix at B of 64, pooling the two panels at nine and ten empty squares respectively. Its higher returns there came with more work. The threshold gives no guarantee of equal elapsed time. Rows include the root, visits count only work below the root, and rollout steps include passes. The evaluator used random play without a neural network.

The [collection totals](../../../../measurements/samples.md) (`costs.tsv`) include development and validation. Sharing common trajectories required 274,306 searches, 16,311,534 visits, 16,359,295 evaluation rows, and 148,967,651 rollout steps. Across workers we measured 0.232 seconds of drawing games, 4.417 seconds of offline solution, and 24.068 seconds of search. The complete collection command took about 65 seconds including Python processing, file operations, and independent checks.

Adding the increments used by each policy estimates 9.472 seconds of blind search for the prefix rule and 9.030 seconds for Native across both sizes and budgets. These estimates include setup and reading the recommendation. They omit exporting move values, choosing which searches to extend, and verification. The prefix rule took 2.99% to 8.78% longer than Native on each panel and setting. We collected the schedules in fixed order. Worker contention and cache effects can influence these figures. There was no independent latency trial.

We used [HW4](../../../../measurements/hardware.md) on x86-64 with two local workers, Python 3.15.3, and Rust 1.101.0. The [build](build.py) uses the release library, optimized Rust executables, and single-visit synchronization at drained checkpoints. The conclusions concern random endgames at these two sizes and budgets. The test gives no risk guarantee for other search policies or games.

## Reproduction

The [registration](../../../../measurements/samples.md) (`registration.json`) binds the study sources, both executables, and four seed commitments. The [selection record](../../../../measurements/samples.md) (`frozen.json`) binds the first two panels and the chosen widths before transfer. The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) regenerate all jobs. This was local withholding without an outside custodian.

A separate reader reproduced all 48 policy rows and the first worst loss in all 20 comparisons from the 65,536 blind positions. A numerical check with `mpmath` 1.4.1 at 36 decimal digits used the incomplete beta function for Student probabilities and summed binomial terms for risk limits. Both agreed at the precision shown. These were additional checks outside the standard reader.

### Check the Records

From a repository with the measurement package available, run `scripts/test/compute endgame`. The command prepares an isolated copy with the measured package description. It checks nine [archive files](records.sha256), compiles the [independent solver](oracle.rs), replays every game from the start, and checks every legal move's exact payoff. It also checks the recorded schedules, cumulative charges, and proof outcomes, repeats fixed width selection, and rebuilds the summaries. Checking the recorded decisions does not regenerate search trajectories.

For a manual audit, start at the repository root and set `records` to a separate directory holding the nine restored files. The example uses a directory under `archives/lab`. Keep restored measurements outside the source folders in a checkout. Use Python 3.11 or later and Rust 1.91 or later. The build checks also use Clippy.

```sh
set -eu
records="$PWD/archives/lab/endgame/records"
work=$(mktemp -d "$PWD/archives/lab/endgame.XXXXXXXX")
python3 -BS scripts/measurements.py sources --output "$work/src"
d="$work/src/bench/compare/compute/width/endgame"
python3 -BS "$d/test_endgame.py"
python3 -BS "$d/review.py" --records "$records"
```

### Repeat Search

Starting at the repository root, export the same measured sources. These commands need the locked Cargo dependencies in the local cache. The new records and reports stay under `archives/lab`. Search uses two workers, with one search at a time per worker.

```sh
set -eu
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/endgame.XXXXXXXX")
python3 -BS scripts/measurements.py sources --output "$work/src"
d="$work/src/bench/compare/compute/width/endgame"
python3 -BS "$d/build.py" --work "$work/build" --check
python3 -BS "$d/build.py" --work "$work/build"
python3 -BS "$d/review.py" --register --work "$work/build" \
  --records "$work/data" --seeds "$d/seeds.json"
python3 -BS "$d/review.py" --collect --work "$work/build" \
  --records "$work/data" --workers 2 --out "$work/report"
for table in selected paired settings cases prefix
do
  cmp "$d/$table.tsv" "$work/report/$table.tsv"
done
cut -f1-17 "$d/matrix.tsv" > "$work/reference.tsv"
cut -f1-17 "$work/report/matrix.tsv" | diff -u "$work/reference.tsv" -
cut -f1-7 "$d/costs.tsv" > "$work/reference.tsv"
cut -f1-7 "$work/report/costs.tsv" | diff -u "$work/reference.tsv" -
```

The comparisons omit elapsed times. Executable digests and compressed archives can also differ between builds. For a fresh sample, omit `--seeds` and read the new tables without comparing them to this draw.

### Check Pauses and Value Signs

The [supplemental test](checks/mover.rs) runs on generated games without observations. From the repeat above, use `d` and `work` after building the library. Supply the combined text on standard input so the collector stays unchanged.

```sh
(
  cd "$d"
  cat endgame.rs checks/mover.rs | rustc --edition=2024 -O --test \
    --extern arbolearn="$work/build/target/release/libarbolearn.rlib" \
    - -o "$work/checks"
)
"$work/checks" --nocapture replay::pause_and_mover
```

All 2,048 paused searches matched continuous search at the last read, including the recommendation and every edge visit count. Replaying the first continuation from the child gave the same signed value in all 1,024 cases. Both players had wins, draws, and losses. This check shares the board rules and random generator with the worker.

### Check Every Snapshot

We also ran the same executables and seeds with one worker on the same machine. All 67,584 game records and 667,517 search snapshots agreed byte for byte after removing the times. The check below compares the restored archive with a run using the revealed salts. It removes only the generation and solver clocks from each game row and the search clock from each snapshot.

```sh
records="$PWD/archives/lab/endgame/records"
python3 -BS - "$records" "$work/data" <<'PY'
import gzip
import sys
from pathlib import Path

def fields(line):
    cells = line.split(b"\t")
    if cells[0] == b"R":
        del cells[10:12]
    if cells[0] == b"D":
        del cells[9]
    return cells

for panel in ("dev", "validation", "blind-a", "blind-b"):
    name = panel + ".tsv.gz"
    with gzip.open(Path(sys.argv[1]) / name) as a, gzip.open(Path(sys.argv[2]) / name) as b:
        for number, pair in enumerate(zip(a, b, strict=True), 1):
            if fields(pair[0]) != fields(pair[1]):
                raise ValueError((name, number))
PY
```
