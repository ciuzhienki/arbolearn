# Paying for the Next Quote

**Use the one-check plan as a strong low-cost baseline.** Following the most promising path to decide what to measure next reduced mean simulator calls on both maps under all three price laws. At the registered prices, the extra planning time erased that advantage on average against one check in four of six settings. With inexpensive local lookups, measuring the entire fixed plan was fastest in every setting.

This follow-up to [whole-policy search](../occupancy/README.md) studies a specialized alternative to tree search. It assumes reusable geometry, deterministic moves, a short horizon, and a fixed price for each edge throughout a deployment. The results provide no basis for changing the search default.

## What Can Be Skipped?

On an eight by eight lake, the agent commits to a route to the goal within 16 steps. Four distance bands charge unknown fees. A simulator query requires reaching the source state first. Each distinct transition costs one call, including the steps needed to get there. A price learned once can be reused throughout planning.

The [protocol](protocol.md) and [certificate](../../../../measurements/samples.md) (`certificate.tsv`) establish a worst-case minimum for a fixed acquisition schedule. For each of 24 relevant fees there are two tables differing only at that fee where a route within 0.02 of optimal must use opposite choices. Add 16 distinct source arrivals and two other moves. The minimum is 42 calls, attainable in one scripted batch. Adding a hole at zero-based row 2 and column 2 reduces it to 40. An extra [test](test_witnesses.py) checks all 47 pairs after collection on the full time-indexed graph, including loops and paths eliminated by the solver. The smallest gaps are 0.02040 and 0.02168. This argument requires a guarantee on every admissible table and a deterministic committed route.

- **Static** uses this complete schedule. **Once** tries a fixed prefix and completes the schedule only when the optimistic winner still needs prices. **Blocks** checks after every four calls.
- **Whole** buys all missing fees on the optimistic route, including prerequisites, and repairs only affected Bellman values. It repeats until the winner is fully priced. **First** buys only the first missing fee and prerequisites. **Rebuild** takes the same batches as Whole and recomputes every value.
- **Bounded** also maintains a pessimistic solution and may stop with a certified interval of width at most 0.02. **Limited** applies that tolerance to a separately tuned single check.

[Selection](../../../../measurements/samples.md) (`selected.tsv`) screened both canonical and frequency orders at every interior prefix length on 128 development maps per layout. The best four for each tolerance faced 128 more maps per layout. All winners used frequency order. Once checked after 39 calls on the lake and 37 on the variant. Limited checked after 37 on both. Shared prices mix a common level with individual variation. Mixed prices sometimes use the other side of the same distance band. Both contributed equally to tuning. Independent prices were held out. The two layouts were already known.

## Calls and Modeled Cost

The two new panels contributed 512 maps each per row. All six exact methods reached the independently computed optimum on all 6,144 maps. Whole and Static returned identical action sequences throughout. Repetitions measure elapsed time on each map and add no evidence about the price distribution.

Each row compares Whole to Once, the strongest of the three primary controls on mean calls and modeled cost in all six rows. Savings are control minus Whole. Lower limits are the bounded limit for calls and the smaller of two approximate time limits. Cost adds 1 microsecond per physical call and 0.1 microseconds per scripted feedback round to measured local time. These charges are hypothetical.

| Layout | Prices | Calls by Whole | Calls Saved | Lower | Cost Saved in Microseconds | Lower in Microseconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Lake | Shared | 38.65 | 1.40 | 1.12 | −0.52 | −0.76 |
| Lake | Mixed | 38.47 | 1.45 | 1.17 | −0.53 | −0.74 |
| Lake | Independent | 35.22 | 4.17 | 3.78 | 2.49 | 2.17 |
| Hole | Shared | 36.60 | 1.48 | 1.20 | −0.17 | −0.34 |
| Hole | Mixed | 36.60 | 1.59 | 1.31 | −0.14 | −0.36 |
| Hole | Independent | 33.03 | 4.52 | 4.17 | 3.07 | 2.70 |

The [joint tests](../../../../measurements/samples.md) (`summary.tsv`) require the same favorable direction in both panels and positive lower limits against Static, Once, and Blocks. Each of the twelve tests uses a one-sided tail of 0.05/12. The [paired results](../../../../measurements/samples.md) (`paired.tsv`) report both normal and distribution-free call limits. Modeled time uses three standard errors with Bartlett lags 4 and 8 on blocks of 16 maps, with variance estimated separately for the two panels. The time limits are approximate. Cost passed only on independent prices. A failed one-sided test alone cannot establish which plan is cheaper.

Selection minimized the mean call count on shared and mixed prices. Some of Whole's cost advantage over Once on independent prices could reflect how well the selected prefix transfers. A prefix optimized for service cost on that law remains untested. Blocks needs no tuning. Against Blocks, Whole cleared both cost limits in all six settings, saving 5.11 and 6.57 microseconds on average under independent prices on the lake and hole layouts respectively.

**First used fewer calls than Whole on average in all six rows**, saving another 0.97 to 1.96 calls. First used 16.96 to 19.87 feedback rounds in total, compared with 6.03 to 7.16 for Whole. The paired increase was 10.94 to 12.71 rounds. On the lake with independent prices it even had a lower mean modeled cost by 0.011 microseconds, with opposite panel directions. First and Rebuild are descriptive comparisons. No superiority claim against First follows from the primary tests. Rebuilding the same batches cost an extra 0.87 to 1.11 microseconds of mean local time.

### What Does a Tolerance of 0.02 Buy?

The table compares Bounded with Whole and Limited with Once on the same 1,024 maps per row. Subtract each tolerant method's mean calls and modeled cost from its exact counterpart in the [full matrix](../../../../measurements/samples.md) (`measures.tsv`). Cost savings include local time and both service charges, in microseconds per map. Misses count maps with positive regret. These comparisons are descriptive.

| Layout | Prices | Bounded Calls Saved | Cost Saved | Misses | Limited Calls Saved | Cost Saved | Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | Shared | 1.559 | 0.441 | 53 | 1.184 | 0.715 | 4 |
| Lake | Mixed | 1.759 | 0.688 | 67 | 1.179 | 0.684 | 8 |
| Lake | Independent | 2.372 | 1.491 | 84 | 1.944 | 1.543 | 25 |
| Hole | Shared | 1.720 | 0.741 | 68 | 0.565 | 0.273 | 0 |
| Hole | Mixed | 1.884 | 0.991 | 86 | 0.650 | 0.324 | 1 |
| Hole | Independent | 2.478 | 1.807 | 100 | 0.325 | −0.035 | 4 |

Both methods maintain a pessimistic solution. Mean local time rose by 0.79 to 1.20 microseconds for Bounded and 0.31 to 0.49 for Limited. Bounded saved enough calls and feedback rounds to cover this work in all six means. Limited cost slightly more on the hole layout with independent prices in both panels. There, saving 0.325 calls and 0.108 rounds offset only 0.336 of the extra 0.371 microseconds. On the lake, Limited also changed the prefix from 39 to 37 calls. An earlier check can force completion where Once would have stopped at 39.

Bounded missed the optimum 458 times and Limited 42 times. The worst losses were 0.01784 on independent lake map 167 of panel B and 0.01654 on independent lake map 453 of panel A, respectively. Neither breached its interval. The guarantees apply to fixed fees in this box. A changing fee could invalidate both routes during deployment.

## When Does It Pay?

Measured warm local means ranged from 0.71 to 0.76 microseconds for Static, 0.74 to 0.81 for Once, and 1.71 to 2.20 for Whole. The [break-even prices](../../../../measurements/samples.md) (`rates.tsv`) compare each method with Static. For any two rows, take the difference in mean local time, add the difference in synchronization charges, and divide by the mean physical calls saved. Against Once with 100 nanoseconds per round, Whole needed about 322 to 403 nanoseconds per call under independent prices and 1,090 to 1,372 nanoseconds under shared or mixed prices. These are descriptive crossings of point estimates.

A feedback round permits an entire batch to run as a script. Even Static takes 12 dependency waves when each call needs its source token before a wave starts. First can also buy several missing prerequisites in one batch. On independent lake map 430 of panel B, it used 39 calls in 37 waves. Two waves of its second batch each had two ready calls. This explains the small difference between mean waves and calls in that row. At 100 nanoseconds per wave the crossing against Once rises to 431 to 524 nanoseconds and 1,456 to 1,791 nanoseconds respectively. At 1,000 nanoseconds per scripted round, the independent-price crossings alone rise to 1,285 to 1,497 nanoseconds. If only fee queries incur a charge, replace the denominator with fees saved. Such services, asynchronous batches, changes in prices during acquisition, and other geometries need their own validation.

## Measurement and Reproduction

The [work table](../../../../measurements/samples.md) (`work.tsv`) separates physical work from evidence. Tuning bought 20,992 calls and replayed 21,760 prefixes on those observations, evaluating both extremes per replay. Selection and its audit took about five seconds on the development host. Each blind decision ran once for verification and 32 times for timing from an empty acquisition state. All four panels together used 60,810,358 physical calls, of which 34,406,117 returned fee quotes. Each warm clock includes lookup, scheduling, value updates, route readout, and release. Price generation, transport, and independent audit are separate. The two cached initial solutions per layout took 9.35 and 5.15 microseconds to prepare across both layouts in the respective blind processes.

The blind panels ran serially on one pinned logical CPU of a four-CPU Linux x86-64 guest ([HW11](../../../../measurements/hardware.md)) with glibc 2.39. Collection took 1.63 and 1.66 seconds excluding transport and compression. Host scheduling is unknown. The Williams order balances adjacent methods within cases across each block, leaving transitions between cases uncontrolled. A local rebuild with Python 3.12.12 and Rust 1.101.0 took about 1.56 seconds for both tables and 1.78 seconds for compilation. The development host used Linux x86-64 with glibc 2.44. To remove build paths from diagnostics, the blind binary added the compiler argument `--remap-path-prefix="$HOME"=/anon` and ran under `taskset -c 2`. Its SHA-256 was `31c1479950deaffd74f12d2e311c667400b9f172ba16c0fbd2188295b21c1e84`.

### Slow Cases

All 49,152 blind clocks were present and positive. Neither collection process failed. Each observation is a mean over 32 invocations, so individual spikes cannot be isolated. These means ranged from 0.576 microseconds for Static on independent hole map 112 of panel B to 48.143 for Rebuild on mixed lake map 321 of panel A. The protocol set no outlier threshold. A **post hoc** screen above 10 microseconds identified 15 cases. All remain in every estimate.

| Panel | Layout | Prices | Method and Zero-Based Map Index |
| --- | --- | --- | --- |
| A | Lake | Shared | Blocks 111 |
| A | Lake | Mixed | Rebuild 321 |
| A | Lake | Independent | Bounded 250 |
| A | Hole | Shared | Blocks 46, Once 397, and Bounded 468 |
| A | Hole | Independent | Rebuild 178 |
| B | Lake | Shared | Blocks 364 |
| B | Lake | Mixed | First 299 |
| B | Lake | Independent | Limited 427 |
| B | Hole | Shared | Rebuild 175, Blocks 233, and Bounded 503 |
| B | Hole | Independent | First 30 and Blocks 107 |

For Once on the hole layout with shared prices, panel A map 397 took 36.609 microseconds. Across both panels, the median was 0.680 and the mean was 0.809 microseconds. The mean of the other 1,023 maps was 0.774 microseconds. The data do not identify the source of the delay. Reproduce the screen by dividing the ninth tab-separated field of each blind `D` record by 32,000 to obtain microseconds, using the preceding `G` record for layout, law, and index.

### Audit and Fresh Run

[Source](source.sha256), [seed commitments](../../../../measurements/samples.md) (`commitments.json`), and [selected prefixes](selection.sha256) were locked locally before the blind runs. The [revealed salts](../../../../measurements/samples.md) (`seeds.json`) allow a complete run without archived data. From the repository root, use Python 3.11 or newer, Rust with Clippy for the optional build check, and gzip. The two Python tests need no Rust installation or archived records.

```sh
set -eu
q=crates/bench/compare/compute/width/quotes
python3 -BS "$q/test_quotes.py"
python3 -BS "$q/test_witnesses.py"
mkdir -p archives/lab
work=$(mktemp -d archives/lab/quotes.XXXXXXXX)
CARGO_PKG_RUST_VERSION=1.91 python3 -BS "$q/build.py" --work "$work" --check
python3 -BS "$q/build.py" --work "$work"
mkdir "$work/records"
for panel in dev validation blind-a blind-b
do
    python3 -BS "$q/review.py" --jobs "$panel" > "$work/$panel.jobs"
    "$work/quotes-run" < "$work/$panel.jobs" > "$work/$panel.tsv"
    gzip -n -5 -c "$work/$panel.tsv" > "$work/records/$panel.tsv.gz"
done
python3 -BS "$q/review.py" --fresh "$work/records"
```

The fresh audit reconstructs the selection, prices, individual batch traces, dependency waves, intervals, and deployed paths. It compares all [signatures excluding clocks](../../../../measurements/samples.md) (`decisions.tsv`) and the fixed certificates. The Python optimum uses all time-indexed walks. The schedule check shares the compiled path definitions and recomputes all suffix values from scratch. A clean source copy reproduced all decisions. For the historical clocks and tables, restore the four [original records](records.sha256) into one directory and run `python3 -BS "$q/review.py" --records "$records"` with that directory in `records`. Missing, extra, or altered files fail the audit.
