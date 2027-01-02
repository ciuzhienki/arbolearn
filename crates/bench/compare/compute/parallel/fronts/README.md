# Root Decisions on Tag and Stations

**Keep the conventional controls.** None of the four alternatives passed the [screen](../../../../measurements/samples.md) (`screen.tsv`) at both transition budgets. Validation ended the experiment. Both [confirmation commitments](seeds.sha256) remain unopened. No result here establishes a speed advantage, equivalent quality, or safety.

## Validation

The [protocol](protocol.md) chooses each configuration and the best conventional control C separately on 24 development maps per task. It tests these [fixed choices](../../../../measurements/samples.md) (`selection.tsv`) on 48 new maps per task. For each map the same 32 initial states and keys serve all methods and budgets. The sampling unit is the map. Score the actual first action followed by exact optimal play, including opposition in Tag. One tick is 1/32 of a return unit.

Each row below shows mean validation regret for C and the change in mean return **relative to C** for the four challengers. A positive change is better. W allows one redraw, M backs up the highest visited value, K allocates credits recursively, and Flat samples independent trajectories.

| Task | Edges | C | C Regret | W Gain | M Gain | K Gain | Flat Gain |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tag | 32 | P16 | 0.0820 | +0.0020 | +0.0020 | −0.1120 | −1.0156 |
| Tag | 128 | T16 | 0.0065 | +0.0007 | 0.0000 | −0.1048 | −0.4883 |
| Stations | 32 | T4 | 0.2402 | −0.0176 | −0.0033 | −0.1315 | −1.8255 |
| Stations | 128 | T4 | 0.2637 | +0.0358 | +0.0794 | −0.0176 | −2.4883 |

Reading the prior alone costs 0.4212 ticks of regret on Tag and 0.6361 on Stations. The exact solver achieves mean returns of 1.4232 and 21.2617 respectively. Even exact play on Tag cannot improve by the required 0.125 ticks over the observed controls. Treat this as a ceiling on useful gains at that margin. The margin says little about smaller effects.

- **K** used scale 0.25 throughout. Only Stations at 128 passed the individual cost screen. Its gain minus one standard error was −0.0542 ticks. At 32 the lower bound was −0.1627, below the −0.125 margin. On Tag at 32 and 128, severe losses versus gains were 64 versus 7 and 59 versus 1 per 1,536 roots. At 128 K estimated the optimal root value more accurately than T16, with mean absolute error 0.677 versus 2.796 ticks. It chose an optimal move only 1,423 times versus 1,526. The two root estimates target different statistics.
- **W and M** changed little on Tag. On Stations at 128 the apparent gains depend on the control. W4 lost 0.0046 ticks to T16 and M16 gained 0.0391. At 32 M4 gained 0.0944 ticks over T16 but lost 0.0033 to T4. A [comparison with T16](../../../../measurements/samples.md) (`context.tsv`) cannot substitute for the tuned control.
- **Flat** fell below even the direct prior in all four cells. On Tag at 32 the worst loss to C was 21 ticks, and the worst 77 differences averaged −9.53. A sampled suffix assumes play from the supplied prior. Local forecasts, unequal truncation depths, and the number of trajectories all matter here.

The [paired differences](../../../../measurements/samples.md) (`pairs.tsv`) include losses of four ticks and changes of at least a quarter of each root's opportunity. The latter can include a one-tick change on a narrow range. Losses and gains offset in the net measure. A constant net measure fails its gate, including for M16 on Stations at 128 where no quarter-range losses or gains occurred but 57 roots regressed. All bounds shown use one standard error for screening. See the [first worst root for each pairing](../../../../measurements/samples.md) (`worst.tsv`) and the [final decisions](../../../../measurements/samples.md) (`gates.tsv`).

## Coverage and Cost

The [full matrix](../../../../measurements/samples.md) (`quality.tsv`) splits regret into failure to cover a best action and loss among covered actions. At 32 transitions on Stations, T4 missed more value through limited coverage than T16, 0.0397 versus 0.0072 ticks. Its loss within the covered set fell from T16's 0.3307 to 0.2005. At 128, K and F4 both covered some optimum at every root. Their respective regrets were 0.2812 and 2.7520 ticks. Coverage counts the direct recommendation as a singleton and DP as complete. Two Tag roots had no opportunity and contribute zero to both totals.

The [work table](../../../../measurements/samples.md) (`work.tsv`) reports aggregate edges and per-root slots, trajectories, logical forecast and prior rows, and paid path depth. A tree has 33 or 129 slots. Flat keeps no persistent nodes. With 128 transitions on Tag, T16 spent 75,769 of 196,608 edges in absorbing loops, K spent 10,628, and F8 spent 56,565. Rows are precomputed. Neither edge counts nor forecast counts measure neural inference latency.

| Stage | Search Edges | Padding | Exact Solver Edges | Collection Seconds | CPU Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 3,440,640 | 450,216 | 7,646,208 | 5.441 | 5.351 |
| Validation | 6,881,280 | 888,315 | 15,292,416 | 9.079 | 8.967 |

Each map includes construction and one full solve reused for both budgets, charged in the first budget row. Construction took 0.181 and 0.308 seconds across the two stages respectively. The solves took 0.028 and 0.047 seconds. The full table permits caching exact decisions. For example, a Tag solve reads 56,448 edges, the same count as 441 searches of 128 edges. CPU time and memory per edge differ.

Collection includes output and compression. The parent waits for the serial Rust worker before decoding. Initial audits took another 6.48 and 12.09 seconds. A single logical CPU on the shared machine [HW4](../../../../measurements/hardware.md) ran at niceness 15 under Linux x86-64 with glibc 2.44, Rust 1.101.0 at optimization level three, and Python 3.15.3. These clocks describe the run. The worker uses a fixed method order.

## Reproduction

Run the ordinary test without any archive. To regenerate all eligible records in an empty directory, run these commands from the repository root.

```sh
set -eu
g=crates/bench/compare/compute/parallel/fronts
python3 -BS "$g/test_review.py"
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/fronts-repeat.XXXXXXXX")
python3 -BS "$g/build.py" --work "$w/build" --lint
python3 -BS "$g/report.py" --build "$w/build" --records "$w/records" --retrained
```

For the original five files use `python3 -BS "$g/report.py" --records "$records"` with the directory containing `records.sha256`. Missing files fail verification. The [source digest list](source.sha256) covers the adapter, model instrumentation, games, protocol, and review code. The [semantic digests](observations.sha256) exclude timing. An independent Python 3.11 run verified every sampled payoff, all Flat decisions, every K allocation shape, and both K policies at the first root of each map and budget using a decimal solver. A separate build regenerated every observation byte for byte, including the other tree decisions. Those decisions use the same Rust algorithms in both builds.
