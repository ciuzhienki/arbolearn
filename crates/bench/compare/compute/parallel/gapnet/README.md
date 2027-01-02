# One Network Call for a Shared Set of Successors

**Stop at development.** The gap objective G improved on the matched residual objective M by 0.089 ticks per decision. It fell slightly behind both the local estimate AL and the earlier scalar network AN. It passed the [time criterion](../../../../measurements/samples.md) (`decision.tsv`) alone. Keep the simple local control for inexpensive decisions on these maps. The exact solver with bounds also merits attention when decision errors cost more than a few additional microseconds per start.

## What Was Tested

At a fixed turn in [Stations](../waves/world.md), every incoming route to station h has the same ordered list of 32 successors. One can group starts by h, compute the continuation vector once, then add each start's own immediate rewards. This works whenever an observable key determines the ordered successor list. The key must preserve all state needed for future payoffs. The particular grouping, penalty bounds, and feature layout below depend on Stations.

The [protocol](protocol.md) tests the 32-output model G against an identical model M. Both start from the same weights and see the same two randomly selected offsets per example. Both add a correction to each successor's largest immediate gain L. M fits the two residual values. G fits their difference. Averaged over offset pairs, its loss is proportional to squared error after removing the average error within the vector. A common bias drops out. G cannot supply calibrated absolute values for search.

We used 24 fresh development maps, with 32 initial states per map, and optimal continuation after the selected action. One tick is 1/32 of a return unit. All data are from one task with public schedules and one fit per objective. No validation or confirmation panel followed. The [earlier model study](../forecast/README.md) used other maps and a different timing setup.

## Decisions and Cost

The [quality matrix](../../../../measurements/samples.md) (`quality.tsv`) scores 768 decisions per method. A hit includes any tied optimum. Time columns give [median CPU times](../../../../measurements/samples.md) (`latency.tsv`) in microseconds for a single start and a batch of 32. Each call starts from fares generated on demand, with models resident and no populated tables. It includes input construction, grouping where applicable, prediction, and selection.

| Method | Regret | Hits | Regret ≥ 4 | One Start | 32 Starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Z, immediate reward | 0.693 | 499 | 30 | 0.87 | 8.03 |
| AL, immediate reward plus L | 0.462 | 562 | 14 | 6.85 | 126.76 |
| AN, scalar network | 0.475 | 555 | 15 | 40.01 | 799.21 |
| M, residual values | 0.578 | 524 | 16 | 10.64 | 190.91 |
| G, residual differences | 0.490 | 550 | 12 | 10.73 | 191.79 |
| R, relaxed penalties | 0.510 | 558 | 16 | 43.28 | 138.53 |
| Full, exact | 0 | 768 | 0 | 1,643.94 | 1,644.97 |
| Lazy, exact with bounds | 0 | 768 | 0 | 209.80 | 225.72 |

The [paired changes](../../../../measurements/samples.md) (`pairs.tsv`) compare G with the named alternative. The independent unit is the map. The tail is the average of the worst two losses on each map, filling absent losses with zero. SE denotes one standard error over 24 maps. The screen is descriptive and makes no simultaneous confidence claim.

| Control | Gain | SE | Tail | Tail Plus SE | Wins | Losses | Maps with Loss ≥ 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AL | −0.0273 | 0.0369 | 1.958 | 2.222 | 69 | 79 | 3 |
| AN | −0.0143 | 0.0643 | 2.208 | 2.423 | 100 | 107 | 4 |
| M | +0.0885 | 0.0548 | 1.938 | 2.225 | 101 | 69 | 4 |
| R | +0.0208 | 0.0625 | 2.229 | 2.510 | 103 | 98 | 4 |

G cleared the gain threshold only against M. All four tail bounds exceeded two ticks. The first worst loss against each control occurred at state 107 of map 1944370846. G chose destination 17 for 15 ticks. All four controls chose destination 20 for the optimum of 21. On that row, G scored 17 above 20 by 1.746 ticks even though the exact difference was −6. A margin error matters more near the top than across most pairs. G reduced average top-two gap error from M's 1.017 to 0.955 ticks, still above the 0.901 observed for AL. This result gives little reason to pay for the correction.

## Where the Computation Went

The [work ledger](../../../../measurements/samples.md) (`work.tsv`) counts 502 distinct continuation groups across the 24 batches. Every method except Full evaluated 24,576 immediate moves. AL, AN, M, and G each calculated 514,048 further local gains. AN used 16,064 predictions with 199,450,624 multiply-adds. Each vector model used 502 predictions with 5,783,040 multiply-adds. The 34.5-fold reduction in network arithmetic includes changing the representation and input features. M and G have identical deployment costs by construction. G's median map-level time ratios were 0.241 against AN, 0.998 against M, 1.494 against AL, 1.372 against R, and 0.851 against Lazy.

R removes the nonnegative revisit penalty from turn two onward. This gives an optimistic continuation and requires only 6,144 additional bound evaluations per map beyond the local work. Lazy uses the same sign constraint for exact pruning. For each current station, sort the 32 values before deducting the previous-station penalty. Once the best feasible value reaches the next upper bound, the rest cannot improve it. The 24 batches used 172,032 bound evaluations, 5,376 sorts, and 229,537 penalty checks. Full used 6,291,456 moves. Both solvers reproduced every exact action value. The penalty checks, sorts, local gains, and network operations have different costs.

[Training](../../../../measurements/samples.md) (`training.tsv`) shared one exact solve for 1,048,576 live states and 33,554,432 edges. Each vector loss used 65,536 scalar targets. Of these, 8,192 had a known zero residual at the last turn. Feature extraction used all live local maxima and 1,048,576 extra gain calculations. M and G used 4,096 updates over 16 passes each. The [epoch losses](../../../../measurements/samples.md) (`fit.tsv`) measure distinct objectives before each batch update. AN used eight passes, different sampling and inputs, and the same target and update counts. It took 1.459 seconds in its [original fit](../neural/training.md).

Shared preparation took 0.223 seconds. The M and G fits took 0.700 and 0.678 seconds respectively. Counting preparation, fitting G, saving, and loading gives about 0.912 seconds. As a timing illustration, at the median paired saving of 0.612 ms per 32 starts relative to an existing AN, this would take roughly 1,500 new maps to recover. Against AL, G cost more before accounting for training. No timing calculation compensates for failure on decision quality.

Each vector model has 46,592 bytes of parameters. During training the model, gradients, and two Adam moments together use 186,368 bytes. Examples use 12,320,768 bytes for inputs, two offsets, and targets on this 64-bit host. The scalar model needs 50,180 bytes. Each 32-by-32 continuation buffer needs 8,192 bytes in binary64. The exact solvers use two 1,024-element layers of 32-bit integers. These counts describe payloads and omit allocation and process overhead.

## Verification

The original run used Linux x86-64 on the shared machine [HW4](../../../../measurements/hardware.md), logical CPU 10 at niceness 15, glibc 2.44, Rust 1.101.0 with AVX2 and FMA, and Python 3.15.3. The shuffled jobs ran serially. Collection took 1.836 seconds including both fits, saving the models, and compressing the scores, plus 18.393 seconds for review. Clock results apply to this host and invocation order.

The [reviewer](check.py) independently recomputes all 65,536 sampled targets, every exact and relaxed score, and both vector models' forecasts using integer products with binary32 rounding. For AN it checks the recorded decisions and consistency across shared states. During generation it additionally recomputes all 32 scalar predictions at the first sampled start on each map. A Python 3.11 archive review took 10.5 seconds. A clean build reproduced both models and all [non-timing observations](observations.sha256), including every action score, with the same training algorithm.

The first two tests below require only source. The remaining commands reconstruct the reference and both vector models in an unused directory. Run them from the repository root in Bash.

```bash
set -euo pipefail
g=crates/bench/compare/compute/parallel/gapnet
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/gapnet-repeat.XXXXXXXX")
flags=(--edition=2024 -Copt-level=3 -Ctarget-feature=+avx2,+fma
       -Coverflow-checks=yes -Ccodegen-units=1 -Dwarnings)
python3 -BS "$g/test_review.py"
rustc "${flags[@]}" --test "$g/main.rs" -o "$w/unit"
"$w/unit" --test-threads=1
rustc "${flags[@]}" "$g/../neural/train.rs" -o "$w/scalar"
"$w/scalar" "$w/model"
rustc "${flags[@]}" "$g/main.rs" -o "$w/worker"
python3 -BS "$g/report.py" --worker "$w/worker" --weights "$w/model/stations.f32" \
  --records "$w/records" --retrained
```

For the five original files use `python3 -BS "$g/report.py" --records "$records"` with the directory containing `records.sha256`. This checks the [source](source.sha256), [archive identity](receipt.sha256), summaries, and timing decision. Fresh runs exclude elapsed times and the resulting timing and overall flags from equality checks.
