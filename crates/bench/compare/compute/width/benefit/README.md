# When Does Search Earn Its Cost?

Predicting the gain from search helped decide **where** to spend a fixed budget. It did not establish **whether** to spend it. Neither learned policy met all the [registered criteria](protocol.md#falsification) on either continuing task. Keep this controller experimental.

## Targeting and Savings

The exact-spend controller assigns zero, half, one, or two times the usual visit budget to each of eight roots. The assignment and its cyclic shift spend the same visits at the same levels. The fixed anchor spends the usual budget on every root. Every pool on these two tasks matched actual model calls across these three policies. This guarantee excludes savings and depth-limited controls. The table reports blind mean regret. Lower is better. The last column uses 68-test Holm correction against the shift.

| Task | Visits | Zero Search | Anchor | Shift | Learned | Adjusted Probability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contracts | 32 | 0.14629 | 0.11038 | 0.11703 | 0.10831 | `6.25e-49` |
| Contracts | 128 | 0.14629 | 0.10987 | 0.11591 | 0.10915 | `4.28e-38` |
| Inventory | 32 | 0.010192 | 0.010536 | 0.010512 | 0.010184 | `2.10e-5` |
| Inventory | 128 | 0.010192 | 0.010614 | 0.010554 | 0.010257 | `0.000321` |

The learned assignment beat the shift and the same optimization using a fixed curve in all four comparisons. Against the anchor, the improvement on contracts at 32 visits was 0.00207, with a marginal 95% interval of 0.00121 to 0.00294. At 128 visits the adjusted probability was 0.410. Uniform 64 visits were already competitive. Doubling that budget and targeting it reduced mean regret by just 0.000109, with an interval spanning −0.00058 to 0.00080 and adjusted probability 1. The shift always sends each budget to another root. Its contrast can exceed the advantage over a random permutation that allows unchanged assignments.

On inventory the reductions against the anchor were 0.000351 and 0.000358. Neither budget beat zero search. The 128-visit comparison with the disagreement rule also failed after correction (0.103). Predicting no gain had lower root mean squared error at every inventory level.

The savings controller used 2.67 more rows per contract than uniform sixteen visits at the smaller budget. At the larger budget it failed to establish acceptable regret against uniform 64 visits (0.195). It increased regret against the anchor by 0.00261 and 0.00322, within the 0.005 allowance, but failed the severe-loss requirement against every control at both budgets.

On inventory the savings controller reduced mean model rows from 33 to 2.16 and from 129 to 3.20. It met the cost and regret requirements against the anchor, the original tuned winner, and uniform half budgets. It did not improve significantly over the single initial prediction or the fixed curve at matching spend. At 32 visits the single prediction cost one row and reduced regret by 0.0000021 relative to savings. Adjusted probabilities against shifting the savings assignment were 1 and 0.018, respectively. At 128 visits the severe-loss upper limit against the anchor barely cleared the threshold at 4.974% (72 affected pools). On the cliff it skipped search on all 1,536 roots at both budgets. On the larger lake even the savings controller had higher average regret than zero search at both budgets.

The comparison did not match elapsed time. Assignment and zero search preceded the shuffled paid searches, so cache effects may influence their timings. Measured component times averaged 24.75 and 165.61 microseconds per contract for the anchor at 32 and 128 visits, respectively. The learned allocation took 29.04 and 225.69. The original tuned inventory policy with a depth cap at 32 visits used 31.91 rows per root against 33 for the learned assignment. Only 191 of 2,048 pools matched actual calls there. On inventory at 128 visits the savings policy took about 6.00 microseconds by the same measure. Zero search took 0.45.

## Where Skipping Failed

At 32 visits the learned assignment on contracts lost severely to the anchor 410 times in 401 of 8,192 pools. The observed 4.90% fell below 5%, but the simultaneous upper limit of **5.68%** could not establish safety. All eight risk comparisons failed. Against the original tuned policy and zero search even the observations exceeded 5%, with 953 pools (11.63%, upper limit 12.78%) and 1,137 pools (13.88%, upper limit 15.11%), respectively.

In panel A, pool 2,687, slot 2, it forecast negative gains for all three paid levels and skipped search. Offer 25 paid 4.913 in expected return. Every paid level chose offer 18 for 7.973. On inventory in panel A, pool 757, slot 2, it skipped search at stock 22 and ordered six units. All paid levels ordered zero and gained 0.105. For savings, an error at one root can consume the entire pool's regret allowance. The [minimum-budget study](../floor/README.md) tests protection on new contracts.

Ties affected 26,753 of 65,536 blind contract roots. Taking the first maximum instead of a seeded uniform draw changed zero-search regret from 0.14629 to 0.14455. The paid searches used the planner's stable ordering. In a descriptive [post hoc replay](../replay.py), we kept the fitted regressions and budgets fixed and applied the first-maximum rule only to skipped decisions. The learned assignment's regret changed from 0.108310 to 0.108313 at 32 visits and from 0.109151 to 0.109004 at 128. Using the first maximum as the baseline for gain labels also changed root mean squared errors across the six paid levels. They ranged from 0.235 to 0.252 with stable ties and from 0.256 to 0.273 with random ties. This does not assess fitting with a different tie rule.

## What Was Frozen

All decisions at one root use the same empirical dynamics, critic, and two forecasts. The mean forecast determines the prior. Zero-search ties use one shared uniform draw from the root seed. The first tied action is a separate sensitivity check. The [anchor table](../../../../measurements/samples.md) (`anchors.tsv`) removes duplicate development action profiles before selecting unrestricted fixed policies. The original winners, including shallow horizons, remain separate controls. The [protocol](protocol.md) specifies the independent seeds, budgets, false positive control, and upper risk limit.

The [registration](../../../../measurements/samples.md) (`registration.json`) binds the Rust and collection sources, shared task definitions, anchors, and [revealed seed salts](../../../../measurements/samples.md) (`seeds.json`). The hashes verify content without independently dating the freeze. These salts are protocol data supplied with the sources. The raw archive uses the same derived seeds. The [analysis lock](../../../../measurements/samples.md) (`frozen.json`) covers the fitting and reporting programs. The [fitted coefficients](../../../../measurements/samples.md) (`coefficients.tsv`) use one row per task and budget. Each group of seven gives an intercept and six slopes in raw feature units for a half, full, or double budget. The controller fit uses 512 development decisions per task and 24 small linear systems in total. Each regression permits negative returns from additional search. The 168 double-precision weights take 1,344 bytes before container overhead.

## Tables and Costs

- The [decision matrix](../../../../measurements/samples.md) (`matrix.tsv`) reports validation and blind outcomes. `admitted` and `tried` count roots where a qualifying optimum entered the search menu or received a visit. Roots with zero visits have no search menu. `hits` includes them. Total rows include an initial prediction on every root. `expired` counts unused visits. `depth` averages maximum recurrent depth. `search_us` sums measured component times per root. `planner_us` adds the cost of choosing the allocation. Their sum estimates latency without repeated diagnostic searches. The `first`, rotated, and matched-spend controls reuse an existing choice or schedule and give no independent end-to-end timing.
- The [paired comparisons](../../../../measurements/samples.md) (`paired.tsv`) use positive differences for higher regret or more rows. `matched` counts pools with identical row counts. Panel means appear separately. The marginal intervals and corrected probabilities use the independent pool as the unit. `tolerance` marks tests for acceptable regret. `affected` counts pools with a severe loss. The upper probability limits cover 56 comparisons simultaneously on the continuing tasks. Holm tests and risk limits each control their own 5% family. At 128 visits the anchor and tuned controls coincide on both tasks. Grid limits and the static schedule in the matrix are descriptive. The final identification fields give the largest loss in each row. A printed zero probability can reflect floating-point underflow.
- The [forecast check](../../../../measurements/samples.md) (`calibration.tsv`) compares predicted and observed gains for each paid level. `zero_rmse` gives the error of always predicting no change. The [resource table](../../../../measurements/samples.md) (`costs.tsv`) counts each distinct diagnostic search once, including validation. The primary recordings cover 1,528,064 decisions and 119,168,226 model rows. The [earlier study](../../../../measurements/samples.md) (`../costs.tsv`) gives the separate cost of anchor selection. The clocks exclude serialization, compression, and transfer.

## Reproduce

The [ordinary tests](test_benefit.py) use no archive. For fresh trials start in the [registered source copy](../../../../measurements/README.md). The collector uses locked local Rust libraries and the Python standard library. This sequence refits the controller and runs every panel directly from the sources. Check that the fit matches the frozen coefficients before continuing. The final command verifies the calibration, decision matrix, and comparisons on one architecture.

```sh
study=crates/bench/compare/compute/width/benefit
mkdir -p archives/lab
work=$(mktemp -d archives/lab/benefit.XXXXXXXX)
python3 -BS "$study/test_benefit.py"
python3 -BS "$study/compile.py" --work "$work" --check
python3 -BS "$study/compile.py" --work "$work"
python3 -BS "$study/run.py" --program "$work/benefit-run" --workers 3 \
  --panel dev --out "$work/dev.tsv.gz"
python3 -BS "$study/fit.py" --input "$work/dev.tsv.gz" > "$work/coefficients.tsv"
diff -u "$study/coefficients.tsv" "$work/coefficients.tsv"
for panel in validation blind-a blind-b
do
  python3 -BS "$study/run.py" --program "$work/benefit-run" --workers 3 \
    --panel "$panel" --out "$work/$panel.tsv.gz"
done
python3 -BS "$study/../replay.py" --panels "$work" --benefit
```

For the offline audit, let `records` name the width archive directory. The first check independently reconstructs the fixed anchors from its development and validation panels. The second verifies the [record digests](records.sha256), refits the weights, checks the reference labels and allocation, and regenerates the tables. The optional last command compares a new panel with the saved outcomes while ignoring clocks.

```sh
python3 -BS "$study/anchors.py" --records "$records" | diff -u "$study/anchors.tsv" -
python3 -BS "$study/review.py" --records "$records/benefit"
python3 -BS "$study/review.py" --records "$records/benefit" \
  --repeat dev "$work/dev.tsv.gz"
```

The primary run used four AArch64 workers on [HW1](../../../../measurements/hardware.md) cores. Three x86-64 workers on [HW4](../../../../measurements/hardware.md) repeated development and validation. Non-timing fields matched. Each worker ran synchronous single-row searches. CPU sharing with compression and transfer can change timings. Both builds used Rust 1.101.0 and `rustc -O` with locked release libraries. The `--arm` build used Zig 0.17.1 targeting Linux with glibc 2.31.
