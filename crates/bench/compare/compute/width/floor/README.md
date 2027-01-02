# A Minimum Search Budget for Contract Decisions

Against a **specific two-candidate anchor**, the protected allocation had lower mean regret than the anchor and fewer severe regressions than the original allocation. All three [registered tests](protocol.md) passed. The protected method cost more time than the anchor and still suffered large losses against other fixed policies. Keep the method experimental.

## What Changed

We reused the [earlier gain predictor](../benefit/README.md) without refitting. Every pool has eight new contract menus and 256 visits. The protected method can move sixteen visits from each of two menus to a third only when the total predicted gain increases. Each menu receives 16, 32, or 64 visits. The previous method could skip search. The anchor always spends 32. All three use 264 model calls including eight initial forecasts.

The [primary tests](../../../../measurements/samples.md) (`tests.tsv`) compare both allocations to the same anchor. A severe event means at least one menu lost more than 0.5 in exact expected return relative to that anchor. Both independent panels met the directional requirements. Only the pooled tests determine significance, with Bonferroni correction for three tests.

- Mean regret fell by 0.002287 relative to the anchor. The corrected interval for the reduction was 0.001396 to 0.003178, with adjusted `p = 2.42e-9`.
- Severe losses affected 265 of 8,192 pools (3.23%). The corrected upper bound of 3.68% cleared the 5% threshold.
- The original allocation affected 401 pools. Protection removed 188 severe events and introduced 52. The exact paired test gave adjusted `p = 4.37e-19`.

The original allocation had slightly lower mean regret than the protected one. Their difference of 0.000287 had a marginal 95% interval of −0.000321 to 0.000895. The 5% threshold applies only to the registered anchor. The [descriptive comparisons](../../../../measurements/samples.md) (`paired.tsv`) count the following losses against each alternative directly. A shift moves each budget to a neighboring menu.

| Policy | Mean Regret | Pools Where Protection Lost Severely | Rows per Pool | Mean Microseconds per Batch |
| --- | ---: | ---: | ---: | ---: |
| Protected | 0.107451 | N/A | 264 | 204.04 |
| Original | 0.107164 | 233 | 264 | 208.52 |
| Shifted protected | 0.112549 | 319 | 264 | 203.26 |
| Shifted original | 0.116788 | 492 | 264 | 208.78 |
| Two candidates, 32 visits | 0.109738 | 265 | 264 | 178.68 |
| Eight candidates, 32 visits | 0.121734 | 854 | 264 | 185.51 |
| Two candidates, 16 visits | 0.117355 | 244 | 136 | 94.96 |
| Zero search | 0.145868 | 1,232 | 8 | 2.44 |

Against the original tuned eight-candidate policy, 10.42% of pools still saw a severe loss. Against zero search the rate was 15.04%. The original allocation skipped menu 2 in pool 145 of blind panel B and chose offer 2 for 6.387. Sixteen visits recovered the anchor's choice of offer 23 for 8.494. Giving 64 visits to menu 7 of pool 2,125 in panel B switched the decision from offer 11 to 5 and lost 1.687. More search can also hurt.

The protected allocation also produced fewer large gains. In a descriptive recount, 371 pools contained an improvement over the anchor above 0.5, compared with 536 for the original allocation. Some pools can contain both gains and losses. Restricting attention to menus assigned a budget other than 32 leaves 269 severe losses in 32,568 protected decisions and 414 in 35,196 original decisions. These subsets differ. The primary test measures regressions against one reference on pools of eight menus. It gives no guarantee about absolute risk or larger pools.

## Cost and Scope

The protected batch took 25.36 microseconds longer than the anchor on average (14.2%). It finished faster in 81 pools. The descriptive 95% interval for the extra time was 25.18 to 25.54 microseconds, using blocks of sixteen consecutive pools. Timings include scheduling and all eight recommendations. They exclude the shared model fits, scoring, and logging. Each shifted control recomputed its schedule. The shifted protected batch averaged 0.78 microseconds less than the protected batch. Rotation balanced positions, but each method had only two possible predecessors inside each block. Cache state or budget order could contribute to that small difference.

The [cost table](../../../../measurements/samples.md) (`costs.tsv`) reports visits, model rows, menu counts by budget, and time per batch. Across policies there were 524,288 decisions, 13,631,488 visits, and 14,155,776 rows. All policies shared 100,663,296 fitting observations and 31.80 seconds of fitting. Count these shared columns once. The collection used the pinned machine [HW1](../../../../measurements/hardware.md) core for both panels in one 59.32-second run. Results concern one generator and one budget. These comparisons do not establish an advantage at equal elapsed time.

## Reproduce

Use Python 3.11 or later and the [registered source copy](../../../../measurements/README.md). The small tests require no records. The [registration](../../../../measurements/samples.md) (`registration.json`) binds the protocol, sources, and [revealed salts](../../../../measurements/samples.md) (`seeds.json`). These commands regenerate the jobs and decisions without an archive. They require the locked Rust libraries in the local Cargo cache.

```sh
study=crates/bench/compare/compute/width/floor
mkdir -p archives/lab
work=$(mktemp -d archives/lab/floor.XXXXXXXX)
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
python3 -BS "$study/test_floor.py"
python3 -BS "$study/test_repeat.py"
python3 -BS "$study/build.py" --work "$work" --check
python3 -BS "$study/build.py" --work "$work"
python3 -BS "$study/review.py" --jobs > "$work/jobs.tsv"
"$work/floor-run" < "$work/jobs.tsv" > "$work/panels.tsv"
gzip -n -5 "$work/panels.tsv"
python3 -BS "$study/repeat.py" --fresh "$work/panels.tsv.gz"
```

The recorded worker used Rust 1.101.0 with `rustc -O` and release libraries. The build inherits the caller's environment. Clear external compiler overrides before collecting. The optional `--arm` build links `floor-arm` with Zig 0.17.1 for AArch64 Linux and glibc 2.31. Fresh runs compare all summary fields except timings and the count of faster batches. The [replay checker](repeat.py) also reports the joint test decision, large gains, and rounding differences within the registered tolerance. All 196,608 integer predictions in the original archive matched independent rounding exactly.

**Replay correction.** The frozen `review.py --fresh` compares one timing field, `delta_us`, and omits `shared_draws`. Use `repeat.py --fresh` for new measurements. It keeps the registered analysis and selects fields by name. The original registration, full archive check, and numerical results are unchanged.

For the full audit let `records` name the restored width archive directory. The reader checks the [digest](records.sha256), reconstructs all menus, enumerates all 589 protected assignments per pool, checks the previous assignment by suffix optimization, and reproduces the tables including clocks. It also regenerates the critic samples in the first pool of each panel. For paid searches it checks membership in the candidate set and consistency under identical budgets and widths. Replaying the search trees requires the Rust worker.

```sh
python3 -BS "$study/review.py" --records "$records/floor"
```
