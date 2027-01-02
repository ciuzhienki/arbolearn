# Pay for the Search That Sets the Depth

Limiting a search to the depth reached in eight visits removed **599 of 683 budget losses** in the [original replay](README.md). Applying the same rule to every root also erased **492 of 980 gains**. Among the 10,625 previous ties there were 121 new gains and 18 new losses. The changes compare each final decision with stopping at eight visits. The effect on average regret depended on the task.

## Match Both Costs

Keep the [candidate mask and calibration](README.md) fixed for each root. An eight-visit pilot measures maximum depth in recurrent edges, including chance edges. The search at this horizon uses the model prediction at the boundary. Each new tree shares the initial prediction. A singleton plays directly after the common one-step forecast.

* For the diagnostic, charge both arms the pilot plus a fresh 128-visit search. Only one search uses the pilot depth. Both cost up to 136 visits. In the original panel every long tree was at least as deep as its pilot, so this rule reproduces the earlier cap without looking at the long tree.
* Under a hard 128-visit ceiling, compare an unrestricted search with the pilot plus **120** capped visits. Run a separate control with the same restart and no cap. Halving schedules depend on the total budget. A fresh eight-visit search can allocate visits differently from the first eight visits of the larger tree.

Use streams 0 through 31 for discovery. Repeat the fixed comparisons on streams 32 through 63 for confirmation. Both panels contain 4,096 roots per task. Measure regret against the optimal continuation after choosing the action. Lower is better. Count ties within `1e-9`. Report one standard error across the 32 paired fit means.

## Confirm on New Fits

The first two columns compare capped and unrestricted searches at the same visit limit after both pay for the pilot. The next column compares the paid 8 + 120 procedure against the original 128. The last column counts mean recurrent predictions per root, including the pilot where used. Repeated visits to a cached leaf cost no model call.

| Task | Cap at 8 + 128 | Cap at 8 + 120 | Paid vs. Original | Original → Paid Rows |
| --- | ---: | ---: | ---: | ---: |
| FrozenLake | −0.000623 ± 0.000133 | −0.000635 ± 0.000143 | −0.000623 ± 0.000133 | 86.91 → 19.04 |
| CliffWalking | +0.00637 ± 0.00801 | +0.00647 ± 0.00800 | +0.00644 ± 0.00801 | 67.50 → 12.83 |
| Contracts | +0.01812 ± 0.00458 | +0.01856 ± 0.00471 | +0.01856 ± 0.00471 | 87.75 → 12.35 |

On CliffWalking the paid search improved 404 roots and hurt 131. One loss at seed `7882828171573343898` cost 33.017. The pilot reached depth three and chose action 2. Both capped trees kept that choice. The unrestricted tree reached depth eight and chose action 0. Omitting its entire fit would change the mean to −0.00156. The table retains all fits.

On Contracts the paid search closed 216 of 246 losses but erased 269 of 392 gains. Every previous tie remained a tie. The unrestricted restart made the same decisions as the original 128 visits. The depth limit removed useful continuation as well as harmful continuation.

## Select a Controller Before Testing

Each fit used another 128 validation roots at offsets 512 through 639. Use an independent verifier to compare average paired returns for stopping at eight and for the paid search against the unrestricted 128. Keep the unrestricted controller unless an alternative improves that average. Prefer stopping on a positive tie. Freeze the choice before using any test roots. Both alternatives share the pilot and the same independent verifier labels.

| Task | Stop / Full / Paid Fits | Change from Full | Validation Rows per Fit | Decisions to Recover Rows |
| --- | ---: | ---: | ---: | ---: |
| FrozenLake | 0 / 12 / 20 | −0.000424 ± 0.000117 | 13,474.6 | 315 |
| CliffWalking | 6 / 8 / 18 | +0.00667 ± 0.00800 | 10,017.2 | 236 |
| Contracts | 1 / 16 / 15 | +0.01320 ± 0.00428 | 12,766.5 | 340 |

The last column divides mean extra recurrent rows by mean savings per decision against full search and rounds up. It excludes initial predictions, fresh samples, and elapsed time. The [sampling rule](../../../../examples/budget/tasks.rs) needs 16 observations per modeled row for each of three independent fits. The additional validation data per stream total 270,336 transitions on FrozenLake, 909,312 on CliffWalking, or 49,152 binary outcomes on Contracts. Fresh seeds can repeat a grid state. These are new model fits on the same tasks. The verifier can rank the alternatives incorrectly. Neither the paid rule nor the selector warrants a general default.

The [single-tree follow-up](resume.md) keeps the first eight visits, with a separate control for the pilot schedule.

## Reproduce

Run the [experiment](../../../../examples/budget/adaptation/depth.rs) and [analysis](depth.py) from the repository root. The [index](../../../../crates/bench/measurements/index.md#budget-menus) keeps all 3,822 roots where any action differs across controllers, including tied returns. Add `1024 + offset` to the stream base in the [menu protocol](README.md) to reconstruct a seed. Columns record action slots. The unrestricted 8 + 128 diagnostic shares its action with `full`.

```sh
cargo test --locked --release --example budget depth_changes_in_both_directions -- --ignored
cargo test --locked --release --example budget paid_depth_panel -- --ignored --nocapture --test-threads=1 > depth.log
python3 -BS docs/performance/budget/menus/depth.py depth.log
```
