# Keep the Pilot in the Tree

The earlier [depth experiment](depth.md) paid for a separate pilot. This experiment asks whether a single search can set its own bootstrap depth while retaining the pilot visits, the candidate set, and the allocation schedule. A depth cap can still erase useful decisions, so the unrestricted search remains the default.

## Protocol

Fix these checks before running the new fits.

* Fit the [same menus and prior trust](README.md) on FrozenLake, CliffWalking, and Contracts, numbered 0 to 2. Use 32 new streams per task. The base seed is `0x7273_6d65_0000_0000 + task * 1000000 + stream * 4096`. Trust uses offsets 0 through 63. Menu calibration uses 256 through 382. Evaluate every root at offsets 1024 through 1151. Average within each stream before computing the task mean and its standard error. Count failures on all roots, including ties.
* Compare stopping after eight visits, full search at 128, restarting for 120 visits at the pilot depth, and freezing a 128-visit search after its first eight visits. Halving sees the whole budget at the start of each search. Charge the restart both trees. A one-action mask requires no visits or model calls.
* As diagnostics, restart at the pilot depth for 128 further visits and run a separate 128-visit search with the frozen depth known in advance. The latter must match the resumed tree in action, visits, recurrent rows, and depth. When the two pilot schedules reach the same depth, both diagnostics must also match. Neither diagnostic enters the controller.
* Measure the change in regret relative to full search. Negative values indicate improvement. Track recurrent rows separately from logical visits. Compare the resumed search to the restart on both measures. Count every action reversal and every loss exceeding `1e-9`. Keep the full case identity for disagreements. Check the two-standard-error range per task before suggesting a default. No performance claim follows from a lower row count alone.

## Recurrent Work and Decision Quality

The resumed tree matched its fixed-depth control on all 12,288 roots. Each task used 4,096 roots. The first three columns count mean recurrent predictions per root. A cached leaf still counts as a visit. Singleton masks accounted for 754, 1,911, and 1,355 roots respectively. The last two columns give paired differences in regret and one standard error across 32 fits.

| Task | Full | Restart | Resume | Resume − Full | Resume − Restart |
| --- | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 85.63 | 18.87 | 11.59 | −0.000292 ± 0.000153 | −0.000048 ± 0.000043 |
| CliffWalking | 68.01 | 12.68 | 7.85 | −0.002731 ± 0.000432 | −0.000012 ± 0.000098 |
| Contracts | 85.66 | 12.04 | 5.62 | +0.028608 ± 0.006560 | +0.007333 ± 0.001630 |

Freezing the frontier changed 272, 558, and 542 actions relative to full search. Regret increased on 129, 110, and 314 roots. The counts include every fit. The two-standard-error range covers zero on FrozenLake. It favors freezing on CliffWalking, where the separate [pilot experiment](depth.md) also found an occasional large loss. On Contracts it favors full search. The savings alone cannot justify a default cap.

### Separate the Schedule from the Depth

Halving can spread the first eight visits more widely when the total budget is 128. On Contracts, the initial search inside the longer schedule reached a shallower level than the separate eight-visit pilot on 1,272 roots. Of the 39 actions that differed between resume and restart, 38 had a different pilot depth. Holding the main budget at 128 and changing only the depth from the separate pilot to the internal one raised regret by 0.008252 ± 0.001680. Restarting without a cap for 120 visits gave the same action as unrestricted search on every Contracts root.

This is a loss of useful continuation. Relative to stopping at eight, unrestricted search improved 401 Contracts roots and harmed 248. Freezing turned 313 of the improvements into ties. It also turned 226 of the losses into ties. Counting the recoveries alone would give the wrong recommendation.

The [two-depth follow-up](gate.md) tests whether to freeze only some roots. It compares the rule with random freezing at matched coverage, evidence availability, and expected cost.

## Reproduce

Run the [experiment](../../../../examples/budget/adaptation/depth.rs) from the repository root. The [checker](resume.py) validates the arm order, coverage, accounting, and [action index](../../../../crates/bench/measurements/index.md#budget-menus). Its offsets start at zero within the test split. The Rust replay refits all indexed cases, including action changes that leave regret unchanged.

```sh
cargo test --release --example budget resume_depth_panel -- --ignored --nocapture --test-threads=1 > target/resume.log
python3 docs/performance/budget/menus/resume.py target/resume.log
cargo test --release --example budget replay_resume_disagreements -- --ignored
```
