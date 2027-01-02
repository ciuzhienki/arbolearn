# Crossing Code and Timing Positions

## Question

The [first device trial](../tracking/README.md) found large speed differences on one card. An unchanged pair violated a timing control. Can [the same patch](../tracking/mask.patch) save at least 5% under both link orders while preserving every public report and bounding any cost to other modes? Keep the original result. This new trial changes the timing design and the range of tables. It must not change the patch, root rule, budgets, or cutoffs after opening any results.

## Inputs

Seal four independent 256-bit keys and the fingerprints of all [paired builds](build.md). The roles refer to the actual libraries linked in clock positions zero and one. The pair names use A for the original and B for the candidate. The [worker](../tracking/worker.rs) instead prints A for the first position X and B for the second position Y. Test AB and BA with AA and BB as interleaved controls. Run **one process at a time** on device zero. Do not inspect the results until all 32 jobs finish. [The generator](panels.py) specifies the digest inputs, reversals, and orders.

For each key, use two [game maps](../waves/world.md) with seed prefix `0x76` and eight [synthetic tables](../holes/build.md) with prefix `0x77`. Share a map, root draws, and clock order across all four library pairs. Reuse draw prefixes across sizes. Vary the order of cases by key. In each family permute the names of the pairs using all four keys. Assign those pairs by panel to positions 0132, 1203, 2310, and 3021. Each pair appears once at each job position and follows each other pair once inside that family. Alternate which family runs first across panels.

Repeat the original 30 game configurations on each map pair. They include all 18 double-precision Tracking configurations and 12 fallback checks with single-precision Tracking, UCT, or PUCT. Add the following 18 configurations. Each row gives the number of roots at the indicated budget. A dash excludes that budget. Synthetic tables test execution across layouts, including the highest mask bit, varying numbers of players, zero weights, sparse slots, and chance transitions. They do not measure policy quality.

| Layout | Width | Mode | 32 Visits | 128 Visits |
| --- | ---: | --- | ---: | ---: |
| Dense | 3 | T16 | 1 | 64 |
| Dense | 16 | T16 | 64 | 64 |
| Prefix | 8 | T16 | 64 | 1,024 |
| Holes | 16 | T16 | 1 | 64 |
| Chance | 31 | T16 | 64 | 1,024 |
| Holes | 32 | T16 | 1,024 | 1 |
| Chance | 32 | T4 | 64 | 1,024 |
| Chance | 33 | T16 | 1 | 64 |
| Holes | 16 | F16 | - | 64 |
| Chance | 31 | P16 | - | 64 |

## Identity and Work

Verify library identities, source references, and compiler arguments before collecting clocks. Freeze all eight executable hashes for the original run. Repeat the checks at the end. These checks trust the builder. A library file alone cannot establish what a static binary contains.

For each case require matching resident tree sizes and a byte comparison of complete [reports](../tracking/build.md) within each process before timing. Verify visits, finite numbers, and action bounds. Each timed [`run_actions`](../../../../../device/src/cuda/targets/search/actions.rs) submits the search and reads back the actions before returning. Every call must match its own report. Compare the recorded root, action, and column digests across all processes. Recompute root identities from the keys. The archive carries digests rather than full column arrays. The observations cannot establish identical hidden trees or guard against all compiler differences.

Report the count of root visits per second, decisions per second, transfer bytes, and the one-arm tree payload. No method pays for online neural inference. Record packing, setup submission, and first-report times separately. The first report can pay for initialization and compilation. No comparison of cold latency follows.

## Eight Calls per Block

Within a process use a four-call warmup, then eight blocks. Write X and Y for the two physical positions. Each block uses `XYYX YXXY` or its reverse, chosen by a fresh key bit. Each position occurs four times with position sums 18 and squared position sums 102 in one-based order. An additive quadratic drift cancels in the difference of means but can distort the ratio. A common multiplicative quadratic drift cancels in the ratio for fixed arm costs. Interactions, jumps, and higher powers need not cancel. Count the entire block once.

Match blocks by index within panel and configuration. Each raw time ratio is the sum of the four Y clocks divided by the sum of the four X clocks. Define nine quantities. Calls three and seven of each block follow their own library and contribute one timing per arm. Exclude the first call from this subset even if the previous block ended on the same library.

| Quantity | Definition |
| --- | --- |
| Forward F | Ratio from AB |
| Reverse R | Reciprocal ratio from BA |
| Original control U | Ratio from AA |
| Candidate control V | Ratio from BB |
| Position P | `sqrt(F/R)` |
| Effect E | `sqrt(F R)` |
| Stress H | `max(F, R, E U, E/U, E V, E/V)` |
| Repeat I | Ratio from AB using only calls three and seven |
| Repeat J | Reciprocal ratio from BA using only calls three and seven |

When timing separates into one code effect and one position multiplier, E cancels the multiplier. H charges the larger observed positional penalty in either direction, including each same-version ratio. It is a conservative sensitivity statistic. The four jobs are separate, so the matched index cannot remove changes in load between processes. Taking a maximum inflates H under noise. Even without noise a control ratio of 1.02 requires E below 0.932. The stress test can miss real improvements near 5%.

If an original call costs 12% more immediately after the candidate but all other calls cost the same, H can fall below 0.95 even with no speed gain in steady use. Both repeat ratios are one in this example. They test this specific carryover effect but lose the paired drift cancellation. More general interactions between the two versions and their positions can still mimic a code effect.

Report each panel median, the pooled median, and ordered values six and 27 of the 32 blocks. Under independent continuous signs around a common median the two-sided family bound is `48 × 9 × 2 × sum(comb(32,i), i=0..5) / 2^32 < 0.049`. This describes repeatability on the recorded machine under those assumptions. Correlation within a job or different panel medians invalidate that interpretation. It is not a bound on the error of the entire engineering decision. Four maps are insufficient to infer performance on a population of games.

## Decision Rule

For each row use exact ratios for the ordered comparisons. Apply thresholds to the unrounded statistics. Keep every row and report three separate outcomes.

- **Control.** Use [0.98, 1.02] for the pooled medians of U and V. Require both intervals and all panel medians to stay within [0.95, 1.05]. Flag violations. Report a separate warning for any panel median outside [0.98, 1.02]. A single warning does not veto the test. There are 384 panel medians based on just eight blocks each. Report both the number of warned configurations out of 48 and the number of panel medians outside that band out of 384.
- **Safety.** Require the upper endpoint and each panel median of both F and R strictly below 1.05. Report a directional slowdown if either interval lies entirely above 1.05 and all its panel medians exceed one.
- **Acceleration.** Require the upper endpoint of H, all four panel medians of H, and the pooled medians of I and J strictly below 0.95. Require all panel medians of F and R below one. Count only Tracking in double precision at widths from three through 32 as eligible. This includes cases where the worker may not reach the optimized branch often.

Require identity, no control flags, and safety for all 48 rows. Require acceleration in each game at both budgets for at least one common configuration of root cap and batch size. Require it for each synthetic layout at least once. A pass supports testing the implementation in the device crate. It does not authorize changing an algorithm or enabling a new numerical approximation. A control flag keeps the timing question open even if both orders show savings. Do not delete a failing width or rerun the screen to clear a flag.
