# When Does the Pilot Justify a Depth Limit?

**The two-depth rule failed its test.** On Contracts it saved 61% of recurrent rows but raised mean regret against unrestricted search. It found no advantage over freezing the same number of roots at random. Keep unrestricted depth as the default.

In the [single-tree experiment](resume.md), freezing after eight visits erased 313 of 401 improvements on Contracts. That comparison used a separate eight-visit search to label improvements. Its allocation schedule can differ from the first eight visits of a 128-visit search. This test compares every arm to the **same prefix** of the longer schedule.

## Hypothesis

Each contract starts with a zero reward. Its first value comes from a fitted critic. Only the next transition reveals the recurrent model's fitted reward, and every subsequent step on that branch reuses this reward. A shallow search can rank actions before the second estimate has had much influence. More visits can improve that ranking without supplying any additional independent samples.

The hypothesis is that a cap preferentially erases useful changes when the second estimate is missing or the first two estimates give overlapping ranges for the best action and a rival. If so, a controller that keeps those searches open should incur less regret on Contracts than freezing a random subset of the same size. A second comparison asks whether the ranges add anything after accounting for menu width and availability of evidence.

## Decision Rule Fixed Before Evaluation

1. Apply the existing [menu and prior calibration](README.md). Take a singleton directly. Otherwise start one 128-visit halving search and pause it after eight completed visits.
2. Keep searching without a cap if any allowed action lacks a visit, even when its prior is zero. Also keep searching if a positive-discount transition to a live prediction lacks a completed outgoing visit. True terminal payoffs and zero-discount edges need no continuation.
3. Compute the first and second transition returns for each action with a single call to `revalue_many`. Use the stored prediction at each boundary. The second return replaces the first prediction with a visit-weighted continuation at decisions, or a probability-weighted mean conditional on the covered outcomes at chance nodes. Count each chance edge as one transition. Preserve every reward and discount.
4. For the action leading at depth one, take the lower of its two returns. For all competitors, take the largest of their upper endpoints. Move the first number down and the second up by one representable floating-point step. Freeze at the deepest resolved pilot node only when the first number still exceeds the second. Otherwise leave the depth unrestricted. Complete the original 128 visits in either case.

These ranges describe observed changes. They have no statistical coverage guarantee. Partial chance coverage, shared model errors, and delayed rewards can all make apparently stable rankings wrong. Freezing constrains expansion. It does not force the pilot leader to win.

## Controls and Costs

Use 32 new fits for each of FrozenLake, CliffWalking, and Contracts. The base seed is `0x6761_7465_0000_0000 + task * 1000000 + stream * 4096` for tasks numbered 0 through 2. Fit prior trust at offsets 0--63 and menu calibration at 256--382. Evaluate every root at offsets 1024--1151. Each decision uses only its pilot tree after calibration. Ground truth enters the regret calculation after the controller and both independent controls finish.

Record the prefix, unlimited depth, unconditional freeze, and selective freeze. The selected run must match its corresponding independent control in action, visits, recurrent rows, and depth on every root. A forced action needs no inference after the common menu construction. Other roots share one initial prediction in the experiment. Each arm pays for its own recurrent rows including its prefix. The selective run scans the root edges and, when eligible, replays up to two transitions using two columns on at most eight visited edges. Freezing additionally walks the pilot tree. The control runs and logging are experimental costs. Row counts omit CPU work, allocation, and elapsed time.

Compute three random controls analytically from the paired potential outcomes. They are retrospective diagnostics. The controller never reads their results.

* Within each fit, randomly freeze exactly as many non-singleton roots as the controller. With `m` freezes among `n` eligible roots, the expected increase over full search is `m/n` times the sum of their freeze penalties. Divide by all 128 test roots. Apply the same calculation to row savings.
* Repeat within each fit and menu width, separately for roots with enough evidence to compare ranges and those without it. This isolates the additional contribution of the separation test.
* Match expected recurrent rows within a fit by freezing independently with probability equal to the ratio of selective to unconditional savings. Omit this comparison for a task if any fit has a denominator of zero or less or an infeasible probability.

Count action changes and wins, ties, and losses at tolerance `1e-9`. Report the mean paired regret difference and one standard error over 32 fit means. Negative favors the first method. Treat the hypothesis as supported only if the upper end of the two-standard-error range for selective minus random freezing on Contracts is below zero and selective freezing saves recurrent rows over full search. Require the same sign check against the conditional random control before attributing an advantage to the ranges. Report all tasks and large losses even if the hypothesis fails.

## Results

All 12,288 selective runs matched the independently executed control they chose. The first three columns report mean recurrent rows per root. The last two give paired changes in regret relative to unrestricted search.

| Task | Full | Always Freeze | Selective | Always − Full | Selective − Full |
| --- | ---: | ---: | ---: | ---: | ---: |
| FrozenLake | 86.70 | 11.76 | 52.23 | −0.000392 ± 0.000143 | +0.000028 ± 0.000063 |
| CliffWalking | 69.11 | 8.10 | 39.95 | −0.002901 ± 0.000422 | −0.001344 ± 0.000337 |
| Contracts | 85.91 | 5.63 | 33.49 | +0.015988 ± 0.004653 | +0.011962 ± 0.004129 |

The apparent improvement over full search on CliffWalking also appears under random freezing. The table below subtracts each random control's expected regret from the selective controller's regret. After matching width and evidence availability, every two-standard-error range lies above zero. These are per-task comparisons.

| Task | Same Number Frozen | Also Match Width and Evidence | Same Expected Rows |
| --- | ---: | ---: | ---: |
| FrozenLake | +0.000216 ± 0.000078 | +0.000267 ± 0.000065 | +0.000207 ± 0.000077 |
| CliffWalking | +0.000057 ± 0.000198 | +0.000473 ± 0.000132 | +0.000057 ± 0.000197 |
| Contracts | +0.001196 ± 0.002227 | +0.005381 ± 0.002040 | +0.001187 ± 0.002226 |

On Contracts, 1,347 singletons required no search. All other roots covered every candidate once. The 98 roots without a second observation for every action all had menus of size five or six. Eight visits cannot cover each of those actions twice. Keeping their searches open avoided 19 lost improvements and retained 9 harmful changes. But freezing the **1,793 separated roots** erased 219 improvements and 194 harmful changes. These roots accounted for most of the useful changes lost to unconditional freezing. The 858 overlapping roots accounted for only 22 erased improvements and 25 erased losses. All counts compare the final action to the eight-visit prefix in the same schedule.

### How a Stable Ranking Reversed

The worst Contracts loss occurred at stream 12, offset 40, seed `7449363235790080168`. The pilot reached depth three. Its two return ranges were separated by 0.39375. Freezing spent nine recurrent rows and chose action 5. Full search spent 128 rows, reached depth 54 and chose action 7, reducing regret by 3.434238.

Write `c` for the reward rate in the critic fit and `p` for the independently fitted recurrent reward. With discount 0.9, the direct return after `h` transitions on a contract is `9 × (p + 0.9^(h−1) × (c − p))`, up to critic solver tolerance. The second return gives the recurrent estimate only 10% of the weight. The pilot therefore compares two estimates heavily influenced by the same critic. Reusing a fixed reward moves the ranking gradually even when both early comparisons agree.

| Action | Critic Rate | Recurrent Rate | Depth 1 | Depth 2 | Depth 4 | Depth 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 12/16 | 11/16 | 6.7500 | 6.6938 | 6.5976 | 6.5566 |
| 7 | 11/16 | 13/16 | 6.1875 | 6.3000 | 6.4924 | 6.5744 |

The [regression test](../../../../examples/budget/adaptation/depth/gate.rs) replays these returns on the full tree for horizons one through five. The direct returns first cross at depth five. Search itself mixes predictions from multiple depths, so its recommendation can change later. The crossing is a diagnostic of this failure. It does not establish a universal replacement depth.

### Individual Failures

All columns below compare selective with unrestricted search. The largest loss is identified by stream and test offset.

| Task | Frozen Roots | Action Changes | Wins | Losses | Worst Loss | Case |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| FrozenLake | 1,604 | 95 | 34 | 56 | 0.089885 | 16, 32 |
| CliffWalking | 1,061 | 236 | 175 | 60 | 0.811708 | 4, 36 |
| Contracts | 1,793 | 413 | 194 | 219 | 3.434238 | 12, 40 |

## Reproduce

Run the [experiment](../../../../examples/budget/adaptation/depth/gate.rs) and [checker](gate.py) from the repository root. The [index](../../../../crates/bench/measurements/index.md#budget-menus) includes all 1,871 disagreements among the four actions, including 49 cases where all four regrets tied. Its last two columns give signed regret changes. The Rust replay checks both changes, the gate reason, and all four actions. Offsets are relative to the test split. Use `--write-index` only when regenerating the index from a complete run.

```sh
cargo test --locked --release --example budget gate_ -- --test-threads=1
cargo test --locked --release --example budget gate_depth_panel -- --ignored --nocapture --test-threads=1 > target/gate.log
python3 -BS docs/performance/budget/menus/gate.py target/gate.log
cargo test --locked --release --example budget replay_gate_disagreements -- --ignored
```
