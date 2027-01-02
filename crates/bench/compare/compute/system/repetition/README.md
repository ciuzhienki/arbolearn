# Repeated Inputs in One CPU Fit

On one Arm CPU, two actions per live state were enough for a clear gain in a 384-update FrozenLake fit. With one action per state the cache took less time in all 32 pairs against the cursor, but the lower simultaneous limit fell short of the required ratio of 1.05. At two and four actions per state, indexing with fresh target evaluation already cleared that margin. No batch established a gain above that margin from retaining target predictions alone.

The [earlier comparison](../README.md) evaluated two changes together. This follow-up compares three implementations with one [additional control](build.py). The original `cursor` evaluates the sampled rows. The `fresh` path first indexes identical input features and computes all four scores per distinct feature on every update. The `cache` path checks target weights bit for bit and reuses target scores until the weights change. Compare cursor with fresh for the joint effect of indexing and dense evaluation. Compare fresh with cache to measure the implementation of target reuse, including those checks and a saved weight copy.

## Paired Fit Times

Each entry gives the median of 32 paired wall time ratios and its simultaneous limits. Ratios above one favor the denominator. The [analysis](review.py) controls all 14 comparisons together, including a second run of the original cursor at every batch. Both blind panel medians and the lower limit must exceed 1.05 for a gain. The [full results](../../../../measurements/samples.md) (`summary.tsv`) include the panel and order splits, counts of slower fits, worst ratios, and decisions.

| Rows per Update | Cursor / Cache | Cursor / Fresh | Fresh / Cache |
| ---: | ---: | ---: | ---: |
| 10 | 1.0001 [0.9896, 1.0130] | Fallback | Fallback |
| 11 | 1.0593 [1.0417, 1.0700] | 1.0152 [1.0008, 1.0285] | 1.0400 [1.0245, 1.0579] |
| 22 | 1.2566 [1.2316, 1.2671] | 1.2111 [1.2014, 1.2258] | 1.0333 [1.0199, 1.0492] |
| 44 | 1.4771 [1.4635, 1.4979] | 1.4448 [1.4219, 1.4706] | 1.0219 [1.0086, 1.0379] |

At batch 10, both indexed paths fell back. The first ratio measures a cursor fit with the cost of an abandoned index in the denominator. At batch 11, both cursor / cache and fresh / cache remain **unresolved** against 1.05. Their intervals allow gains above or below that threshold. At 22 and 44 the intervals for fresh / cache stayed inside the practical band.

## Sensitivity to Execution Order

Each comparison had 16 pairs in each relative order. In all 14 comparisons the median time ratio was higher when the numerator ran first, by 1.25% to 2.84% relative to the reverse order. Even the four repeated-cursor controls showed differences up to 2.64%. At batch 11 the control difference was 2.51%, larger than the 1.52% excess over one for cursor / fresh.

At batch 11, cursor / cache was 1.0656 with the cursor first and 1.0431 with it second. Fresh / cache was 1.0547 with fresh first and 1.0255 with it second. Both comparisons crossed 1.05 with the change of order. At 22 and 44, both cursor / cache and cursor / fresh had medians above 1.20 in each order. These splits describe sensitivity and do not replace the registered decisions.

The repeated cursor follows the same code twice. It cannot detect a persistent code layout advantage of cache over fresh. All controls passed the 1.05 timing guard, yet the observed 2% to 4% differences for target reuse were comparable to the order effects. The executable alone cannot attribute those small differences to the reuse algorithm.

## Why Distinct Current Rows Can Still Help

FrozenLake has 11 live states. Each has four legal actions. Of the 132 equally likely combinations of state, action, and slip direction, 102 end at a live state. Keeping one uniformly chosen action per state gives 8.5 live successors per update on average. Those successor features already occur among the 11 current features.

The [work model](protocol.md#work-model) counts hidden and output multiplications. At batch 11, the fresh path needs more than 6.325 live successors per update to reduce this count. The cursor has an expected 25.70 million forward multiplies over 384 updates, compared with 21.46 million for fresh and 11.12 million for cache. The cached path refreshes target projections 14 times. These counts exclude gradient work, Adam, index lookups, model copies, and cache checks.

At batch 11, fresh saved 16.5% of the expected forward multiplies. Its [median fit time](../../../../measurements/samples.md) (`costs.tsv`) was only 1.4% lower, 8.06 ms versus 8.17 ms for the cursor. Updates saved 0.52 ms while preparation after packing added 0.40 ms. Cache took 7.73 ms overall, including 0.41 ms of preparation and 5.55 ms for updates. Each column reports a separate median, so components need not add to the total. The indexed paths used about 80 to 260 kB of extra payload across the three active sizes, excluding temporary storage, spare capacity, and allocator overhead.

Batch 10 omits a different state on each update. The experimental index holds at most 10 features in this case. It abandons construction at the first sight of an eleventh feature and uses the original cursor. The 64 blind fallback attempts shared 32 replays, each used by both indexed paths. The 32 reconstructed stopping positions ranged from lookup 12 to 29, with a median of 19. This tests an early fallback specific to this implementation. A later miss or a larger index could behave differently.

## Verification and Cost

The [committed seeds](seeds.sha256) covered two development, four validation, and two groups of 16 blind processes. Both blind groups finished before inspection. The [revealed list](../../../../measurements/samples.md) (`seeds.txt`) was locally masked without an external custodian. The 608 measured fits included 152 cursor references. All 456 comparisons matched on losses, online and target models, optimizer state, and greedy decisions. The [independent reconstruction](panel.py) matched all 152 packed replay digests. The checks share the underlying gradient and optimizer code, so they can miss a common error.

The run used one pinned Linux AArch64 CPU ([HW1](../../../../measurements/hardware.md)), one training thread, and Python 3.14.4. The governor was unavailable. The build used Rust and Cargo 1.101.0, cargo-zigbuild 0.24.0, Zig 0.17.1, and the release profile with optimization level 3. The [four panel timers](../../../../measurements/samples.md) (`checks.tsv`) totaled 25.41 s including 608 warm-up fits and per-seed checks. The [collector](runner.py) verified earlier panels before each timer and compressed the archive after it stopped.

The [fit timers](fit.rs) totaled 6.84 s. They include replay packing, plan setup, training, loss checks and recording, model and optimizer validation, export, and plan destruction. They exclude data and initial model generation, subset selection, digest computation, greedy scoring, and comparisons between paths.

The largest measured median Rust clock increment was 40 nanoseconds. The shortest blind fit spanned 188,970 such increments. Repeating the cursor gave median ratios from 0.9943 to 0.9993. Peak sampled one-minute load was 0.52 and CPU pressure was 1.71%. The simultaneous sign limits assume independent signs at a common median. Correlated load and fixed code layout can still bias timings. This result applies to one executable on one host with a fixed finite feature map. It gives no universal repetition threshold or learning-quality comparison.

## Reproduce

The [protocol](protocol.md) describes the design, timing, numerical checks, and stopping rules. The [instructions](reproduce.md) cover offline checks, independent replay reconstruction, and a new collection. Run the synthetic tests without any archive.

```sh
study=crates/bench/compare/compute/system/repetition
python3 -BS "$study/test_review.py"
```
