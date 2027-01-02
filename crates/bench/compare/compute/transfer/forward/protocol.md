# Checking Successors Without a Reverse Index

The [previous experiment](../sweep/replication.md) exposed a build cost on Replace and Dense. Test one alternative on a single shared x86-64 CPU. This screen can reject a proposal for general use. A pass would justify a separate replication only. The deterministic graphs and prior results are known. There is no training, random draw, or tuning.

## Candidate

Start each solve with zero values and a full sweep. Compare old and new continuation bits after each accepted sweep. Use one byte per state. With a limit of one, use the original solver. When every live state changed, use the original full sweep. Otherwise visit every row in order. Inspect the outcomes of legal actions in their stored order until the first changed successor. Include even zero discounts as a conservative check. On a hit use the ordinary backup. On a miss copy the old value and retain the action. Check the stopping condition before swapping vectors and refreshing the flags. Count live backups, rows checked including terminals, outcomes inspected during those checks, and extra vector capacity outside timing.

## Checks and Decision

Use the [same fixtures](../sweep/check.rs), exact errors, signed zero checks, and comparisons with the native solver. Freeze the digest of the earlier two hosts' common fields. For every solution line keep all fields. For every timing line keep zero-based columns 0 through 6, 8, 9, 13, and 14 in order. Use tab separators and a final line feed on each row. The two earlier files agree after this projection. A mismatch in this screen stops the study.

Keep the 12 models, three limits, tolerance, initialization, six method orders, four blocks, and call counts from the [two-host comparison](../sweep/replication.md). Time one serial process pinned to one logical CPU at nice level 15. Include allocation, marking, probing, final checks, and destruction. Exclude diagnostic counters, correctness checks, and model construction. Measure fresh native and topological controls in the same process. The earlier clocks serve as context only.

Apply the existing [gates](../sweep/review.py) on this CPU. Require fourth ordered native time divided by candidate time across 24 pairs of at least 1.2 on Service at limit 4,096 and Lake8 at limit four. On both lakes, Mix8, Mix32, Replace, and Dense at all other limits require median at least 1/1.05 and fourth ordered ratio at least 0.9. Extra vector capacity must fit the model table estimate in every case. Report the 21st ordered ratio, range, and four block medians. These summaries describe one process under shared load. A single failed gate ends the screen. Keep failures and do not tune, repeat a slow case, or start a second host.
