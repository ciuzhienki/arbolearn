# How Often Does a Frozen Policy Need a Lookup?

This is a cost diagnostic on the [existing Bridge observations](../README.md). We had seen the returns, actions, and original lookup counts before designing this check. It adds no draws or tests of policy quality.

## Plan

Keep both panels, 3,072 draws per failure band in each, both budgets, every reset, and the 64 step limit. The unit is one draw of the law. The budgets and methods share draws, and resets belong to the same episode. Compare Primitive and Suffix. For each policy count three ways of running the **same** table.

- **Original** fetches a command at every decision. An active skill needs no further table reads.
- **Repeat** keeps a slow or stationary command when the state stays the same.
- **Run** also records consecutive fast commands, including entry into the original skill if that comes next. Continue only if the observed successor matches the expected next position. A fall, release, or mismatch returns control. Stop at the goal or horizon.

Compile each row from the frozen actions alone. Do not use a failure probability in this step. Use probabilities only during offline evaluation from reset. Compare action sequences on synthetic paths, including unexpected successors. Reproduce the original return, goal probability, expected lookups, and steps inside skills. Reject missing, extra, or altered rows. Report both panels, pooled counts, and the mean number of checks including misses. Keep costs for sampling and fitting unchanged.

Count a check whenever we compare an observed successor with a predicted position, after handling a fall, goal, or horizon. Assign a cost of one to a policy lookup and a variable price to each comparison. Report the break-even price against Original and the change in lookups between policies when both use Run. Charge a separate pass over the 18 entries to compile each policy. Count internal skill steps separately. Avoid timing claims. These are execution counts for a fixed policy on a particular state graph.

## Why the Same Actions Follow

The [compiler](dispatch.py) stores a byte for each state. A code of `4k + a` means take the fast primitive k times and then command a. The last command can itself be fast or can launch a skill. A run occupies at most 18 positions, so every code fits. A skill already in progress keeps its [usual release rules](../../task.rs).

An unchanged state has the same command in a frozen table. For a fast step the compiler adds four to the code of the next position only when that position calls for a fast step or the skill. After a matching transition, subtracting four therefore recovers exactly the code at the reached position. Any mismatch discards the prediction. Induction over steps gives the original sequence for every realized path. A changing policy, hidden state, or dependence on remaining time would require a new argument.

## What a Skipped Read Costs

The [counts](../../../../../measurements/samples.md) (`lookups.tsv`) average over episodes starting at reset. The columns below subtract Suffix from Primitive. Both policies use the same implementation in each comparison. A positive number means Primitive needs more work of that kind.

| Band | Calls | Original Reads | Run Reads | Run Checks | Checks Plus Internal Steps |
|---|---:|---:|---:|---:|---:|
| Delayed | 96 | 1.633 | 0.163 | 1.619 | −0.541 |
| Delayed | 192 | 0.156 | 0.016 | 0.154 | −0.037 |
| Rare | 96 | 14.005 | 1.150 | 13.399 | 0.860 |
| Rare | 192 | 13.921 | 0.943 | 13.433 | 0.706 |

The skill already repeats a fast command until release. Its internal steps need no comparison to a predicted position. The last column shows what happens if each internal step costs as much as one comparison. All actual transitions still count in [episode return](../../../../../measurements/samples.md) (`../matrix.tsv`). Compilation and checks can erase the benefit of fewer policy reads. Reusing a run preserves the original return difference between Suffix and Primitive. It changes only the dispatch cost under comparison.

For example, at 96 calls on delayed Bridge, Primitive went from 24.001 reads to 18.002 with Repeat and 4.000 with Run. Run used 22.000 comparisons, including 2.000 misses. Suffix went from 22.368 reads to 3.836 with Run, with 20.382 comparisons and 2.160 steps inside skills.

For the same policy divide the reads saved by the comparisons made to get the price per check at which savings disappear. For delayed Primitive at 96 this is about 0.909 times the price of one lookup. This assumes the one-time compilation pass is already paid. For E episodes also charge the cost of processing 18 entries divided by E for Run. Let c be the price of compiling one entry in lookup units. For Run the adjusted break-even price is `(original − run − 18c/E) / run_checks`. In the same example it drops to 0.091 for one episode at c = 1. A negative break-even price means that even free checks would leave the compilation cost unpaid. The `compile_entries` column applies only to Run. Repeat needs no compiled plan. The break-even columns omit decoding, branching, and cache effects. They do not predict speed on a CPU.

## Reproduction

Run `scripts/test/compute commitment` with the [measurement cache](../../../../../measurements/README.md). The parent review checks all samples and original decisions. This diagnostic then checks the uncompressed file hashes, each reachable command, and episode lengths, returns, and completion for all 49,152 relevant tables. The original files do not give lookup counts for individual policies. We check those means and the mean steps inside skills against the published panels. An [independent calculation](renewal.py) treats each passage from reset to fall or goal as one attempt. It sums visits by arrival time and combines the durations of failed attempts to count later resets. It computes saved lookups and comparisons directly from the command string, without running the dispatcher. The reader compares all eight expectations per table to within 1e−8. The [synthetic tests](test_dispatch.py) need no observations.
