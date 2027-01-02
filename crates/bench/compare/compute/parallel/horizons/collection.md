# Completing a Forecast Panel

This clarification precedes opening the third family. The [protocol](protocol.md) and [choices](../../../../measurements/samples.md) (`selected.tsv`) stand. All processes finished normally in development and validation. The blind study uses the original first 256 labels. Reserve later labels for separate experiments. Check one port by repeating the first blind label on x86-64 after the AArch64 run. Report both counts and numeric differences. Never replace a failed result by one from the second host.

## Missing Results

The [worker](worker.rs) writes ordered, buffered files and fails on a broken invariant. A failed batch can lose trailing lines. [Reading the results](design.py) requires the exact requests, order and row count. It cannot complete an incomplete panel.

1. Keep every shard, the requests, exit statuses, partial output and error details in the local research directory. A failed transfer permits retrieving the same completed files. A host interruption permits resuming the uncollected part from complete rows.
2. On a solver failure, isolate the affected request using its ordered input and the last complete line. Replaying a short ambiguous suffix in separate processes is only for diagnosis and completing unaffected requests. Record the original failed request even if a later attempt works. When isolation fails, charge every ambiguous request as failed. A reference failure affects all schedules on that instance. A failed shared request counts for every choice that used it. Keep all labels in the denominator.
3. A conflicting proof suspends interpretation until resolved. Treat any missing result as a failure for both targets. Include it in the union over settings and the binomial bound. Suppress the paired return interval for any affected method and report the missing count separately. With incomplete records, publish the failure ledger and its explicit counts separately. Never feed invented observations to the complete-panel report or call the archive check successful.
4. A proof can fail for a finite, usable output. Keep the output and charge the failure for the corresponding target. Separate errors in the observed table from an inconclusive certificate.

The [cost checks](ledger.py) reconstruct primitive counts from the frozen schedules. Also charge M initialized boundaries, M−1 junction differences and 2H decision writes. Include these in the cost table even though they can be read from shape alone. No time or memory claim follows from a short dependency chain.
