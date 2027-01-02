# Scheduling Independent Tree Traversals on CUDA

## Decision

Test whether spreading independent rows across more multiprocessors shortens synchronized calls without changing the planning objective. Keep visit allocation, precision, random streams, and the order of the operations inside each row. Change the layout only at the static table traversal and three deep forest readouts. The returned data, including failed calls, must match. Use the same [correction to error priority](control.patch) on both sides. The [build](stage.py) stages the two versions together and adds instrumentation to that copy alone.

The previous schedule starts blocks of 64 threads. A block in the candidate always contains 32 threads. For `n` rows and `m` multiprocessors choose `s = min(32, ceil(n / (2m)))`. Use 32 when the count is unavailable or zero. Launch `g = ceil(n / s)` blocks. Each owns up to `ceil(n / g)` adjacent rows. This also defines the fixed controls for `s` of 4, 8, and 32. A second copy of the original call measures timing variation. No schedule selects an algorithm by task.

Early trials with very small physical blocks relied on a constructor that rounds up to a warp. Discard those comparisons. Development with checked dimensions motivated a constant physical block, a comparison of one through four nominal warps per multiprocessor and the choice of two. Development also included the take-away example. Exclude all development times.

## Independent Inputs

[Commit](commitments.sha256) to three independent 32-byte keys before collection. Open the first for validation, checks, and startup. Use three validation blocks to choose one fixed schedule per service. Among widths 64, 32, 8, and 4 minimize the product of the paired elapsed time ratios over every applicable case and block. Resolve ties in that order. Record the choice before opening A and B. Freeze both test panels at 24 blocks each. No changes after looking at either panel.

The [schedule](slate.py) specifies all inputs, order, and seeds. Each block draws new finite tables, roots, and chance streams where applicable. Piles repeats the 60 roots from the untrained [explanation](../../../../../device/examples/take_away/explain.rs). Shuffle changes the order of those roots. These two cases measure repeated timing with the same game. No task family or hardware generalization follows from new seeds.

Use all four primary workloads, including a single-precision stochastic model and a wider decision. Keep eight pressure cases separate. They include a single row, the first row past 60, identical roots, 1,025 wide roots, 4,097 narrow roots, sparse 128-slot menus, shuffled work and a one-step horizon. The last has no deep forest. Include only play and fresh labels there.

## Service Timers

Keep a single device client per process. Use the [driver](driver/main.rs) with both versions of each entry point. Warm each case and operation with the original and the candidate. Then use the randomized order of all six arms followed by its reverse. Arm 63 repeats 64. Save both times, with no trimming. Check the consumed words after stopping the host clock. Separate operations as follows.

- Play returns host actions from a prepared search.
- Labels combines a greedy interior pass and a visit policy on a retained forest.
- Value projects player zero with visit weights and then reads the greedy values.
- Rank transfers the original estimates, and three sets of action values in one read. Use greedy, greedy with the prediction, and visits.
- Fresh includes uploading an existing host table, preparing roots, searching, projecting labels, and reading them back. It excludes constructing the CPU model and initializing the CUDA client.

Record root visits, distinct edge expansions and retained tree bytes outside the clocks. Reuse a single forest for resident timing. In a separate check build a fresh forest with each arm alongside the reference. Compare all columns, both players' snapshots, selected slots, empirical horizons, the three profiles, failure recovery, and repeated reads. Check take-away actions, visits, and ranked evidence against the CPU. Cover the registered small and irregular blocks in both precisions. Require every check, checksum, count, launch geometry, and bit comparison to agree. Reject incomplete runs. Keep failed attempts outside the final records and report any changes before rerunning.

Time four pairs of new processes separately, with new driver and runtime cache directories. Alternate which arm starts first across pairs. Include the first three invocations in service order. Initial play may wait for pending transfers. Rank reuses the update kernel warmed by value. Record a separate compiler trace across three grid sizes. Never combine compilation, checks, or cold times with steady state. Sample the entire GPU and system CPU every 250 ms. Those observations cannot identify a single kernel's peak allocation or occupancy.

## Acceptance

Sum the two times per arm in each block and case. Within a block combine case ratios by the geometric mean with equal case weight. Keep the five services separate. Test the block medians for each panel against 0.90 on primary cases and 1.08 on pressure cases, always relative to the original 64. Count strict wins. Use one-sided binomial sign tests, ties as failures, with Holm adjustment over all 20 hypotheses at 0.05. For descriptive two-sided intervals use observations 7 and 18 of 24 and report the range. These tests assume independent blocks with a common median. Thermal or temporal correlation can weaken that interpretation.

For each service and each panel also require the following.

- Every pressure case has a one-sided median upper bound below 1.10 using observation 17 of 24. This is an intersection test of the claim that all those cases meet the bound. Report the limiting case and any inconclusive cells.
- The median of the block ratios to the validation-selected fixed schedule over all applicable cases is at most one.
- The median ratio for the duplicate compared with 64 lies between 0.95 and its reciprocal for each group. Investigate persistent differences before interpreting the timings.

A general change to the tested CUDA execution path needs all services, both panels, independent recomputation, regression tests, and no extra JIT shape from changing the number of rows. An unresolved service can still provide evidence for its measured conditions. Do not change the public search algorithm, device selection, or precision on this evidence.
