# Reusing the Winners of a Halving Round

## Hypothesis and Baseline

Can we reduce the time for a prepared CUDA table to return decisions by at least 5% without changing search? Compare the current device implementation A against [one change](prefix.patch) B. Build both from the same original sources. Neither includes the experimental [Tracking change](../tracking/mask.patch). The [preparation checklist](prepare.md) gives the source identities, argument for equivalence, and tests.

During a complete round with immediate elimination, the actions already chosen have one more visit than the rest. B moves those winners to the front of the existing list. Only the remaining suffix can win. B reads the latest scale and values on every decision that needs a comparison. It reuses the existing storage and computes logarithms as before. A new slot order could still increase comparisons at cuts or make device memory access more expensive.

Count inspections of shortlist entries per root after the first round at widths above two. Exclude the common cut, final report, and first count lookup. At width `w` a subsequent round without a cut costs A `w + 2w(w - 2)` plus two to `w` inspections for the last action. B uses `w(w + 1)/2`, including the last slot. A cut starts the next round. Omit the opening scan of the new width for A. Replace that scan for B with a search for the winner at up to the new width, including one possible swap. A writes two temporary scores per slot on each middle decision. Each swap in B writes two indices. Sum these terms over the [schedule](../../../../../../src/alloc/_halving.rs).

| Initial Width | Visits | A Inspections | B Upper Bound | A Score Writes | B Index Write Limit |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32 | 66 to 72 | 30 | 48 | 18 |
| 4 | 128 | 330 to 360 | 150 | 240 | 90 |
| 16 | 32 | 138 to 148 | 56 | 128 | 26 |
| 16 | 128 | 1,054 to 1,108 | 360 | 960 | 134 |

These counts predict more work saved at 128 visits. They omit changes in the number of comparisons inside cuts and say nothing about compiler register use, actual memory traffic, or the fraction of time spent inside the root.

## Cases and Endpoints

Use four independent 256-bit keys. Register their SHA-256 commitments, source digests, and all binary roles before measurement. Create `attempt.json` exclusively before the first device check. A failure keeps this claim and the partial records in a separate directory. Do not rerun the registered attempt. Generate eight distinct [maps](../waves/world.md) with high byte `0x79`. Use the same roots, case order, and timing order across all pairs for each map. Root draws share prefixes across batch sizes. The [panel generator](panels.py) fixes the digest inputs and all permutations.

| Task | Actions | Mode | Visits | Roots per Call | Cases |
| --- | ---: | --- | --- | --- | ---: |
| Tag | 4 | T16 | 32 and 128 | 1, 64, and 1,024 | 6 |
| Stations | 32 | T16 and T4 | 32 and 128 | 1, 64, and 1,024 | 12 |
| Both | 4 or 32 | T2, D16, and G16 | 128 | 64 | 6 |

T16 uses default Sequential Halving with at most 16 candidates, Tracking inside the tree, the standardized transform, and zero noise. T4 and T2 change only the cap. D16 delays elimination with `reconsider`. G16 uses `Transform::Gumbel` with zero noise. Every timed call uses double precision. All roots have full positive support. The 18 active cases compare full and partial lists over short and longer searches. The six remaining cases bypass the new selection path. The compiler can still change their instruction layout or register use. Internal UCT, internal PUCT, and single precision each still use the changed root code.

Use [the probe](probe.rs) in both link orders. Within each backend, require identical actions, visits, values, improved policies, policy values, and action values, including the bits of every real number. Check repeated calls on the same prepared table. Report CPU versus CUDA differences separately for each field. Require matching probe transcripts across link orders. The transcript records totals and discrepancy counts. It does not compare every value between processes. For every timed case require the worker to compare full reports before the clocks, match tree storage and visit totals, and verify every timed decision against that report. Require consistent root, action, and report digests across all four pairs. Compare complete reports again after all blocks of each case. Stop on a failed comparison or execution error, retain the evidence, and report an incomplete trial without any speed claim. Never stop early or repeat a job based on the clocks.

## Clock and Work Accounting

Run one process at a time on device zero. Each panel uses AB, BA, AA, and BB once in a balanced Latin square. Each process runs all 24 cases. Follow the [crossed timing design](../crossover/protocol.md) with four warmup calls and eight blocks of eight calls per case. Count a block once. Record packing, upload and preparation, and each first report separately. These startup times have fixed order. Time only the warm decision calls through synchronous action readback for the main comparison. Compare decisions after stopping the clock.

The 16 processes include 384 paired cases and 24,576 measured decision calls. The mixed orders account for 192 cases and 12,288 measured calls. The rest are controls. Including warmup and four full reports per case gives 27,648 calls, 7,969,536 roots, and 658,796,544 scheduled visits. The probe and table construction sit outside those figures. Record hardware, tools, flags, process order, wall time, and any competing work. Keep every block, including spikes. Open timing summaries only after all jobs complete.

## Descriptive Engineering Screen

Use the [nine crossed ratios](../crossover/protocol.md#eight-calls-per-block) and exact threshold comparisons. F and R put candidate time over original time in each link order. U and V compare positions for identical code. Report position P, effect E, stress H, and the two repeat ratios I and J. H charges the worse order and the larger control penalty in either direction. Separate processes cannot remove all drift. Matched block numbers need not share the same load.

For each case report the total time of 32 measured calls per position for each process, with Y over X for AB, AA, and BB, and X over Y for BA. Compare the direction and magnitude in all four panels. The same process runs eight consecutive blocks on one map. Treat them as repeated measurements that can share clocks, memory state, and load. Even if four panel signs were independent fair draws, complete agreement in either direction would occur with probability 1/8.

For each of the nine block ratios report panel medians, the pooled median, and ordered values six and 27 of the 32 blocks. Use those two ranks as descriptive limits for screening. They have no claimed confidence level or family error guarantee here. Counting all 32 as independent would overstate the evidence. Batch sizes also share root prefixes.

Evaluate each case separately.

- **Control.** U and V each need a pooled median in [0.98, 1.02], both descriptive limits, and every panel median in [0.95, 1.05]. Warn for any panel median outside the tighter band. A failed control leaves that case unresolved.
- **Safety.** In each order require the upper limit and all panel medians below 1.05. Mark a directional slowdown when either order has a lower limit above 1.05 and every panel median in that order exceeds one. Report unresolved safety separately.
- **Speed.** For active cases require the upper limit and every panel median of H below 0.95, every panel median of F and R below one, and the pooled medians of I and J below 0.95. Require control and safety before attributing a gain.

For each qualifying case flag any AB or BA process whose candidate total exceeds its control total. These single-process reversals warrant inspection and do not change the screen. Warn separately if any process ratio in a bypass case falls outside [0.98, 1.02]. Those cases only cover batches of 64. The reused AA build and fresh candidate builds share the recorded compiler version, target, flags, and library paths. Their build times differ and two dependency arguments appear in reverse order. A successful control allows comparison of the complete binaries. Even agreement on all bypass checks would not isolate the cost of the scans from differences in generated code. Report any CPU versus CUDA action or count differences separately from differences confined to real fields.

Report every task, cap, and batch size that qualifies at both budgets even when another case fails. Advance the whole candidate to independent confirmation only with identity, control, and safety in all 24 cases and a common batch size where both tasks qualify with T16 at both budgets. Local signals warrant narrower checks in fresh processes on new maps. This screen alone cannot justify a production change, a claim about training, or a speed claim for recurrent inference.
