# Does a Second CPU Core Help the GPU Queue?

## Hypothesis

The [first screen](../resident/README.md) put one worker on one logical CPU. When the host submits a graph and tree kernels asynchronously, a producer and the runtime may need that CPU at the same time. A blocking call can change which thread makes progress. If competition for one core dominates, an extra physical core should reduce the absolute cost of the queue and close much of its gap to synchronous replay. An improvement only because the synchronous path slows down fails this explanation.

This is a diagnostic on reused development positions. It changes the CPU allowance for the same executable on the same GPU. It estimates the effect of that allowance, without attributing it to a particular thread, wait, buffer, or spin count. There is no change to the algorithm or recommendation on prediction quality. No new training, validation, or blind data are authorized by this protocol.

## Fixed Work

Keep the [worker contract](../resident/schema.md), graph, network, execution precision, and T16 search. Verify the three input digests. Check the original worker digest and its inferred build configuration before registration. Record the digest of the build log now. The previous study bound the worker and library but did not bind the Cargo transcript. A fresh reproduction may have a different build digest.

Use all four modes at 32 and 128 visits. Take eight evenly spaced individual positions starting at 128 with stride 16, and all four consecutive batches of 32 starting at 128. Both services cover the same eight individual positions. All labels were previously open. Keep the same request clocks, first-use preparation, and explicit wait definitions. Each comparison spends the same physical model calls, rows, and visits. The host uses blocking predictions without graph replay. Its comparisons measure whole paths. They cannot separate tree placement from graph replay.

Use two logical CPUs A and B on separate physical cores. Each represents a single logical CPU even if its physical core supports two threads. Put the 100 ms board sampler on a third physical core. Use one Rayon thread and a single submitter throughout. Allow internal threads to inherit either one CPU or both. Measure CPU seconds and utilization per complete process, including warm-up and output. Keep the requested and observed launcher masks. Record package and core IDs and sibling sets. We do not reserve whole cores or check whether the worker changes its own mask. Thread migration, sibling load and runtime choices based on the number of available CPUs can all contribute.

## Order and Stopping

Commit to two independent permutation keys and the code before the first GPU call. Start one fresh audit worker on A for all 96 requests, with the traced replay in each call. Require matching actions, visits, traces, and logical work between schedules. Require matching storage by input and all six output columns within the three device modes. Retain host rounding differences. Check the two service shapes on the eight overlapping starts. Admit timings only if the audit succeeds. Timed requests need identical output to their audit, including real values. Their internal traces are unobserved.

Use eight adjacent pairs of fresh processes with identical commands inside a pair. A single-core run uses A in pairs 0, 1, 6, and 7 and B otherwise. The single-core run goes first in pairs 0, 3, 5, and 6. Dual runs always use A and B. Before measurement in each process warm every mode at both shapes and budgets on the first start. Then issue all 96 requests once. In each group of four pairs apply a separate key, permute the input order per pair, and permute mode names per input before applying the four [balanced rows](../resident/order.py). Each mode occupies each position and immediately follows each other mode once per group and input, within the block of four. Warm and measured phases use separate domains.

Do not inspect timings until all processes finish. Do not replace failed or slow processes. Preserve interruptions, the original claim, and all available records. Keep a single registered attempt. Run fresh repeats outside the study directory.

Use the [paired criteria](analysis.md) for the mechanism and the four whole-path comparisons. All speed decisions require the exact output checks above. Treat the two-core allowance as an extra resource even if CPU seconds decline. Report usage for the mixed processes separately from the per-mode request timing. The screen can qualify an operating condition for a new workload. It cannot establish a portable speed guarantee.
