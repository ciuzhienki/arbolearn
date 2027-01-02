# When Can the Optimizer Check Several Groups Together?

Keep the [continuing learner protocol](../protocol.md) with seeds 8201 through 8212. The two treatments now make one atomic publication after the same four groups of eight updates. Use the original case order randomization rule, hot and cold intervals, resident data, device, waits, and reporting conventions. Build both arms into one release executable. Pass `--window` to both controllers.

The reference `once` checks losses, exports an independent model and optimizer state and imports that state at every group boundary. The candidate `window` retains the private recording outputs across groups, stores earlier reports in the existing deferred report buffers and exports independent state at the end. It reads and validates all 32 losses at that final barrier before publication. Include preparation of the current Adam schedule in both intervals. Account for retained intermediate buffers and the input and control transfers needed on every replay.

This contrast combines intermediate host and device work, so measure execution separately from the host publication timer. Neither timing includes staging the input columns. Both arms take the same three snapshots and check the next ordinary step. Any numerical mismatch blocks the timing conclusion for that task. Test failure in an earlier group, failure at the end, reordering, repeated groups and recovery on the same recording. A late check can waste computation on an invalid group. It must never publish a partial model.

Use the three paired comparisons to assess a general schedule. No single task selects a new default. These processes do not measure JAX or compare to a fresh fit.
