# Does One Replay Help a Continuing Learner?

Use the [publication protocol](../protocol.md) with seeds 8401 through 8412. Compare two ways of completing the same resident block of 32 checked updates. Both publish one independent state and all losses in one transaction. Both pay for the current Adam schedule and device completion inside each measured interval. A separate dry run with seed 8015 is outside the comparisons.

- `window` uses four groups of resident input data and replays one graph of eight updates four times. Earlier loss reports stay in deferred device buffers.
- `bound` records all 32 updates in one graph and binds the fixed input rows at setup. The state and schedule still change on each replay.

A single recording can require more work and memory at setup. It also commits to a fixed order of training rows. Report startup and memory along with paired timing and throughput. Check all 1,090 losses and all four state snapshots for identical f32 values. Suppress timing claims for any case that fails these checks. Both paths retain the same number of trainable roots per interval. Neither reaches its first periodic cleanup in these 34 intervals.

This comparison isolates a scheduling choice within Burn. Neither the study nor the [earlier JAX comparison](../jax/README.md) assigns a general value to increasing the number of recorded updates.
