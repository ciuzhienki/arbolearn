# Which Arithmetic Changes the Trajectory?

Follow up the [A16 comparison](../protocol.md) on the same 36 exports. This is a post hoc diagnosis of the observed divergences. It gives no independent estimate of how often they occur. Do not reuse the diagnostic workers for timings.

Run two additional trajectories from the same initial weights. Keep the live optimizer across all 1090 updates. Keep the prefix, the order of the repeated training rows and the last update. Match losses before each update, weights, moments and 512 validation predictions at steps 33, 129, 1089 and 1090 with the same scalar tolerances. Keep the first failure, maximum gap and holdout quality, even if a pair fails early.

1. Use ordinary Burn updates on the prepared batches, without recording or adopting state. Compare the graph run with this run. This includes the effects of the recorded implementation and the optimizer bridge. It cannot isolate a single arithmetic operation. The ordinary learner exposes no public clock.
2. Run JAX with its existing [integer powers](../../../../../../../training/control_jax.py) for Adam. Use a single schedule for the whole run, including the extra ordinary step. Keep the order and group boundary of the native JAX scan. Compare the integer schedule with native JAX. This intervention also changes how the compiler sees the corrections.

Compare the original Rust graph with each JAX arithmetic rule. Report gains and losses in full agreement and changes in validation measures. No case can change the decision of the original experiment. Agreement within a framework is informative even when the two frameworks differ.
