# Independent JAX Check After Combining Validation and Adam

## Scope

Follow up the [paired Rust experiment](../../controls/guard/protocol.md) with a direct comparison against JAX. This is a separate study on the same A16. Use the prototype binary from the Rust experiment. Hold the workload and loss checks fixed on both sides. The earlier within-Burn measurements cannot establish the relative speed of the two frameworks.

## Procedure

Use the current [independent worker](../../jax_peer.py) with its native f32 powers, default precision set to highest, JIT enabled, and no GPU preallocation. Both programs use resident batches and one completion boundary per group. Match the [execution conditions](../columns/README.md) for `columns8` on the three original seed-41 fixtures. Run the [controller](../../panel.py) once per fixture with `--cuda --group --columns --rolling 8 --seed 41 --pairs 12 --repeat 31`. The 12 process pairs measure timing variability at one seed. Retain both execution orders, rate 0.004, all failures, and the worker hashes.

Require the standard numerical checks on the complete panel for each task before reporting timings. Include the paired median P50 and P95 ratios, throughput, startup costs, peak host RSS, resident device samples, and final validation quality. If timings are mixed across orders, say so. Keep Nsight Systems captures outside timing. Check the removal of the separate validation launches with the same worker and the existing [capture tool](../../capture.py).

These timings cover repeated fresh fits. They cannot establish equivalence through a long run of uninterrupted Adam updates or generalize to different networks.
