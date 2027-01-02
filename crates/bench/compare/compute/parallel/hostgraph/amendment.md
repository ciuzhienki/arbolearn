# Collection safeguards added before the first run

The [reviewed inventory](initial.sha256) hashes to `18fcb8613c8dbaa2c12c99567823942e189cfcf602c9352eb8afd221e61fdce8`. It identifies the drafts. The [active inventory](source.sha256) binds this amendment. The [protocol](protocol.md), Rust worker, [binary identity](../../../../measurements/samples.md) (`worker.json`), schedule and thresholds retain their original bytes or values. The schedule digest is `10ca27032f03d0f168be383e0cf2336b37af5d3a896db273803007cd5a508872`. No trained-model timing informed these changes.

## Records and failure

Require one visible physical GPU on the host and no listed compute process at the start and end. These observations supplement an exclusive reservation. They cannot detect another program that starts and exits between checks. [Runtime checks](runtime.py) restrict worker settings and bind the entry library files visible through the loader path. They do not inventory every transitively loaded library. A fresh run must carry its checked build receipt. The verifier requires an exact match of the fresh flag in both directions.

Retain the ordered worker requests with host paths reduced to filenames. A worker has a 120 second limit. On timeout, interrupt or termination, stop the worker and sampler, preserve available results and record the failure. An ordinary failure includes the worker's path-redacted log when available. A forced kill or storage failure may leave incomplete records. All such outcomes fail the screen. The output directory must be new. A published record inventory prevents an ordinary second run. Disclosing all attempts remains the operator's responsibility since a new checkout cannot enforce that history.

Use one Linux monotonic clock for collector intervals and sample receipt times. UTC identifies registration only. Process time encloses every nonoverlapping Rust call and setup interval. A negative residual is invalid. Sensor failure leaves board metrics unavailable for uncovered workers. Retain malformed sensor text and report the count separately. A sampled peak is an observation of the board during the process, including setup and shutdown.

## Interpretation

Report the root-zero score difference against FMA at one row in addition to the independent reference checks. The extra comparison has no pass threshold. The earlier and later ratios are each a baseline-time weighted mean of three order ratios. Passing every order therefore implies passing both directions. A single process can still show a very small saving.

Always report medians and paired slowdown counts alongside the original screen. The [stall test](test_hostgraph.py) places one large baseline delay in each order. A candidate that takes longer in 102 of 108 comparisons can pass the original rule. That outcome supports an aggregate time saving only. Evidence for typical latency would require a new criterion.

The switch estimate charges every dry call. The fixed reservation may finish during the first eager wait, so interpret those two intervals together. Destruction costs remain in the process residual. Calls alternate between routes. A 32-call estimate does not measure the duration of a dedicated 32-call replay block. Changes of shape, model or lifetime require separate tests.

## Scope of the recovery checks

The synthetic interruption follows a successful upload and launch. The batch is disabled and a completion barrier succeeds. [Recording cleanup](../../../../../burn/src/_graph.rs) attempts to end capture on an error or unwind. The checks did not inject a capture interruption, readback failure or two failed barriers. A failed stream and device barrier together retain the batch and an extra weight owner. The model owns other handles. No claim of safe model reuse in that case follows from this experiment. Retire the worker on failure. Concurrent batches or other shapes on a live graph also require separate checks before integration.
