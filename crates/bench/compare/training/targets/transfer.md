# Independent check on HW5

The unmodified synchronization control was noisy on HW4. A later idle check found more than 5 GiB in use and sustained GPU activity with an empty compute-process list. No sampled clocks survive for that first development run. Retain its numerical evidence and costs, and withhold any timing inference. Require five preflight samples with at most 512 MiB in use and at most 5% utilization before collecting further timings. Keep the sampled device data even in a failed run. The monitor is separate from the worker. No clock-based filtering.

Use HW5, one visible T4 with four host CPUs available, two per worker, CUDA 12 [private library aliases](../turing/libraries.md), [pinned packages](../turing/runtime.lock) and Rust 1.101.0. Keep the [same baseline](plan.md). Set release code generation to 16 units. This is a hardware and environment transfer with independent seeds on the same known tasks. One allocation, 3,480 s maximum including every build, no splicing. Permit one environment or packaging correction on identical inputs. Store the exact source receipts and all partial outputs.

Run the two development comparisons in order, first [narrow](narrow.patch), then [equal shape](slots.patch). The second is the implementation chosen to address the numerical differences seen on HW4. Examine the eight previously shared steps separately if needed. Do not replace the corrected candidate after seeing timings. If the corrected version is exact on all development cases, proceed to validation independent of the development timing. Otherwise diagnose and retain the blinded inputs. Requiring exactness here addresses a specific failure of a structure-preserving implementation. It has no bearing on the general mathematical identity or on other designs.

Generate the panels via `--fresh` under the registered SHA-256 commitments shown in the order validation, A and B.

```text
16528c82ac3719e2beecf284e7b2154ac7f439838f051a728d8d2c63ae2ecc69
07688343015d87404b85a12174b5d5e2ef58179f8af898b804f4a6cb460af109
2975697bfd0986728e9a2b28ab2f69ee4b0b0817fda5b3d6c653bdc66308c5dc
```

Use the registered [collection](collect.py), [review](review.py) and acceptance thresholds, requiring exact outcomes as well as the timing criteria at validation. Collect both confirmation panels if validation passes, except that a numerical mismatch on A stops progression. Report a confirmation timing failure even if the second panel passes. The original 104/4096 family miss bound applies within this hardware session. Across both hardware studies use a conservative bound of 208/4096. No general recommendation can be made from one host. The prior tuned JAX comparison provides context for the base worker. The present study directly compares the two Rust implementations on identical data.
