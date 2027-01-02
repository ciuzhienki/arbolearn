# Remove repeated bound updates

Two attempts to charge for maintaining a [one-step bound](../default/protocol.md) fell short on x86. A different design could prove that a winner remains strictly optimal at every later check. Reuse its index, always recomputing its score on the current continuation. Keep uncertified rows dense. Preserve every synchronous update, final residual check, iteration error, first action, signed zero and limiting horizon. This question concerns the default greedy solver. The fixed dense and explicit one-step choices must remain available.

### New evidence required

One independent review derived a finite-horizon absolute bound. A second review checked the infinite discounted span argument and gave counterexamples to missing closure, zero or rounding allowances. Verify the [derivation](proof.md) against the actual scalar return implementation. Use the original action scorer as an oracle on anchors once selected, and test late errors, ties and unresolved states. No timing may compensate for different actions or scores.

Use the 24 applications and stress cases of the [first trial](../default/protocol.md) for development, not for selecting a representative population. Examine up to eight inputs per case, seeds 1 to 8. Measure how many action scores a certificate can remove at the first ten accepted sweeps, then at 20, 40 and 80. Track the best possible savings if every winner were known, and evaluate fixed certificates without a partition and using valid partitions. Do not call these timings. Skip the undiscounted cases in this probe. If one global span loses over a quarter of dense work to the partition in a primary application, test computing the partition automatically. Otherwise omit it from the first prototype.

Start after ten complete sweeps to bound any extra full-table inspection. Initially require at least four actions, a positive discount below one and one remaining update. Use one inspection only. If later certificates account for at least a further 10% of the total scores in a primary application, allow attempts at doubling depths on unresolved rows. Use a conservative absolute radius to check for overflow before removing actions, and fall back to dense scans for low coverage or if optional storage is unavailable. Record any eligibility changes before confirmation.

### Budget and decision

Up to one pilot and one engineering revision for a named cost problem. Retain all timing failures. Reuse the historical dense, explicit and duplicate controls against the exact same tasks, counting speculation, allocation and the last residual. Independent x86-64 and AArch64 tests, a new seed schedule, new unseen models and a separate protocol before confirmation. Keep the two failed choices out of the default. The new choice needs the same paired safety and application thresholds as the [second protocol](../default/revision/protocol.md), including the independent stress families. Evaluate the extra storage and code as well as speed. Reject if an improvement only appears by weakening numerical or timing checks.

Separately isolate the cost of taking the successor of zero before the fused multiply-add in the previous one-step algorithm. A new term should preserve the exact bits and omission count, even at tiny slack. Its benefit alone cannot justify a general default.
