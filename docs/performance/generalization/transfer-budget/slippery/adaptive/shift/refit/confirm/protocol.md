# Check the Spending Rule on Fresh Histories

The [exploratory study](../protocol.md) suggested two problems. Skipping probes hurt mean return at high budget, and the old threshold of 37 disagreements included borderline cases with appreciable slip. Use only the known budget and the observed pilot disagreements to choose the procedure before spending any online calls.

Keep all other methods, training conditions, target laws, seed formulas, scoring, and costs fixed. Use IDs 400 through 495 for one panel and 600 through 695 for the other. Run all combinations. Choose Whole if there are at most 18 disagreements with 96 calls, or zero disagreements with 768 calls. Otherwise choose Adaptive. This conservative rule halves the low-budget threshold and requires unanimity at high budget. It cannot guarantee deterministic motion after a finite pilot.

The primary contrast is return versus always using Adaptive, averaged with equal weight across menus, laws, and caps within each history. Require a positive mean in both panels and a positive lower bound of the pooled normal 95% interval. Report separate changes in goal and fall probability. Count losses at tolerance 1e-8. Compare also to the original rule that skipped probes up to 37 disagreements and to Full, Any, and Whole. Read both rules from paired searches. Neither gets to observe candidate scores or votes before the choice.

Report by cap and law, with standard errors across history means. Keep unchanged cases and empty skills. A win on this grid would apply only to this family with its paid setup data.
