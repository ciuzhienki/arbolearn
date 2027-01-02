# Does the Backup Change the Answer or the Search?

Use the ordinary and search-calibrated rules from the [return study](../protocol.md). Freeze this design before collecting new fits. Reuse the original two panels to reconstruct the largest observed failures. Use two fresh panels of 256 consecutive seeds starting at 31843000 and 31844000 for all three tasks. Keep the original prior calibration and observation counts. Compare matched policies within each fit.

## Hold a Visited Tree Fixed

Run ordinary search (A) and the learned mixture (M) for 128 visits. Recover the ordinary rewards and discounts from the frozen finite model as the walk enters each edge. Count one decision when entering the next decision, including through a chance node. Compare two sets of payments in a single traversal. Keep priors, initial predictions, visited outcomes, and frequencies fixed. Use the original empirical backup including the prediction on first expansion. Require every action to have a visit and each matched action value to agree with the search within 1e-9. Resolve ties within 1e-9 of the maximum by the lowest action ID.

Call the four greedy policies AA, AM, MA, and MM. The first letter controls the visit allocation, the second the payments read from that tree. Also retain the two played policies PA and PM. For each policy measure the true expected return from reset, with 512 decisions and discount 0.9. Include the entire changed policy, even if only one state changes.

- Direct change at fixed allocation is half the sum of AM − AA and MM − MA.
- Reallocation is half the sum of MA − AA and MM − AM.
- The contribution of the original play rule is (PM − MM) − (PA − AA).

These effects add up to PM − PA. They describe this particular choice of intermediate policies and average the two orders of changing the allocation and the payment. A visited tree can omit outcomes, so these readings cannot represent previously unseen transitions.

## Compare with Full Expansion

Independently expand the fitted model A over all its outcomes with the same critic. Compare 128 decisions of greedy lookahead with the frozen conditional mixture on that same depth limit. Use the same action tie rule. These two policies measure the change under full coverage of the fitted dynamics. A depth of 128 decisions and a budget of 128 visits have different costs and induce different continuation policies.

Report paired means and standard errors per task and panel. Count improvements and losses beyond 1e-9. Compare the **mean absolute** direct and reallocation contributions across fits to see whether one dominates in both fresh panels. The diagnostic does not select a production rule. Retain all outcomes including the worst fit, every sign reversal, and work counts.
