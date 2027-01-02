# Can a Partial Round Degrade a Decision?

## Freeze the Comparison

Test scheduled coverage only, without halving, a learned model, UCT extensions, cached edges, or bootstrapping. Use the same unfitted controller proposals, full episodes, and binary actions as the fixed-sweep study. Set width 8 and initial coverage 17 rounds. For k in 4 and 16 and r in 0, 1, 4, 7, 8 set the actual budget to 8k+r. Test both Sequential and Shared. Each root uses new seed 28,501,000 through 28,501,063 or 28,502,000 through 28,502,063. Keep all cases including ties, aliases, improvements, and zero changes. Use smoke seeds 8841 and 8842 separately.

A scheduled draw has the identical candidate and simulator state as the full 136-visit tape at the same index. Verify this for each budget and check the physical result of `recommend` against `best_slot`. All proposals and starts for the first k rounds are frozen. Sequential supplies a new seed for every position. Shared supplies one seed for a full round, also on the partial prefix. Candidate proposals stay the same across schedules. Start the next round only within the 17 fixed rounds. No thresholds or recommendations will be fitted to these panels.

## Separate Selection from Scoring

C picks the first maximum by mean from the complete k rounds. P reads those same old means only in the first r positions. M picks the first maximum across all slots after the extra observations. V is the visit winner, necessarily the first maximum of the new means on the prefix. Use all eight as the prefix at both endpoints. G is the expected score of the default greedy policy with uniform ties at the current budget. Keep original slots even when two actions coincide. Record both selected identity and score. For each root

```text
V − C = (V − M) + (M − C) = (P − C) + (V − P).
```

These differences are returns on independent validation scenarios. V − M isolates the count restriction on identical evidence. M − C measures the effect of extra samples without the restriction. P − C holds the original estimates fixed and V − P measures the extra evidence within the restricted set. With one extra visit V must equal P regardless of that visit's return. The primary hypothesis is that at r=1 V loses to C in both controller tasks because of the restriction. At r=8 V must equal M. Retain the binary task as a stress test of aliasing and shared noise in which the sign need not match control.

## Separate Score Changes from Noise

For each root draw 64 independent held-out starts shared across all its controller candidates, both schedules, both complete budgets, and all prefixes. Score binary actions at their exact population values (5 for the risky arm and 6 for the safe arm). Generate a separate 32-start controller panel to approximate the mean of a fresh observation for each candidate. Use the exact binary values for this comparison. Replace the last observation on each visited slot by this independent mean to get M0 and V0. This is a diagnostic with privileged information, unavailable to the planner.

Independently draw 32 fresh replicas of the additional round, reusing its prefixes across r and its scenarios across k. Give each replica a separate simulator seed per slot in Sequential and one common seed across slots in Shared. Keep the first k rounds unchanged and reapply both rules. Report mean validation values minus the M0 or V0 score, conditional variability of validation scores, and the fraction of extra draws changing the selected slot relative to M0 or V0. The mean replacement in the controller tasks has finite calibration error. Repeated draws are dependent diagnostics within a root. No held-out trial enters scoring rules or calibration.

Use the original root seed as the unit of replication within each task, mode, and budget. Report absolute scores and paired differences with standard errors over each block of 64 roots. Include loss, tie, and gain counts. Do not infer independence between paired tasks, budgets, or sibling slots. Retain all failure identities and reproduce the binary expectations independently by conditioning on the number of successful risky draws and the safe-arm probability.
