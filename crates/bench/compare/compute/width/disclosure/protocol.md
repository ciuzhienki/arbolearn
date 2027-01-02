# Can a Scheduler Make the Same Choices Without Future Batch Information?

This is a retrospective audit of the [Evidence study](../evidence/protocol.md). We reuse both panels. No additional holdout, fitted policy, or confirmatory test is involved.

## Access Check

- Check the archived inventory against [the original digests](../evidence/records.sha256). Use the same frozen [rational scores](../../../../measurements/samples.md) (`../evidence/trained.tsv`) and [quotas](../../../../measurements/samples.md) (`../evidence/selected.tsv`) for every replay.
- Admit a proposal if the 32 and 48 visit recommendations differ. Only the original gap and slot are public. Later stages also know their completed check index. Everyone knows the planned pair counts and the cap. Evidence and Stage use the fixed price of 53 moves per pair when planning.
- Independently choose the next proposal. A separate reader may examine that batch only after the scheduler commits. If it fits, debit actual moves and reveal the gate decision. Only Evidence gets a bin based on the completed results. If it fails to fit, consume the balance and stop without a result. Never provide an audit, full demand, clock, or unobserved length to the scheduler.
- Run the frozen implementation directly and with guarded access to the same checks. Compare each with the restricted implementation on both caps for all six orders in all 8,192 pools, including empty pools. Require agreement on the entire sequence of slots, stages, bins, competition, acceptance, and interruption, the switched slots, completed pairs, and move accounting. Verify the clock bounds separately. Stop on any mismatch.
- Test altered future lengths, clocks, results, and bins with small fixtures. Require identical choices up to and including the first changed check when the observed prefix agrees. Later choices may diverge. Include a reader that attempts to cheat and a case where equal charges hide a different decision.

## Descriptive Checks

Compare Evidence with Stage. Both use balance and gap. Show how the paired uniform gain divides across pools with no order change and with fewer, equal, or more completed pairs under Evidence. Count different switches and wasted moves. These groups depend on the realized schedules.

As a separate diagnostic, compare the [Mean and Fixed rules](../verify/protocol.md) at 64, 128, and 256 pairs. Process proposals in slot order to the specified count regardless of interim results, with the same hard limits of 8,192 and 16,384 actual moves. Apply either positive cumulative payoff or positive payoff and the 160 mixture threshold to a completed target. On interruption neither rule acts on that proposal. Charge identical work within each pair. Also compare the original Evidence readout with taking positive payoff at the last completed check per proposal on its exact trace, retaining the original gate for scheduling. This latter rule differs from Mean at a fixed count. Report actual moves and completed pairs. The same cap does not ensure equal expenditure between different schedules.

For each policy, use the first 1,024 independent audit pairs per switch for gain and the final [audit classification](../evidence/protocol.md#independent-outcomes-and-risk) for certain or possible severe loss. Include unchanged positions as zeros. Report both panel means and paired standard errors across the 8,192 pools for uniform gain differences. Describe border and interior preferences separately. No policy selection or new safety decision follows from these comparisons.
