# Can the Calibration Data Guide Online Spending?

The [first transfer study](../README.md) changed the paths but recovered the same skill each time. Separate risk probes also displaced useful visits on nearly deterministic ground. Test both findings on a fresh sample.

## Mixed Outcomes

Choose two conditions with variable success in 16 pilot histories, IDs 0 through 15. Use 96 new histories with IDs 200 through 295. Keep eight 64-step corridor episodes per history starting at `14000000 + 100 * id`. Even histories use success probability 0.15 and eight visits. Odd histories use one third and two visits. Record the episodes that reach the goal, the source inference counts, and how many states allow each discovered command.

Use a primitive menu, a one-slot skill fit only on successful trajectories, and a one-slot fit that includes unsuccessful trajectories. A timeout scores zero against the source baseline. Keep the same [automatic correspondence](../protocol.md) and 12-step limit. Accept an empty library. Share a computation only when the complete libraries are identical and the search seeds match.

## Target Costs

For each history use the same shuffled calibration labels and streams starting at `15000000 + id` on all seven target laws. Intended motion probabilities are 1, 0.99, 0.97, 0.95, 0.9, 0.7, and one third. The extra cases test the boundary of the spending rule. Sample eight transitions per live state and primitive as before. Treat each distinct successor and a fall as separate outcomes. Count how many of the 1,184 draws differ from the most frequent outcome at their state and action.

- **Full** spends the 96 or 768 primitive calls per state on search. **Any** vetoes commands with a first-step fall. **Whole** vetoes commands with any fall during their first execution. Both read that same full search, falling back to Full when necessary.
- **Adaptive** pays for the [previous probes](../../protocol.md) and gives the remaining calls to search.
- **Gate** chooses Whole before starting search if at most 1/32 of the calibration draws disagree. Otherwise choose Adaptive. Reuse calibration across states and keep it separate from the online cap. Every contending procedure can afford the same 1,184 setup calls. The setup assumes access to every state and is a real cost even on the primitive menu.

For each law, menu, and budget use 12 search seeds starting at `16000000 + 128 * id`. Pair all methods. Score return, goal probability, and risk of any fall from each live state over 64 primitive steps with exact dynamics. Report the 37-state mean and reset values.

Compare Gate with Adaptive for the effect of avoiding separate probes, and with Whole, Any, and Full. Compare each discovery method under Gate. Include empty and identical libraries. Use 1e-8 tolerance for wins, ties, and losses. Average effects within a source history before computing paired standard errors. Separate the seven motion laws, both caps, and both training conditions. This follow-up is exploratory.
