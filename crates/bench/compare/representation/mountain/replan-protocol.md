# Separate Forecast Length From Commitment

Freeze the [return study](return-protocol.md) training blocks, full model, position history, and largest absolute displacement rule. Change two variables. At each decision simulate three constant commands for H predicted steps each, then execute the chosen command for D real steps or until episode end. Test every pair H ≥ D from 1, 2, 4, and 8. Charge all 3H predictions even near the deadline. Keep the same 200-step physical limit. Compute costs can differ.

Use 64 new evaluation resets per original fit starting at 31,000,600 + 1,000b for blocks b from 0 through 7. The resets are disjoint from training, validation, the previous tests, and the smoke check. Use the same resets for every cell. Do no further selection. Report actual return, goals, decisions, and predictions. Use block means for paired differences and standard errors.

Split the return difference between (2, 2) and (8, 8) through (8, 2). Compare (8, 2) with (8, 8) to change commitment alone. Compare (2, 2) with (8, 2) to change forecast length alone. Report adverse changes and recoveries, including all other fixed cells. This decomposition refers to the specified path through the grid.

Add one event rule to (8, 8). Interrupt after an interior step if the previous and current observed position changes have strictly opposite signs. A zero change does not trigger. Decide again from the current observation for the rest of the interval. Resume the original schedule at each multiple of eight, charging every extra decision and its full forecast.

Use the three earlier (8, 8) timeouts on seeds 31003334, 31003345, and 31005357 for diagnosis only. For each seed also insert just one review after t physical steps, for each t from 1 through 199 excluding multiples of eight. This gives 175 separate interventions per seed. Restore the original schedule at the next multiple of eight. Measure switches and successful interventions. The best times use hindsight and never supply a policy or a parameter for the fresh panel.
