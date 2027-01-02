# Propagating a Forecast through Two Decisions

## Question

Can a change to the backup recover useful first decisions even when every supplied forecast is calibrated? Separate paying for evidence, summarizing it, and acting on that summary. This is an exact synthetic mechanism check with no panel, tuning, or statistical test. [Greedy backups](../backups/README.md) and [root cuts](../cut/README.md) motivate the question. Their observations and thresholds stay separate.

## Timing and Information

Choose a certain payoff or accept a contingent contract. The contract has four rows and two columns. Each cell has a fair independent binary forecast class. Its success probability is 1/4 for a low class and 3/4 for a high class. Each paid probe reads one class. Root planners know the menu and this forecast model. They cannot observe the actual success bits when choosing the contract. After acceptance both players see every class, including those left unread. The second player observes the first player's action. The contract pays its selected cell's zero or one.

- In Offer, choose a service row and let the opponent demand either of its two guarantees. Use max over rows and min over columns. The certain payoff is 5/8.
- In Demand, let the opponent name a request and choose a fallback supplier. Use min over rows and max over columns. The certain payoff is 3/8. This dual checks the sign convention. It supplies no independent replication.

Compare three public protocols. For **Independent**, draw an independent uniform integer from one to four per cell. Success requires the draw to be at most one or three according to class. Both players see all outcomes before choosing the row. **Shared** uses the same draw for every cell and the same disclosure time. **Delayed** uses independent draws, revealing outcomes only after choosing the column. Utility always assumes optimal subsequent decisions given the permitted information. In all three cases a root probe gives exactly the same class. A rule conditioned on the protocol needs external knowledge of it.

## Comparisons and Cost

Pay for zero, four, or eight distinct classes. For four probes compare all placements up to relabeling rows and swapping columns within each row. Include the best adaptive placement as an optimistic bound from an offline dynamic program. Never use outcome labels for choosing probes in the fixed comparisons. Leave unobserved cells legal. Their marginal success probability is 1/2.

Use the first action's score to accept only if it exceeds the certain payoff. Compare an average, one optional redraw, and the mover's best action, reducing inside rows first. Offer's inner mover minimizes the root payoff. Demand reverses both signs. Test maximizing on the observed support alone and with one initial prediction of 1/2 per internal decision. Compare distribution calculations for independent success and for a shared threshold. Apply each to every protocol. Include optimal direct choice without probes and the best possible decision based only on the number of high forecasts. This last reference allows arbitrary recalibration of the average.

Use exact rational arithmetic. Enumerate all 256 class assignments equally, with a separate outcome oracle. For each rule report the value with full information about the classes, the best value conditional on purchased classes, the best value conditional on its scalar summary, and the actual value under the fixed threshold. Account for these differences separately. Record actual paid forecasts and a break-even price against zero probes before planner overhead. No wall-time, equal-memory, or deployment claim follows.

Continue mechanism work only for a strict gain over the best count-based response on the same evidence and a change of winner when dependence or disclosure changes. If the independent formula fails under its stated assumptions, check the oracle and arithmetic before drawing conclusions. Ties or a gain only over a poorly calibrated threshold give no case for another experiment. This stage budgets one exhaustive calculation with independent tests and one correction for a mathematical or implementation error. No training, empirical extension, or blind data are allocated.
