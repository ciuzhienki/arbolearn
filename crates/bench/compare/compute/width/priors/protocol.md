# Does a Root Need Its Own Width?

A wider root can admit a better action but leave too few visits to identify it. Test whether two fitted forecasts can predict which width will help. The [earlier comparison](../README.md) used the mean prior for every winning fixed policy but a single forecast for adaptive search. Here only the number of candidates changes. Each root receives its own full visit budget. No policy moves visits between roots.

## Shared Search

Use the original [tasks and fitting procedure](../protocol.md) for irreversible contracts with 32 offers and inventory with 24 orders. A pool has eight decisions. The contract menus have independent fits. Inventory uses distinct live states sharing a fit. Use three independent sets of 16 observations per legal row, with Bernoulli trials for contracts. Each pool costs 12,288 observations on contracts or 27,648 on inventory, shared across all decisions about width. Use the same fitted transitions, critic, and two forecasts for every search at a root.

Preserve the [original winners](../../../../measurements/samples.md) (`../selected.tsv`), including their interior PUCT rule, first-play reduction of 0.2, and depth limits. Depth counts recurrent edges including chance edges.

| Task | Visits | PUCT Constant | Depth Limit | Original Width |
| --- | ---: | ---: | --- | ---: |
| Contracts | 32 | 0.4 | None | 8 |
| Contracts | 128 | 0.4 | None | 2 |
| Inventory | 32 | 1.25 | 4 | 2 |
| Inventory | 128 | 0.4 | None | 2 |

Use Sequential Halving with zero root noise. At every decision node, use the exponential of the standardized mean of the two forecasts. A constant row gives a uniform prior. Retain the first k actions by this prior at the root with the library's tie order. Test widths 2, 3, 4, 6, 8, 16, and the full menu. Shuffle search order per pool and visit budget. No signal can exclude an action from the prior ordering.

## Width Rules

The signals use only the forecasts for that root. The entropy signal is the natural entropy of the normalized mean prior before storage rounding. Multiply by a million and round to the nearest integer with half steps up. The overlap signal counts actions whose higher forecast reaches the best lower forecast minus a margin. The margin is the larger of 1e-9 and one quarter of the full range across both forecasts. This predictor gives no coverage guarantee.

For a given signal, choose one width at or below a threshold and a different width above it. Test both directions. Consider distinct observed thresholds with at least one eighth of development roots on either side. Choose the thresholds whose lower branches come closest to one third and two thirds of the roots. Break ties toward the smaller threshold and deduplicate. If no split is feasible, substitute the seven constant rules for that signal and mark them by equal widths.

Commit the sources, protocol, worker digest, and four distinct seed digests before development. Generate a disjoint panel for each phase. Use 64 pools per task for development, 64 for validation, and 1,024 in each of two blind panels. A fresh fit changes observations and the underlying rates or demand. The task families remain the same.

Within each task and visit budget, rank the seven constants on development. Keep the best two. Rank each signal separately and keep its best rule. Use validation to choose one constant and one adaptive rule among their respective finalists. At either stage minimize mean regret, then total recurrent rows, then the tuple of signal name, threshold, lower-branch width, and upper-branch width in ascending order. The constants use the name `fixed` and threshold zero. Freeze these decisions before releasing either blind panel. Do not inspect either panel until both finish. This is local withholding without an external custodian.

The tuning costs differ. Each signal can score 84 rules on development, for up to 168 adaptive rules versus seven constants. All use the same seven recorded searches per root. Only four finalists reach validation. Report the blind outcomes of all seven fixed widths descriptively without changing the selected control. Report the number of candidates per family, the realized branch counts, and the development winner for each signal separately on blind data. These comparisons describe tuning within a fixed search grid. They do not equalize the number of rules considered.

## Accounting and Controls

Every root starts fresh at each width. A rule selects exactly one complete search from these independent runs on identical inputs. This is possible because width is chosen before search. Charge one initial row and every recurrent row of that run. Count all visits, including cached visits. Unused calls expire. Require exactly one recurrent row per visit in every unrestricted search. On inventory at 32 visits the common depth limit can reduce actual calls. This primary comparison guarantees only equal visits. An edge at the limit can reuse a value without a new model row. Report the difference and the number of pools with equal calls. Also replay all seven widths without the depth limit in this cell only. Use the same frozen choices. This descriptive comparison costs exactly 33 rows per root and uses the original width with an altered horizon.

Charge all seven runs and the extra horizon to collection. In total the design runs 609,280 root searches and 42,893,312 visits, including development and validation. Measure the common fit and each batch of eight searches, including configuration and recommendation. Report the number of signal evaluations separately. Exclude signal computation, offline enumeration, graph inspection, and file operations from search timing. A fixed table lookup replaces live allocation in the analysis. These times do not estimate deployment latency.

Compare the selected adaptive policy against the validation winner among constants, the original winner, and a one-position cyclic shift of its own assigned widths within each pool. Root i gets the width of the following root with wraparound. This last control keeps the exact multiset of widths. It tests whether width follows the right state. The adaptive policy uses only its own state.

## Evidence

Evaluate exact discounted return of the chosen action with optimal continuation, discount 0.9, and Bellman residual at most 1e-12. Regret is best return minus chosen return. Count admitted and visited optima, optimal choices, and changes in width. Allow absolute differences up to 1e-9 for optimality and ties. Count individual regret increases strictly above 0.5 on contracts and 0.05 on inventory as severe. Report the worst increase, the number of affected pools, and one-sided exact binomial upper bounds on the probability of any severe increase per pool. Use marginal 95% coverage and, for the 12 primary comparisons, simultaneous 95% coverage by Bonferroni correction.

First average paired changes in regret within each pool. Use the 2,048 independent pool means for two-sided paired Student tests and marginal 95% intervals. Assign probability one to a constant sample. Correct by Holm at 0.05 across two tasks, two budgets, and three controls, even if some controls coincide. A comparison passes if corrected probability is below 0.05 and regret falls on each blind panel. Require all three comparisons in a setting to pass for evidence that state-specific widths help there. Show the three-way decision for each setting and flag any constant fallback. Such a fallback cannot establish a benefit of adaptation. Report serious losses and actual calls separately. No result here by itself changes a default.

Independently regenerate state draws, exact action labels, the two forecast signals, mean-prior candidate masks, and method order in Python. Check the full distribution of visit counts against the halving quotas, require a recommendation with the highest visit count, and audit depth and charges. The audit does not reconstruct score order within ties on visit count. Rebuild the selection from development and validation before scoring the blind files. A second CPU can repeat all jobs and check every field except elapsed times. Save the archive digests, worker digests, architectures, and table digests together. Reject duplicate archives when checking a repeat. Only claim replication if that comparison runs and passes.
