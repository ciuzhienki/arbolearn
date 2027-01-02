# Identify Which Changed Actions Matter

This follow-up explains the existing panels after seeing the returns. Keep A at eight visits as the common reference for classifying decisions, even on the two Contracts fits whose short policies differ. Compare the ordinary and fitted search policies at **128 visits**. Every disagreement belongs to exactly one class.

| Class | Ordinary Search | Fitted Search |
| --- | --- | --- |
| Restore | Changes the short action | Keeps the short action |
| Add | Keeps the short action | Changes the short action |
| Replace | Changes the short action | Chooses a third action |

Starting with the ordinary long policy, replace each subset of the three classes with the fitted actions. Keep agreeing decisions fixed. Score all eight policies for 512 steps from reset on the true dynamics, the search model A, and the pooled model A+C. This last model has seen the extra data used for fitting. Neither model is an independent judge. Always use the true environment to measure quality.

Average each class's marginal contribution over all six orders. Check that the three effects sum to the long policy difference. These effects allow one change to alter how often another state is visited. Separately compute the exact state contributions under the fitted policy's discounted occupancy with the ordinary long continuation. These attributions answer different questions. Report individual fits, aggregate gains and losses, and paired standard errors by environment and panel. Keep the original control criteria. These interventions diagnose policy differences after search. They cannot separate all changes to internal allocation from changes to leaf estimates.
