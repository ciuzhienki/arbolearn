# Training a Policy with a Fixed Number of Backward Rows

A four-row update learns from the same paid moves as the [paired student and teacher](../README.md). The sampling law lets us recover exact expectations for discrete scores. The student uses a smooth surrogate for differentiation. Accuracy of its learned policy remains an empirical question.

**Keep these methods in research.** Across two new panels of 128 games, the four-row Mean4 met the median criterion in the `noninferior` test against Mean at β=1. Severe losses occurred in 19 games of the first panel, beyond the 10% tolerance. At β=2 both median intervals were entirely negative. The best paired candidate failed its margin against the selected competitors at both temperatures. The CPU cost was higher than the selected alternative with the same queries on each machine.

| `β` | Paired Method | Same Queries | Mean KL Difference (`a` / `b`) | Median Fit Time Ratio (HW4 / HW1) |
|---:|---|---|---:|---:|
| 1 | Mean4 | Log4 | +3.66 / +17.01 | 1.187 / 1.129 |
| 2 | Mean3 | Hajek4 | −86.97 / −87.67 | 1.549 / 1.448 |

The two KL differences correspond to panels `a` and `b`, in millionths of a `nat`. A positive difference favors the paired method. On the separate β=1 acquisition benchmark, requesting a small paid set took 4.83% of dense service time by median group, or 48.75% including startup, history generation, and shutdown. Several training algorithms can use this reduction. It cannot explain a preference among them.

* [Interpretation and costs](games/results.md) and [full tables](games/tables.md) cover 28 methods, two temperatures, and both CPUs. [Reproduction](games/reproduce.md) separates offline checking, archive verification, new training, and actual teacher calls.
* The [student and teacher](games/learning.md), [controls](comparators.md), [tuning revision](games/revision.md), [data](games/panels.md), [evaluation](games/assessment.md), and [time limits](games/costs.md) were specified before opening the two panels.
* [Integer compression](precision.md) and an [independent numerical diagnosis](repair.md) distinguish exact conditional averages from changes in paired random streams.
* [Order](../../erase/README.md) explores integrating out more randomness at the same query cost. It has a separate error and timing experiment. The learner's Ordered control uses the earlier [linear calculation](../../linear.md).

**Next useful test.** For a decision objective, compare the fixed simple controls and a stronger move-specific student on a different teacher or task family, matching total acquisition and training time. Include an objective that directly values the recommended move. Keep all old panels open for development. New draws from this generator alone cannot test transfer to other dynamics.
