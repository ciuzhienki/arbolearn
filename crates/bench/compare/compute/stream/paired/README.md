# Can Two Parts of a History Confirm an Action Change?

Stop at development. On short inventory runs, both rules trailed random replacement of the same number of actions in mean return. Each rule suffered four severe losses against the fixed neural policy in 64 fits. Random replacement gave expected counts of 3.76 and 3.57. The smaller loss counts relative to full planning give little evidence that the rules chose safer replacements than chance.

This pilot reuses the first 32 development fits from each [training schedule](../menu/protocol.md) on each task. It uses no validation or test scores. These development observations had already contributed to the earlier study. Results describe this sample only.

## Development Screen

Each row combines the two schedules with equal weight, giving 64 fits. The first three numbers are mean discounted return changes against a fixed average, the exchange control, and a planner using all supported actions. The next three count severe losses against the fixed average. Exchange gives an expected count over random subsets. The last column counts severe losses of the rule against the full planner. A severe loss exceeds 0.05 on lake or 1 on inventory in the mean over live starts or at reset. Each fit counts at most once per comparison.

| Task | Updates | Rule | Against Fixed | Against Exchange | Against Planner | Rule Losses | Exchange Losses | Planner Losses | Rule Losses to Planner |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | 768 | Agreement | +0.00516 | +0.00297 | −0.00507 | 0 | 2.40 | 5 | 10 |
| Lake | 768 | Gap | +0.00374 | +0.00225 | −0.00649 | 0 | 1.18 | 5 | 9 |
| Lake | 1,536 | Agreement | +0.00673 | +0.00372 | −0.01698 | 2 | 2.23 | 3 | 20 |
| Lake | 1,536 | Gap | +0.00980 | +0.00578 | −0.01391 | 0 | 0.74 | 3 | 18 |
| Inventory | 768 | Agreement | +0.506 | −0.060 | −1.806 | 4 | 3.76 | 21 | 32 |
| Inventory | 768 | Gap | +0.336 | −0.159 | −1.976 | 4 | 3.57 | 21 | 31 |
| Inventory | 1,536 | Agreement | +1.279 | +0.432 | −1.304 | 1 | 6.20 | 19 | 25 |
| Inventory | 1,536 | Gap | +0.931 | −0.007 | −1.652 | 2 | 6.925 | 19 | 28 |

Before scoring, the pilot required both a positive advantage over exchange in every task and budget and fewer severe losses than full planning on each task across budgets. Both rules missed the first condition. The same check failed with a preset exponential average. Neither rule warranted a blind run. The [summary](../../../../measurements/samples.md) (`summary.tsv`) also shows that the planner with a tuned minimum count led both rules in all four combined settings.

These are paired sample means without uncertainty intervals. Short inventory Agreement scored +0.075 against exchange on Steady and −0.195 on Late. Long inventory Gap scored +0.310 and −0.324 respectively. The pooled differences of −0.060 and −0.007 fail the screen but cannot establish that the rules are worse.

## How the Policies Differ

This pilot uses the archived All branch, the first of the two training variants. Its network trains with all legal successor actions. The fixed policy uses one parameter average and requires one observation of its action at deployment. Pick the highest mean return among eight averages on even development offsets for use on odd offsets, then reverse roles. Repeat by task, budget, and schedule. Choose the tuned planning threshold among 1, 2, 4, and 8 in the same way. See the [choices for each fold](../../../../measurements/samples.md) (`folds.tsv`). Keep the first candidate within `1e-10` of the maximum. The preset average starts at the first checkpoint and uses incoming weight 1/4.

Full planning uses 256 steps of value iteration over actions with at least one observation. Each state where this policy differs from the fixed policy offers a replacement. Plan again on odd and even sweeps separately. Both halves sample the early and late exploration phases. They have disjoint observations but share the preferred actions and contribute to the full proposal.

- **Agreement** accepts when both halves also pick the proposed action. The original action may be absent in a half.
- **Gap** requires both actions in both halves. In each half the proposed action must exceed the original by more than `1e-10` in planning Q. A third action may score higher.
- **Exchange** averages over every subset of proposals with the same number of changes as the rule on that fit. Each fit has equal weight. This diagnostic controls how many actions change. It uses true returns only for scoring.

Each [planning Q difference](review.py) assumes the half planner can optimize every later choice. The deployed policy retains the fixed action wherever a proposal fails the screen. Consider a choice between taking 5 now and moving to a state worth 10 under the plan but 0 under the fixed policy. With discount 0.95 the planning difference is +4.5. Changing only the first action loses 5.

In the summary, `offered` and `accepted` count states. The `changed` column counts fits with a replacement. The `subsets` column counts evaluations before caching. The `exchange_severe` column sums each fit's fraction of severe subsets. The `full_severe` and `tuned_severe` columns compare planners to the fixed policy. The final columns count severe losses by the rule against each planner.

The screen evaluates entire policies. It includes fits with no accepted changes. Both the empty subset and the complete set give an exchange difference of zero. For example, Gap changed only 25 of 64 short lake fits. Its advantage over exchange was 0.00225 across all fits and 0.00577 among those 25. The latter conditions on the rule's choices.

## Is There Enough Evidence to Estimate Risk?

For each proposal, replace only that one action and measure the change from the selected fixed policy. The [coverage table](../../../../measurements/samples.md) (`coverage.tsv`) covers the selected fixed policy. It separates missing estimates, a minimum gap at most `1e-10`, and larger gaps. The `nonpositive` columns treat positive differences through that tolerance as ties. It gives action counts, severe action counts, and mean return changes for each group. A fit may contribute several changes and both budgets share histories. Effects of combining changes can differ from single changes.

A follow-up diagnostic ranks proposals by two risk scores. The count score adds the reciprocals of the two actions' full counts. The gap score negates the smaller planning Q difference across the two halves when both are available. Larger scores predict greater risk. Area under the ROC curve gives the chance that a severe change scores higher than one without a severe loss, with half credit for ties. The pooled area uses all available actions. The within-fit area weights fits equally among those with both outcomes. The `events` and `mixed` counts refer to fits with a severe change and fits with both outcomes, respectively. Missing areas appear as `na`.

The first two fractions below count proposals missing at least one gap estimate among all proposals and among severe single changes. The count score covers all proposals. The gap score excludes missing estimates. The final two columns use only fits that allow a comparison within the same history. High pooled values can reflect differences across fits.

| Task | Updates | Missing | Missing among Severe | Count Area | Gap Area | Mixed Fits for Gap | Gap Area within Fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | 768 | 266/365 | 5/8 | 0.450 | 0.453 | 2 | 0.500 |
| Lake | 1,536 | 211/417 | 5/9 | 0.396 | 0.572 | 3 | 0.667 |
| Inventory | 768 | 301/373 | 36/41 | 0.532 | 0.555 | 2 | 0.500 |
| Inventory | 1,536 | 209/363 | 27/41 | 0.566 | 0.706 | 11 | 0.674 |

The long inventory runs have the highest gap area, with little evidence about most proposals. Inventory proposals missing a gap had the highest average return changes when applied individually, +0.713 and +0.872 across the two budgets. They also accounted for most severe losses. Restricting the analysis to proposals with two gaps excludes both large opportunities and large risks.

For a single fixed rule with independent fits and a common event probability, zero events give a one-sided 95% upper limit of `1 - 0.05^(1/n)`. That is 8.94% for one schedule with 32 fits and 4.57% for 64 fits. Even under those assumptions, allocating the error equally over the eight displayed comparisons raises the latter limit to 7.62%. The schedules can differ in risk and the two folds reuse histories for selection. These illustrative limits cannot certify a 5% ceiling here.

A more informative experiment would freeze the proposal and incumbent before collecting independent evidence. Randomly divide an equal sampling budget between their actions. Compare the resulting choices with a uniform allocation at the same cost and equal numbers of accepted changes. Report the share of proposals that can be scored and the risk of the resulting policy across all fits. This separates a lack of information from poor ranking among supported actions.

## Reproduce

Run the ordinary tests without records. For the pilot review, restore `development.jsonl.xz` and `late_development.jsonl.xz` from the [menu archive](../menu/calibration.sha256). The reviewer checks both complete file hashes, then uses only the first 32 records of each. It verifies the sampled transitions, full plans, and prediction inputs. It checks all three tables and prints the summary.

```sh
set -euo pipefail
d=crates/bench/compare/compute/stream/paired
python3 -BS "$d/test_review.py"
python3 -BS "$d/review.py" --records "$d/../menu/records" | diff -u "$d/summary.tsv" -
```

The two inputs total 6,073,332 bytes. The [existing training procedure](../menu/README.md#reproduce) can regenerate them through the calibration step. The pilot added no network fits or simulator samples. It rebuilt 512 empirical models across 128 task histories, two budgets, and two halves. It evaluated 12,800 exchange subsets before caching across both fixed controls. Deployment would need the fixed policy, the full plan, and two half plans to construct a single action table.

On a shared Linux x86-64 host with [HW4](../../../../measurements/hardware.md) and Python 3.15.3, a single review process took 63.8 seconds elapsed and 63.2 CPU seconds. Its peak resident set was 34,236 KiB. This measurement includes policy scoring, exact exchange, verification, and the Python runtime. An earlier isolated run took 45 seconds. Neither time estimates deployment latency. A separate reconstruction of the counts, returns, and ranks agreed on all 204 coverage statistics, including missing entries.
