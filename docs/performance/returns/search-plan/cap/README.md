# Can Search Stop at the Last Positive Return Weight?

**The decision cap saved 22.40% to 29.62% of recurrent prediction rows on the two fresh panels. It changed the played policy in 8 of 256 Cliff fits on one panel and 18 of 256 on the other.** Every Lake and Contracts policy matched its uncapped counterpart. Both Cliff panels failed the [planned test](../../../../../crates/bench/compare/budget/return_plan/cap/protocol.md) for preserving every decision. Keep the cap optional.

## Count the Work Saved

A is ordinary search. Use its policy to [fit a return plan](../README.md). M runs a fresh search with that plan. C runs the same search with [a decision limit](../../../../../src/rl/planning/_model.rs) at the last horizon with strictly positive mass. The root has depth zero. A chance afterstate leaves the depth unchanged. At the limit the search keeps the predicted value of a live decision. All three methods finish 128 visits at every root with a choice.

Each row covers 256 paired fits starting at the listed seed. Rows and batches below are means per fit. M used 128 recurrent batches in every fit. The **Fewer** column counts fits where C used fewer recurrent rows. All remaining fits tied. Percentages divide total rows saved by the recurrent rows of M alone or of M plus its ordinary pilot. Depth gives the deepest live decision reached by each method across the panel.

| Task and First Seed | M Rows | C Rows | C Batches | Fewer | Saved | With Pilot | Depth M / C |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Lake, 31847000](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 1,136.59 | 855.03 | 101.02 | 98 | 24.77% | 12.38% | 5 / 5 |
| [Lake, 31848000](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 1,136.18 | 799.64 | 95.29 | 114 | 29.62% | 14.81% | 6 / 5 |
| [Cliff, 31847000](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 4,677.85 | 3,630.18 | 105.91 | 83 | 22.40% | 11.20% | 6 / 5 |
| [Cliff, 31848000](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 4,678.26 | 3,573.17 | 107.50 | 97 | 23.62% | 11.81% | 6 / 5 |
| [Contracts, 31847000](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 128.00 | 95.41 | 95.41 | 148 | 25.46% | 12.73% | 39 / 39 |
| [Contracts, 31848000](../../../../../crates/bench/measurements/index.md#returns-search-plan) | 128.00 | 95.57 | 95.57 | 154 | 25.34% | 12.67% | 39 / 39 |

Training costs are unchanged. A uses two observation streams for dynamics and the critic. Both M and C need a third stream for labels, the pilot, and training paths. Each search also uses one initial batch with one row per root. The percentages above exclude initial rows, training, and observation costs. These counts measure model work. They give no timing estimate.

| Task | Draws per Stream | Roots | Visits per Search | Training Paths | Mean Training Steps, First / Second |
|---|---:|---:|---:|---:|---:|
| Lake | 704 | 11 | 1,408 | 176 | 2,589 / 2,415 |
| Cliff | 2,368 | 37 | 4,736 | 592 | 24,072 / 24,575 |
| Contracts | 128 | 1 | 128 | 64 | 8,192 / 8,192 |

## Measure Complete Policies from Reset

Each return uses the true dynamics over 512 decisions with discount 0.9. Differences show a paired mean and one standard error across the 256 fits. W / L counts gains and losses beyond 1e-9. A single large loss can dominate the mean even when gains are more frequent.

| Task and First Seed | A | M | C | C − M | W / L vs. M | C − A | W / L vs. A |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lake, 31847000 | 0.049506 | 0.050308 | 0.050308 | 0 ± 0 | 0 / 0 | +0.000802 ± 0.000495 | 67 / 47 |
| Lake, 31848000 | 0.049220 | 0.049561 | 0.049561 | 0 ± 0 | 0 / 0 | +0.000341 ± 0.000513 | 72 / 58 |
| Cliff, 31847000 | −9.998561 | −9.984933 | −9.984929 | +0.000004 ± 0.000038 | 4 / 4 | +0.013633 ± 0.009229 | 134 / 26 |
| Cliff, 31848000 | −10.100706 | −10.104735 | −10.111172 | −0.006437 ± 0.006486 | 10 / 8 | −0.010466 ± 0.008581 | 128 / 32 |
| Contracts, 31847000 | 7.932754 | 7.920297 | 7.920297 | 0 ± 0 | 0 / 0 | −0.012456 ± 0.015133 | 9 / 15 |
| Contracts, 31848000 | 7.926954 | 7.932202 | 7.932202 | 0 ± 0 | 0 / 0 | +0.005248 ± 0.018050 | 12 / 9 |

On Cliff, C changed 11 and 20 state choices relative to M. Every changed policy reached at least one changed state. The mean discounted visits to changed states under C were 0.01404 and 0.01254 per fit. Mean downside, counting gains as zero, was 0.000043 and 0.006573. The [paired results](../../../../../crates/bench/measurements/index.md#returns-search-plan) also compare M with A. In the second Cliff panel both learned methods lost to A on 32 fits, but the losing seeds differed.

All 1,536 earlier fits reproduced the previous A and M policies, true returns, training work, weights, and recurrent row counts. C changed 9 Cliff policies on [31843000](../../../../../crates/bench/measurements/index.md#returns-search-plan) and 8 on [31844000](../../../../../crates/bench/measurements/index.md#returns-search-plan). Lake and Contracts again had no changes. The [breakdown by fitted depth](../../../../../crates/bench/measurements/samples.md) (`horizons.csv`) is descriptive. Every Cliff policy change occurred at depth two. At that depth C changed 8 of 22 policies on the first fresh panel and 18 of 39 on the second. These subsets depend on the data used to fit the plan.

## Why Can a Zero Continuation Change Play?

At the last active horizon, the incoming discount after applying the plan is zero. A deeper return cannot flow directly through that edge. Deeper predictions still contribute to the [noise estimate](../../../../../src/alloc/_noise.rs) used in search. Among visit leaders, [final play](../../../../../src/search/_root/_play.rs) compares the log prior plus a multiplier times Q. The multiplier is the square root of the largest visit count divided by the estimated noise, subject to a floor on the denominator.

The multiplier changed at all 31 fresh Cliff roots where play changed. At 12 of them all action values and counts matched exactly. At 19 at least one Q changed by more than 1e-9. Only one changed root also had different final visit counts. The final trees cannot tell us which statistic changed first.

The [follow-up analysis](attribution.md) holds M's visits and Q fixed and substitutes C's final multiplier. It reproduces C's action at 26 of the 31 changed roots. The largest loss falls among the other five. A separate two-action test shows how a packet can change the outcomes a chance node covers even when every prediction error is zero.

- **Cliff 31847070, state 21.** Actions 0 and 1 both received 48 visits in both searches. Q and priors matched. Raising the multiplier from 2.67113 to 2.69109 moved the score of action 0 relative to action 1 from −0.00059 to +0.00597. C played 0 and lost 0.00557 from reset.
- **Cliff 31848185, state 22.** C shifted 32 visits from action 0 to action 1. Action 1 joined action 2 in the lead and won. Q and the multiplier also changed. The return rose by 0.00147.
- **Cliff 31848232, state 15.** The largest loss came from one changed move. Visits stayed at 48, 48, 16, and 16. The Q of action 1 rose from −10.17116 to −9.68286 and overtook action 0. C changed the move from 0 to 1. Return fell from −11.37932 to −13.03972, a loss of **1.66040**. C saved 1,746 recurrent rows on this fit and still needed 128 batches.

The last switch sends one of three equally likely outcomes to state 27 instead of state 14. At state 27 both policies risk a fall on one of three outcomes. Expected discounted visits there rose from 0.04257 to 0.09286. A step costs one and a fall costs another 99. The increase in expected discounted falls from 0.01419 to 0.03095 explains 1.65972 of the loss. Extra steps explain the remaining 0.00068. The offline check recomputes this split for every changed Cliff policy.

## Inspect a Fit or Rebuild the Archive

The [panel table](../../../../../crates/bench/measurements/samples.md) (`panels.csv`) gives work per fit, counts across all roots, and counts at roots where C changes the action chosen by M. The [paired table](../../../../../crates/bench/measurements/index.md#returns-search-plan) lists every losing seed for each comparison. Each `rows-*.csv` contains all 256 fits, including unchanged policies. In a policy column, a single letter repeats that earlier policy in the same row. The `evidence` column stores the root statistics for every action change between M and C. Use `--fit` to expand these into named fields in action ID order.

Run from the repository root. The offline check verifies both archived controls against the [previous cross](../cross/README.md), checks all 9,216 true returns with the [independent oracle](../../../../../crates/bench/compare/budget/return_plan/readout/truth.py), and rebuilds the summaries. Omit `--fit` to check the archive without printing one fit.

```sh
study=crates/bench/compare/budget/return_plan/cap
root=docs/performance/returns/search-plan
python3 -BS "$study/test_review.py"
python3 -BS "$study/review.py" "$root" "$root/cap" --fit Cliff 31848232
```

To compare every field against fresh searches, continue in the same shell.

```sh
(
  set -eu
  out=$(mktemp -d)
  cargo test --locked --release -p arbolearn --example budget pooled::return_plan::cap::
  for panel in replay_a replay_b fresh_a fresh_b
  do
    cargo test --locked --release -p arbolearn --example budget "pooled::return_plan::cap::$panel" \
      -- --ignored --exact --nocapture --test-threads=1 > "$out/$panel.log"
  done
  python3 -BS "$study/review.py" "$root" "$root/cap" --replay "$out"
)
```
