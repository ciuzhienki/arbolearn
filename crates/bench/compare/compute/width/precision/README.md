# Choosing Which States to Search

**With 40 model rows per pool, the score reduced mean regret per menu from 0.505 to 0.435 against the selected fixed schedule. It took 0.58 microseconds longer per pool.** Searching the four least sampled menus recovered 92% of that improvement with a cheaper scheduling step. The risk limit uses the initial actions as its reference. Relative to the fixed schedule, 31.96% of all pools and 41.06% of pools with changed actions had a loss above 0.5. The worst loss was 6.463. Keep the rules experimental. These results apply to independent uniform contract rates and serial two-visit searches.

We tested the same contract graph as the [earlier risk study](../switch/README.md). A pool has eight menus with 32 offers each. Every offer has two initial forecasts, each based on n trials. Every menu independently draws n from two equally likely sample counts. We developed and validated on 4 or 16 trials, then tested on 2 or 8. This changes forecast precision and samples new offers. The task, graph, latent rate distribution, and interpretation of the forecasts stay the same.

## Decisions and Evidence

Before search we can estimate how much 16 future observations would change each offer's posterior mean. The [score](protocol.md#estimating-search-gains) bounds expected gain from comparing three challengers to the initial choice. It adds an upper bound for each challenger, so the same uncertainty in the initial choice enters three times. This sum remains an upper bound because the maximum positive change cannot exceed the sum of positive changes. It can overstate the opportunity when several challengers benefit from the same decline in the fallback. All methods know the initial sample counts. The scheduler has no access to payments, true rates, or outcomes.

Select the initial offer by combined forecast count with a seeded uniform draw for ties. Search always includes it first. Each offer searched costs two visits. These visits reveal a payment count. Recommend the largest total across the two forecasts and the payment count. All schedules then use the same [shared limit](../switch/protocol.md#conditional-loss) to accept or reject changes. It aims to keep predicted risk of any loss above 0.5 against the initial choices at or below 5% in each pool. The risk calculation assumes independent offers with a known uniform prior and stable execution.

## Blind Results

The [paired table](../../../../measurements/samples.md) (`paired.tsv`) gives descriptive 95% normal intervals for mean gains. Its one-sided risk bounds use a tail probability of 0.05/6. Use the [registered tests](../../../../measurements/samples.md) (`tests.tsv`) for decisions.

The two independent panels contain 4,224 pools and 33,792 menus. The table gives means per menu for regret, means per pool for model rows and decision time, and counts of pools with a loss above 0.5 relative to zero search. The [cost matrix](../../../../measurements/samples.md) (`costs.tsv`) separates coverage, hits, and scheduling. The [paired outcomes](../../../../measurements/samples.md) (`paired.tsv`) include each control's largest loss.

| Schedule | Regret | Rows | Microseconds | Severe Pools |
| --- | ---: | ---: | ---: | ---: |
| Zero search | 0.759678 | 8 | 5.86 | 0 |
| Fixed two offers everywhere | 0.505224 | 40 | 31.76 | 94 |
| Fixed four on the first four menus | 0.546699 | 40 | 30.99 | 80 |
| Fixed eight on the first two menus | 0.635044 | 40 | 30.66 | 58 |
| Four offers on four random menus | 0.544897 | 40 | 30.86 | 84 |
| Four offers on the four smallest counts | 0.440859 | 40 | 30.81 | 85 |
| Four offers on the four highest scores | 0.435316 | 40 | 32.35 | 89 |
| Four offers everywhere | 0.355089 | 72 | 56.01 | 124 |
| Two offers on the first four menus | 0.624628 | 24 | 18.86 | 62 |
| Four offers on the first two menus | 0.648965 | 24 | 18.48 | 51 |
| Shorter prefix by score | 0.575440 | 23.78 | 19.88 | 47 |
| Same prefix shifted one position | 0.669661 | 23.78 | 20.08 | 48 |

Five of six [registered tests](../../../../measurements/samples.md) (`tests.tsv`) passed at a one-sided Bonferroni tail of 0.05/6. We required both panel directions and the combined bound. Mean tests use approximate normal intervals. Timing has its own [block estimates](../../../../measurements/samples.md) (`timing.tsv`).

1. Score improved return against all three fixed schedules at 40 rows. For two, four, and eight offers, the per-menu gains were 0.069909, 0.111384, and 0.199729. The corresponding lower bounds were 0.061988, 0.103679, and 0.190221. These three inequalities formed one joint requirement.
2. Against four random menus the gain was 0.109581 with lower bound 0.101027. Fixed four and random have the same marginal distribution under random menu order. They share the menus and constitute correlated evidence.
3. Against smallest count the gain was 0.005544 with lower bound 0.002594. The individual panel gains were 0.006720 and 0.004367. The second panel alone barely cleared zero with lower bound 0.000115.
4. Against zero search the gain was 0.324363 with lower bound 0.313735.
5. Against zero search there were 89 affected pools, or 2.11%. The exact upper bound was 2.70%. Among the 3,677 pools with a changed action, 2.42% were affected. The rate over all pools determines this test. Mean predicted risk was 1.98%. The generator used the same prior and independence assumptions as the guard. This check cannot show how the guard handles correlated offers or a different prior.
6. Timing failed in both panels. The [selected fixed schedule](../../../../measurements/samples.md) (`selected.tsv`) with two offers everywhere was faster by 0.583 microseconds on average. The lower bound on fixed time minus score time was −0.714 microseconds. It remained negative at lags 0 and 16.

### What the Score Added

The two allocation methods chose different menus in 1,676 pools. This replaced 1,957 of 16,896 selections. Only 759 pools had different final choices. Both methods searched 14,581 menus with n of 2 and 2,315 with n of 8. A post hoc check showed the same mix within every pool. There were 465 replacements within the lower tier and 1,492 in the higher tier. To reproduce this check, read n from each `R` row and compare positive visits in the fourth field of each menu cell on the `score` and `count` decision rows.

Mean gain from smallest count over fixed two was 0.064365, or 92.1% of the gain from score. Smallest count averaged 30.81 microseconds per pool, below fixed two at 31.76 and score at 32.35. Its time was lower in both panels. These comparisons are descriptive. The timing test compared only score with fixed two. Here the expected number of low-count menus equaled the four search slots. The results might change at other proportions.

The [associations](../../../../measurements/samples.md) (`association.tsv`) help separate differences across sample sizes from ranking within one size. With four offers searched everywhere, the Pearson correlation between score and gain was 0.362 before protection and 0.332 afterward. After protection the correlations within sample counts 2 and 8 were only 0.048 and 0.159. The shared decision couples observations in a pool. These are descriptive correlations.

A score of 2.293412 is common when n is 2 and all four leading offers have perfect counts. Under full coverage the mean score at this precision was 2.247, while the mean gain before protection was 0.861. For menus selected by score, protection rejected 38.6% of proposed changes at n of 2 and 44.1% at n of 8.

### Coverage and Failures

- Fixed four included a best offer in 17,566 menus but selected one only 12,006 times. Score included a best offer in 17,503 menus and selected one 12,421 times. On a skipped menu coverage means the fallback was optimal.
- Against fixed two, score won on 3,435 menus and lost on 2,454. Losses above 0.5 affected 1,528 of the 33,792 menus and 1,350 pools (31.96%). Gains above 0.5 affected 2,658 menus and 2,117 pools. Only 3,288 pools had any changed action, so at least 179 contained both a large gain and a severe loss. A severe loss on one menu need not imply a net loss in its pool. The worst was 6.463 in panel B, pool 1,243, menu 7, choosing offer 21 over 6. All indices start at zero. Even against smallest count 243 pools (5.75% of all pools and 32.02% of the 759 changed pools) suffered such a loss. The limit against zero search gives no protection against either of these alternatives.
- Against zero search the worst loss was 1.958 in panel A, pool 169, menu 0. Searching four offers everywhere reduced regret by another 0.080227 but required twice the visits. Its 72 rows and 56.01 microseconds give an unmatched higher-cost reference.

### Savings Diagnostic

[Validation](../../../../measurements/samples.md) (`selected.tsv`) chose the shortest prefix covering half of the top four scores. Because scores are positive and ordered, this takes at most two menus. It searched one menu in 116 pools and two in 4,108. Most pools thus used exactly the lower fixed budget. The policy spent 100,448 model rows across both panels and left 68,512 visits unused against the 32-visit limit. Both lower fixed schedules used 101,376 rows.

The savings method gained 0.094221 over shifting its placement while keeping the same number of searches. It gained 0.073525 over the selected low schedule with four offers and 0.049188 over the other low schedule. It took more time than either low schedule. It also lost 0.140124 relative to the main score allocation. The shifted rule depends on the neighboring menu's placement. These comparisons do not establish a latency gain or an optimal stopping rule.

## Measurement and Limits

The [power check](../../../../measurements/samples.md) (`power.txt`) used 16,384 independently simulated pools and no model calls. It estimated a paired gain over smallest count of 0.006318. The approximate gain detectable with 80% power was 0.004190. Of 1,024 paired samples with replacement, 99.1% passed the five quality and risk tests. This estimate assumes the specified generator and has uncertainty from the finite simulation. It cannot evaluate the latency test. The simulation and power calculation took about 23 CPU seconds with Python 3.12.12 and repeated successfully with Python 3.11.18.

The 384 development and validation pools cost 110,592 model rows. The two blind panels cost 1,755,328 rows. We measured all blind methods separately. A shared forecast and payment fit required 31,698,432 Bernoulli observations across all panels, including 28,140,288 blind observations. Each search used its own initial row on every menu. An omitted search still paid that row. The `fit_draws` column charges only the two forecasts to standalone zero search, or 10,838,784 blind observations. Other policies used the common fit with payments for every offer, including skipped menus. Only the paid prefixes reached the scheduler's final protection step.

One pinned [HW1](../../../../measurements/hardware.md) core ran synchronous decisions on AArch64 Linux with glibc 2.43. Both blind panels ran before compression. A block of twelve pools balances method positions and immediate predecessors within pools. We excluded output from the decision clocks and made no assumption of a completely idle host. The paired timing analysis uses block means and separate dependence estimates within each panel. The estimator applies Bartlett weights through lag four. We checked the calculation by summing squared moving sums, including partial windows at each end.

The scheduling and protection columns are parts of `decision_us`. Score spent 1.672 microseconds scheduling and 0.292 protecting each pool. Smallest count spent 0.132 and 0.283 respectively. Fixed two spent 0.049 and 0.433. Fitting averaged another 146.71 microseconds per pool. The `table_us` column totals table preparation across processes. The two blind totals sum to 3,947 microseconds, or 0.934 per pool when amortized. We kept these shared costs separate from the decision clocks. We verified all 4,556 risk entries against integer integration. The 64,315 sorted count profiles of the four leading offers across all four sample sizes gave matching scores using double precision and high precision decimal arithmetic.

On the shared machine [HW4](../../../../measurements/hardware.md) the release build with Rust 1.101.0 and Zig 0.17.1 targeting AArch64 Linux and glibc 2.31 took about 44 seconds, including 23 seconds for the libraries. We used `rustc -O` with locked Cargo libraries. The measured binary had SHA-256 `906d4270ff19401ce34fdf739ad25e6d588a301a7d0e023cae7580b2f7f64c5c`. Python 3.12.12 regenerated all observations independently from the seeds. A separate x86-64 run from a source copy without recordings reproduced all decisions and non-clock results. The replay also failed the latency test. These costs describe a discrete model with serial pairs. They do not estimate latency on a neural model, another architecture, or a different task.

## Reproduce and Verify

Use Python 3.11 or later with a [registered source copy](../../../../measurements/README.md) and the locked dependencies in the local Cargo cache. Ordinary tests and fresh runs need no experimental records.

```sh
set -eu
study=crates/bench/compare/compute/width/precision
mkdir -p archives/lab
work=$(mktemp -d archives/lab/precision.XXXXXXXX)
records=$work/records
mkdir "$records"
python3 -BS "$study/test_precision.py"
python3 -BS "$study/build.py" --work "$work" --check
python3 -BS "$study/power.py" --check
python3 -BS "$study/build.py" --work "$work"
for panel in dev validation blind-a blind-b; do
  if [ "$panel" = blind-a ]; then
    python3 -BS "$study/review.py" --records "$records" --select > "$work/selected.tsv"
    cmp "$study/selected.tsv" "$work/selected.tsv"
  fi
  python3 -BS "$study/review.py" --jobs "$panel" --selection-records "$records" > "$work/$panel.jobs"
  "$work/precision-run" < "$work/$panel.jobs" > "$records/$panel.tsv"
  gzip -n -5 "$records/$panel.tsv"
done
python3 -BS "$study/review.py" --fresh "$records"
```

The [published salts](../../../../measurements/samples.md) (`seeds.json`) regenerate each seed. Before issuing blind jobs, the reader rechecks selection on both source panels. A fresh run must reproduce [the decision digest](decisions.sha256), every observed prefix, the risk table, and every result except clocks. It reports the timing test using the new clocks. For a historical audit, set `records` to the restored directory and run `python3 -BS "$study/review.py" --records "$records"`. This requires all four [original compressed recordings](records.sha256) and matching times. Missing panels fail verification.

The [registration](../../../../measurements/samples.md) (`registration.json`) preserves the draft and review digests. Design review led us to require gains over all three fixed schedules and check power before collection. We also made the simulated risk reference explicit and added a diagnostic for a truncated panel. All four seed commitments stayed unchanged. Both blind panels remained closed locally until collection finished. There was no external custodian.
