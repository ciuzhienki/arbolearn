# What Changed on Fresh Games

The [two panels](panels.md) contain 256 held-out 19×19 games. Each game has three phases, with the same teacher, rules, and generation procedure throughout. This is new data on one task family. No complete history repeated across the 336 historical, 768 additional training, and 768 test positions. Removing repeated histories thus leaves every game and every estimate unchanged.

## Policy Quality

Use the [full tables](tables.md) with the [fixed comparisons](assessment.md). The loss is forward KL from the integer teacher policy to the student. For each game average over its three positions and the eight matched training seeds. The signed gain is competitor loss minus candidate loss. For the `noninferior` test, add 1% of the competitor loss and 0.0000001 `nat`. For all other tests, subtract the larger of 2% of the competitor loss and 0.000001 `nat`. Report the median adjusted margin with order statistics 47 and 82 of 128. The simultaneous error bound across 24 intervals is 0.044700 under independent games conditional on these fits. The common teacher, training sets and seeds preclude a population claim about other fits, tasks, or models.

The only comparison with a positive lower endpoint on both panels was Mean4 against Mean at β=1. Its adjusted median margins were 37.03 [7.59, 63.27] and 47.98 [4.65, 84.68] millionths of a `nat`. Its unadjusted mean gains were 56.30 and 99.59. The worst excesses reached 388.61 and 466.57, and 19 and 7 games had severe increases. At β=2 the same margins were −185.62 [−301.88, −52.20] and −208.39 [−308.99, −76.13], with 36 and 37 severe increases. Severe means a loss increase exceeding both 10% and 0.00001 `nat`. Worst and tail report the largest increase and mean of the 13 largest increases. A 10% limit allows 12 severe games per panel.

The selected paired candidates failed the four-row test on both panels at both temperatures. At β=2 the mean gains over Plain4 were positive. The two panels still had 43 and 40 games with severe losses. The smaller number of severe losses versus Hajek4 (3 and 7) came with higher mean loss. Comparing only with a dense control or only on average would hide these results.

The model tables show total variation, student-weighted mover score and score regret of the most probable action against the highest teacher Q. Change measures deviations from the prior mode. Best includes ties in Q. Disagreement compares the actual matched actions. KL and score gains use positive signs for improvement. None of these scores measures win rate. The training seed range describes sensitivity, with no extra independent test games.

At β=1 Plain4 and Context4 never changed the prior mode. Mean4 changed 0.46% and 0.68% of decisions. At β=2 Mean4 changed 1.66% on each panel. Its mean regret increased on panel a and decreased on b versus the prior. Context4, which omits 14 local features, had the lowest mean KL on both β=2 panels yet changed fewer than 0.27% of decisions. This control was outside the selection pools. It motivates a separate study of objective choice. It cannot be selected retrospectively as a winner.

## Tuning and Equal Work

Each [method](../comparators.md) had one fixed development budget. The [revision](revision.md) increased tuning from 192 to 960 roots to bring the optimizer closer to the final 1,104-root horizon. The short grid ran separately. The columns below give the locked paired, capped, unrestricted charged, and shared-query choices in that order.

| `β` | 192 Roots, Diagnostic | 960 Roots, Used |
|---:|---|---|
| 1 | Match, Plain4, Plain4, Log4 | Mean4, Log4, Log, Log4 |
| 2 | Mean3, Plain4, Plain4, Log4 | Mean3, Plain4, Plain4, Hajek4 |

The short grid took 45.53 s on HW4. The longer development and selection stages ran 1,264 and 864 jobs in 106.99 s combined, including checking and scoring. The 448 refits took 24.78 s including checks and writes. Each method used its own selected learning rate, ridge penalty, or fixed setting. Power used all 12,538 successor labels from 48 validation positions and 60 bisections per temperature. Its validation loss uses those same targets. Prior and Power have zero refit counters. Ridge costs include fitting normal equations and have no neural forward or backward rows.

In the fit tables labels count paid teacher entries, forward and backward count student rows, and steps count optimizer updates. Expired is unused label credit for Quota, wide counts compression calls using the wide path, and saturation counts student scores equal to either integer bound. For Quota the actual number of roots fell to 62.6 and 159.1 per fit on average. Its scheduled credit is labels plus expired credit. Mean and Mean4 bought 10,211.25 labels each on average at β=1 and 27,309.25 at β=2. Their mean backward counts were 10,189.5 versus 3,960.5 and 27,304.6 versus 4,187.8. Reducing backward work alone had limited impact on elapsed time.

## CPU Fitting

The [clock study](costs.md) covered all 26 fitted methods. Each CPU executed 52 warm-ups and 1,664 timed fits. The table uses the median of 16 geometric means from forward and reverse orders. Paired comparisons divide inside each pair and give the second and fifteenth order statistics. Require a median at most 0.90, upper endpoint below 1 and at most one pair above 1.10 on each CPU. Reusing seeds and running on a shared host limit statistical independence.

The only comparisons to clear the timing gate on both CPUs were the two against Dense4, which receives more information. Mean4 over Mean produced a β=2 signal on HW1 alone. Against the fixed shared-query competitors, every pair took over 10% longer. Timings include prior preparation, plans, table lookups, and optimization. Costs at a fixed global time or memory budget remain open.

Recorded fit intervals including warm-ups sum to 82.40 s on HW4 and 61.05 s on HW1. The HW4 launch with Python setup and verification used 98.99 s and peak RSS 71,664 KiB. HW1 used 61.23 s and 70,860 KiB for the Rust process, 106.76 s including preparation, transfer, and return. Model writes and loading shared input are outside the fit interval. The envelopes include them. Separate startup and serialization times are unavailable. The final development build and checks took 48.82 s. This work used archived teacher answers for fitting.

## Teacher Acquisition

The separate β=1 experiment alternated order by group and phase on HW4. A session covers three calls per method with 16 positions per call. These ticket realizations are independent of the learner's request streams. Both methods answered repeated requests identically. The measurements do not estimate β=2 service or end-to-end neural training time.

| Path | Successors | Roots (`s`) | Plan (`s`) | Successors (`s`) | Finish (`s`) | Total (`s`) |
|---|---:|---:|---:|---:|---:|---:|
| Tickets | 14,183 | 3.238 | 0.570 | 21.193 | 0.533 | 25.533 |
| Dense | 400,843 | 3.227 | 0.401 | 507.657 | 10.476 | 521.761 |

Median tickets/dense was 0.04832 [0.04725, 0.05048], maximum 0.05559. The two order strata gave 0.04810 and 0.04992. Adding initialization, generation, and shutdown to both gives 0.48749 [0.48521, 0.49083], maximum 0.50400, with strata 0.48543 and 0.49083. Intervals use ranks 10 and 23 of 32 paired sessions. This passes the predeclared service criterion.

The 32 sessions took 995.80 s including 181.74 s setup and controls, 252.84 s history generation, 548.05 s service including 0.76 s controller overhead and 13.16 s shutdown. The engine counted 1,065,316 rows in 272,464 batches. Across 1,909 sensor samples, maxima were 82.96 W, 77.44 °C, 54% GPU use and 165 MiB device memory in use. Samples describe the device and can miss short peaks. A busy-device check interrupted collection before fit group 02. The unchanged schedule resumed at that group. No completed game was discarded.

## Independent Checks

The [smoke diagnosis](../repair.md) separates rounding of gradients from drift of the random stream. A second evaluation with NumPy checked 172,032 predictions on each test panel. All decisions and flags matched. Absolute discrepancies stayed below 6.47 × 10⁻¹⁵ and 4.78 × 10⁻¹⁵ respectively. Recomputing the summaries gave agreement to 2.16 × 10⁻¹⁶ and identical verdicts on all 12 paired questions. The verification job took 363.44 s and peak RSS 188,260 KiB.

Repeated fits on one CPU were identical. Across CPUs 343 of 416 trained vectors differed, with maximum absolute weight change below 1.19 × 10⁻¹³. Re-evaluating their saved weights on HW4 gave the same 159,744 decisions on each panel and one numeric discrepancy of 9.12 × 10⁻¹⁴ or less. These trained weights have no cross-machine bitwise guarantee. See the [reproduction steps](reproduce.md) for the hashes and independent replay.
