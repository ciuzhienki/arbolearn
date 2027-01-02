# Choosing a Report from the Same Simulations

**Against a fixed opponent, picking the largest observed mean gained 0.262 to 0.306 point per stage over sampling from visit counts.** This changed how the reporter used the same EXP3-IX trials. It required no extra simulation. Playing the planned later actions during simulation failed a separate test. Direct immediate reward maximization gave the highest average return among the policies tested.

## What Changed

In [the earlier study](../drift/README.md#why-direct-decisions-won), changing three later decisions had a much larger effect than moving visits between openings. Here we fixed both openings at 64 visits each. We gave each of the 168 later keys either eight or sixteen visits. A key includes the private bit, every earlier report, and all public cues so far.

The guesser follows the cue majority. It uses its private opening guess when the cues tie. Matching its guess earns 0.75, telling the truth earns 0.25, and switching reports costs 0.125. The guesser never reacts to a report. The reporter learns the guess bias and cue accuracy only after games finish. Every policy uses the same completed games, starts with both estimates at one half, and updates once per batch. The [protocol](protocol.md#information-and-data) gives the information available at each decision.

Two independent panels each used 384 new streams of 64 games. Each stream contributed eight batches under both schedules and both budgets. Sudden reversed the bit frequency halfway through. Noisy changed it twice and made the cues less accurate. The [cost ledger](../../../../measurements/samples.md) (`costs.tsv`) counts a stream under each schedule as a separate run. Its 768 runs in panel A and 768 in B represent 384 independent seeds per panel. No outside party held the seed commitments. Both schedules appeared in earlier research. Only Sudden entered this study's development and validation. Comparing the two schedules cannot isolate cue noise.

## Using the Same Search Results

Mixed samples from visit frequencies. Mode takes the most visited report. Mean takes the largest average return among the reports actually tried. Mode and Mean break ties with zero. The [earlier descriptive comparison](../../../../measurements/samples.md) (`../drift/hybrids.tsv`) split ties equally and changed only later decisions.

The table shows expected points per stage and adjusted intervals for the gain over Mixed. Greedy chooses the best immediate report under the fitted model without simulation. Each comparison uses the same 768 paired streams.

| Schedule | Later Visits | Mixed | Mode | Mean | Mean − Mixed | Greedy |
|---|---:|---:|---:|---:|---:|---:|
| Sudden | 8 | 0.5166 | 0.6488 | 0.8227 | +0.3061 [0.3048, 0.3075] | 0.8339 |
| Sudden | 16 | 0.5487 | 0.7748 | 0.8288 | +0.2801 [0.2793, 0.2810] | 0.8339 |
| Noisy | 8 | 0.5096 | 0.6215 | 0.7924 | +0.2827 [0.2814, 0.2841] | 0.8058 |
| Noisy | 16 | 0.5384 | 0.7447 | 0.7999 | +0.2616 [0.2607, 0.2624] | 0.8058 |

Mean beat Mixed on all 768 streams in each cell. Even the smallest expected batch difference was positive. The upper limit for a severe loss against Mixed was 2.26% in each guess group. This cleared all four [registered tests](../../../../measurements/samples.md) (`decisions.tsv`) for changing the choice rule.

### Where the Gains Came From

- **Final round.** Three public cues determine the guess. Matching it beats the other action by at least 0.375. On Sudden at eight visits, Mixed missed the final guess 36.52% of the time. Mode missed 15.11%. Mean missed none. Across all four cells the [final error table](../../../../measurements/samples.md) (`summary.tsv`) attributes no mistakes to the better action going untried on reached histories. This does not guarantee coverage on new samples. If all visits try the wrong report, Mean has no alternative.
- **Later rounds.** On Sudden at eight visits, changing just the final decision gained 0.08364. Changing the last three decisions gained 0.27003. Changing just the opening gained 0.03334. The remaining 0.00274 was the [interaction](../../../../measurements/samples.md) (`interaction.tsv`). Earlier actions affect both switching costs and which later histories the reporter reaches.
- **Remaining losses.** Mean beat Mode on average in every cell, yet lost severely to it on 21 to 39 streams per cell. Against Greedy, Mean lost 0.00505 to 0.01346 per stage on average. On Noisy at eight visits it lost on 763 streams. Its worst stream lost 0.07905 and its worst batch lost 0.25173. Of 450 severe streams, 382 still had a severe batch after the first. Cold starts explain only part of the shortfall.

## Playing the Planned Continuation

A second experiment shared private draws and cues between the two possible first reports at each key. Random played fair reports for the remaining rounds in simulation. Aligned solved the final decisions first and simulated the actual table of later choices. Both deployed the best observed means. Fixed used Greedy for the simulated continuation, paying for additional direct scores. Immediate used just the first reward of each paired trial. Wide spent the saved transitions on more immediate trials.

The table gives **Aligned minus each control in thousandths of a point per stage**. The [80 contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) report the intervals in points, both panel means, the two guess groups, and the worst cases.

| Schedule | Later Visits | Random and Interval | Immediate | Fixed | Wide | Greedy | Plan |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sudden | 8 | −0.296 [−0.773, +0.181] | −0.345 | +0.383 | −3.532 | −5.192 | −4.087 |
| Sudden | 16 | −0.755 [−1.115, −0.395] | −0.782 | +0.058 | −2.953 | −3.932 | −2.827 |
| Noisy | 8 | −0.427 [−0.905, +0.051] | −0.390 | +0.397 | −4.259 | −6.162 | −5.387 |
| Noisy | 16 | −0.624 [−1.004, −0.244] | −0.582 | +0.177 | −3.251 | −4.333 | −3.558 |

Only one of twelve tests against Random, Immediate, and Fixed gave a clear mean gain. None cleared the severe loss check. The gain was 0.000397 [0.000004, 0.000790] against Fixed on Noisy at eight visits. The first batch averaged −0.001804, followed by +0.000711 over the other seven. The 75% guess group had 21 severe streams out of 384, with an upper bound of 10.88%.

Cross used the Random opening and the Aligned later table. Holding that later table fixed, changing to the Aligned opening lowered the average in all four cells. Three intervals excluded zero. At sixteen visits Aligned also lost to Random and Immediate on both schedules. Random adds zero-mean switching noise to the paired reward difference under Immediate. Neither requires the later table for planning. These results leave no evidence of a consistent benefit from matching simulated and deployed play in this setting.

### Stronger Controls

[Validation](../../../../measurements/samples.md) (`grid.tsv`) selected Wide from ten rules at both budgets. Selected and Wide therefore repeat the same four comparisons. The 28 practical checks cover 24 distinct contrasts. Removing the duplicates leaves one clear gain and no safety passes. Aligned lost to Wide, Greedy, and Plan in every cell. Plan optimizes the fitted model, which can differ from the true environment.

Greedy averaged 0.00110 more than Plan on Sudden and 0.00078 more on Noisy. Both methods ignore the visit budget. These differences are descriptive. The registered comparisons give no paired interval for Greedy against Plan.

At equal transition budgets, Wide scored 0.00295 to 0.00426 more than Aligned. It spent more independent draws on each immediate decision and sampled no later cues. The difference combines both changes. It cannot identify a separate effect of sample count or of dropping continuations. Comparing Mean with Aligned also changes the sampler, pairing, and continuation. Validation gave the candidates equal scoring opportunities. Their arithmetic costs differed, including 336 extra immediate scores per batch for Fixed. Wide also beat Immediate on average at both budgets on both schedules. The [risk checks](../../../../measurements/samples.md) (`risks.tsv`) against Immediate still failed on Noisy at eight visits. Against Greedy, even Wide lost 0.00098 to 0.00190 per stage. The known payoff rule and fixed guesser make immediate scores unusually informative.

## Why Six Uncertain Cases Suffice

This is a **post hoc calculation** for the fitted game. The guesser has a fixed rule. Its private opening draw is independent of X and of the cue noise. Cues arrive independently given X. Reports affect neither guesses nor cues. Nobody sees a reward until the game ends. The argument applies to maximizing expected return under those assumptions.

When the public cues have a majority, the guess is known. Matching it gains at least 0.375 immediately after allowing for truth and the previous report. Changing this report can affect the best future value by at most 0.125. The player could repeat the same future actions under either choice and pay at most one extra switching charge. Matching the majority is therefore optimal. These cases need no simulation.

Only the opening and a tied pair of cues in round three leave the guess uncertain. At either tie the very next cue determines the next guess and thus the next optimal report. Write `q` for the fitted chance of an opening guess of one, `c` for fitted cue accuracy, and `s = 2X − 1`. Set `r` to zero at the opening, otherwise to twice the previous report minus one. The advantage of reporting one in the remaining sum of rewards is

```text
0.75(2q − 1) + 0.25s + 0.125r + 0.125s(2c − 1)
```

The last term accounts for the next switch. Omitting it gives the immediate comparison. The two values of X give two opening cases. At the later tie, X and the last report give four cases. Older reports and cue order no longer matter. With this model even those six comparisons need only arithmetic.

An [exhaustive check](tests/test_structure.py) compared the formula with dynamic programming for all 27,784 possible triples of fitted counts and all 170 histories. The chosen actions agreed in all 4,723,280 cases, including ties. This checks decisions on the eight calibration sample sizes used here. It leaves the numerical values and other sample sizes untested. The experiment charged the original full evaluation costs. This later simplification changes no registered result.

## Interpretation

We used a 5% family error budget. Half went to 80 paired normal intervals, half to 160 exact upper bounds. The intervals assume enough independent streams within each guess group. A gain also required a positive mean on both panels. A severe stream had at least one expected batch deficit above 1/32 point per stage. Clearing the 5% ceiling required at most five severe streams out of 384 in each guess group. Failure to clear that ceiling leaves safety unconfirmed and cannot by itself establish harm. The test cannot bound realized losses in individual games.

Changing the final choice rule alone is worth testing when a fixed opponent cannot respond and a policy needs one good action. Here a cheap direct calculation performed better still. For a strategic opponent, a predictable action may be exploitable. A guesser that knows the reporter will always follow the final majority could choose the opposite guess without seeing the report. The reporter would then lose the entire 0.75 match award in that round. Keep the existing defaults. A next test should vary whether the guesser can react to earlier reports and measure both realized return and the value of a best response.

See [reproduction and costs](reproduce.md) for the exact replay, training data boundaries, and separate operation counts.
