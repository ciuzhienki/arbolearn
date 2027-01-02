# When the Opponent Can Respond

**Choosing the best observed mean beat sampling from visit counts against the original guesser. The pooled ordering reversed when the guesser tried to avoid matching the reports.** The reversal depended on the opening guess bias when the guesser assumed truthful reporting. After seeing the reporting policy, the guesser could hold Mean below Mixed on every stream. A single private coin toss kept for the whole game outscored all six saved policies against this response.

This [post hoc stress test](protocol.md) reuses the two panels from the [four-round experiment](../continuation/README.md). The reporter planned for the original guesser. It never learned that the opponent could change. We evaluated each batch as a separate deployment, keeping its existing training history fixed. The results describe exposure to a change at deployment. They cannot establish how a reporter trained against responsive opponents would play.

## What Each Player Knows

A reporter gets a private bit X, then makes four simultaneous decisions with a guesser. A match earns the reporter 0.75. Telling the truth earns an additional 0.25. Switching reports costs 0.125. A public cue follows each of the first three decisions. Neither player sees what the other actually played or earned until the game ends.

Original follows the cue majority and uses a private guess on ties. Forecast estimates the bit frequency and cue accuracy from completed games, then tries to guess X. Reverse uses the same estimates and assumes reports will stay truthful, as they were in calibration. It picks the less likely X to avoid a match. Fitted has the same estimates and objective as Reverse but receives the complete reporting policy before the batch. It chooses the guess least likely to match the report. The table reveals probabilities for every possible private history. The guesser still cannot see the current bit, previous reports, or actual private draws.

Forecast, Reverse, and Fitted use [point estimates](game.py) throughout a game. Integrating uncertainty can change a prediction. For example, consider eight calibration games in which X equals one once and 15 of 24 cues are correct. After three public ones, Forecast puts the odds for X being one at `(2/8) × (16/10)³ = 128/125`. Under a stationary model with independent uniform priors on bit frequency and cue accuracy, integrating the shared accuracy across those three cues gives `(2/8) × (16 × 17 × 18) / (10 × 11 × 12) = 51/55`. The preferred guess changes. This illustration leaves the measured policies and the offline bound unchanged.

## Where the Ordering Changed

Mean chooses the tried report with the largest observed mean return. Mixed samples from the same action counts. The table shows **Mean minus Mixed** in expected points per stage. Visits refer to each later key. Each opening key received 64 visits. Intervals in the last column account for all comparisons in this analysis.

| Schedule | Visits | Original | Forecast | Reverse | Fitted and Interval |
|---|---:|---:|---:|---:|---:|
| Sudden | 8 | +0.3061 | +0.2147 | −0.0519 | −0.1702 [−0.1752, −0.1653] |
| Sudden | 16 | +0.2801 | +0.1927 | −0.0467 | −0.1650 [−0.1698, −0.1602] |
| Noisy | 8 | +0.2827 | +0.1882 | −0.0654 | −0.1870 [−0.1925, −0.1815] |
| Noisy | 16 | +0.2616 | +0.1714 | −0.0628 | −0.1836 [−0.1889, −0.1783] |

The pooled sign changed between Forecast and Reverse before any policy announcement. On Sudden at eight visits, the difference under Reverse was −0.1098 for the group with a 75% chance of an opening guess of one and +0.0059 in the 25% group. At sixteen visits the corresponding differences were −0.1050 and +0.0116. The groups contributed equally. On Noisy, both groups favored Mixed at both budgets.

Forecast and Reverse start with a bit frequency and cue accuracy of one half. Every prediction tied, so those two opponents gave identical first-batch scores. On Sudden at eight visits, the pooled deficit under Reverse appeared after the first batch. The difference was +0.1010 on the cold start and −0.0738 thereafter.

Holding the fitted estimates and the new objective fixed, announcing the table reduced Mean's score on Sudden at eight visits by 0.1470 [0.1401, 0.1538]. Mixed lost 0.0286 [0.0275, 0.0298]. These [changes of opponent](../../../../measurements/samples.md) (`opponents.tsv`) measure the effect of replacing one particular belief about reporting with the actual table. An opponent with another initial belief could respond differently. Fitted and Reverse make identical predictions when the reporter always tells the truth.

Against Fitted, Mean lost to Mixed on every one of the 768 streams in each cell. Each stream also had a severe loss, defined as an expected batch deficit above 1/32 per stage. At eight visits on Noisy, the worst stream lost 0.2675 per stage and the worst batch lost 0.3675. The [risk table](../../../../measurements/samples.md) (`risks.tsv`) measures expected batch scores. Even a positive average can coexist with large losses. Against Forecast on Sudden at eight visits, Mean beat Mixed on every stream overall, yet 40 streams had a severe batch.

## The Offline Bound

For each public cue history, sum the probabilities of reporting zero and one over all possible private histories. The opponent can attain the smaller matching probability by guessing the less likely report. No guess changes what the reporter can observe or do later. These separate minima therefore give the exact worst return against a fixed announced policy. Only the offline calculation uses the actual game distribution.

The [return matrix](../../../../measurements/samples.md) (`summary.tsv`) gives all six opponents. Under the true distribution, assuming continued truthful reporting is Oracle Reverse. Knowing the table gives Worst. On Sudden at eight visits, Mean scored 0.3732 against Oracle Reverse and 0.2031 against Worst. Mixed scored 0.4342 and 0.4076. These bounds depend on the observations allowed to both players. Neither player learned a new strategy.

## The Value of a Private Coin

Against Fitted, Mixed scored 0.3987 to 0.4110. Mean scored 0.2151 to 0.2405. Direct immediate reward maximization scored 0.1928 to 0.2069. The [paired comparisons](../../../../measurements/samples.md) (`contrasts.tsv`) show that all six saved rules lost on every stream to Coin, which draws one fair bit and reports it throughout.

The private coin stays independent of X and all cues. Its truth and match probabilities are each one half, irrespective of the bit frequency. It never pays to switch, giving 0.5 per stage under all six opponents. A fresh fair bit each round gives 0.453125 because it changes half the time. Revealing the first report would break the guarantee. An opponent could then oppose the repeated report in the last three rounds and reduce Coin to 0.21875.

Suppose a hidden draw switches the opponent from Original to Fitted for some fraction of games. The estimated [crossings](../../../../measurements/samples.md) (`crossings.tsv`) between Mean and Mixed occur at fractions from 58.8% to 64.3% across the four cells. Coin overtakes Mean earlier, from 51.3% to 55.4%. These point estimates give equal weight to the two guess groups and assume the same frozen strategies and no feedback from prior deployments. We computed no intervals for the crossings. They give neither an equilibrium nor a threshold for changing a default.

## Limits

Each panel contains 384 independent seeds. Its 192 even seeds form the 75% guess group and its 192 odd seeds the 25% group. Pooling the panels gives two disjoint groups of 384. The variance estimate adds the two sample variances of paired stream differences within these groups and divides by 1536. The columns `upper75` and `upper25` each use 384 streams.

Each schedule and budget reuses the same 768 seeds. Greedy and Plan ignore the visit limit. This repeats 24 contrasts against Coin and 16 changes of opponent across budgets. All 40 repetitions remain in the correction. They give no independent evidence. We allocated 2.5% error across 384 paired normal intervals and 2.5% across 768 one-sided exact binomial bounds. The normal approximation can miss rare tails. This correction covers only the chosen matrix. It cannot compensate for choosing the question after inspecting the earlier panels.

A fresh experiment could announce the possible responses before training and vary whether a guesser observes earlier reports. It should retain Coin and Fresh as controls, charge for learning the opponent model, and evaluate against a new opponent population. This stress test changes no default.

## Reproduction and Costs

The [reader](review.py) needs the four files in the [continuation group](../continuation/reproduce.md#review-saved-records). It checks the original inventories and the [additional source digests](source.sha256), then scores only the two blind panels. No records were added. With the earlier record directory available at `$records`, run the following commands from a matching checkout.

```sh
d=crates/bench/compare/compute/transfer/response
python3 -BS "$d/test_review.py"
sha256sum --strict --quiet -c "$d/source.sha256"
python3 -BS "$d/review.py" --records "$records"
```

The [ordinary tests](test_review.py) use no archive. They compare exact fractions on full paths with the public prefix calculation and enumerate all 32,768 pure response policies in an example with a private biased bit. To regenerate the earlier records, follow the [collection instructions](../continuation/reproduce.md#collect-again) and set `records="$work/records"`. The same observations support both analyses.

The [earlier study](../continuation/reproduce.md#accounting) used 108,544 logged games and 349,945,856 simulated transitions, including development and validation. The two blind panels supplied 98,304 of those games. The new opponent estimates use the 86,016 completed games from the first seven batches in those panels.

In the [additional costs](../../../../measurements/samples.md) (`costs.tsv`), each panel has 384 seeds times two schedules, giving 768 runs. Eight batches per run give 6,144 batches. Two budgets and eight reporting rules give 98,304 policy evaluations per panel. That makes 12,288 batches and 196,608 policy evaluations overall. Each evaluation integrates over 15 public prefixes for six opponents, giving 1,179,648 scores in total. Every original score had to match the stored value within `1e-12`. We paid for additional probability calculations. No new game, simulation, or training run entered this analysis.

The full calculation took 50.1 seconds with Python 3.12.12 on one logical CPU of [HW4](../../../../measurements/hardware.md) under x86-64 Linux. A separate check verified baseline means, interval arithmetic, the 768 risk bounds, and all crossing fractions.
