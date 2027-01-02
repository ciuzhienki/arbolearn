# Fixed Proposals for a Single Training Target

**The proposal allowance changes the comparison.** Group has lower packet error in 43 of 60 cases when both methods draw B labels and can use up to B returns. That [follow-up](reserve.md) reserves one label in Batch and uses all spare labels to estimate the residual prior on overrun. Seven of the 17 reversals involve tied means. In all ten others Group still gives the higher return.

The original [bounded race](../race/README.md) uses one fresh label for a positive residual on overrun. It has a different proposal cost. With that convention Group has lower root mean square error in all 60 positive cases. Giving Batch the exact prior on overrun reduces that count to 35. Giving Split both labels and their prior probabilities reduces Group's wins against Split to one. These examples establish no training advantage or change of default.

## Matched Information

The [protocol](protocol.md) fixed the rules before this calculation. The earlier mean results for the race were known. [Group](policy.py) draws B labels independently and sends them together for B returns. On label i, multiply its count by exp(rate times its sample mean). Normalize across observed labels. This uses the empirical frequency correction in [sample-based policy improvement](https://proceedings.mlr.press/v139/hubert21a/hubert21a.pdf#page=5) when the proposal equals the prior. Here the scores estimate a fixed continuation. No search tree or learned model enters the update.

The sparse controls require only `propose()`, which supplies one label per call, and `rollout(labels)`, which supplies one fresh bounded return per row. Equal labels must identify the same action. At positive B the work is as follows.

| Rule | Proposal Calls | Return Calls | Reduction |
| --- | ---: | ---: | --- |
| Group | B | B | Merge by label before weighting |
| Rows | B | B | Weight each row before merging |
| Pair | B | B | Average all comparisons in linear work |
| Twins | B/2 | B | Repeat each proposal twice and apply Group |
| Split | 0 | B | Use B/2 returns per known action and the supplied prior |

Every fixed rule uses every return. There are no length draws, speculative suffixes or extra proposals for a fallback at positive B. The race can leave capacity unused and usually draws a different number of proposals. The [packet comparison](../race/dispersion.md) integrates out the tickets. For the original sampled version a positive residual coefficient on overrun uses one fresh label to represent the whole sparse target. A zero length always uses a new proposal. Sampling only the final move can require fewer draws. Equal capacity does not imply equal total cost.

## Comparison

The [75-cell table](../../../../measurements/samples.md) (`group.tsv`) gives Group, then Batch and Split. The probability of label 1 in one training packet is X. The exact target mass is t. TV is `|E[X]-t|`. The mean packet TV is `E[|X-t|]`. The root mean square error (RMSE) is `sqrt(E[(X-t)^2])`, before any final action draw. Expected return uses a fresh continuation. Repeated budgets and rates share the same five examples. A win here is descriptive.

Each entry below counts Group wins, ties, and losses. Lower errors win. Higher return wins. Return counts exclude Tied. Batch uses its original variable number of proposals here. Supplying the residual prior on overrun changes only the packet variance and proposal cost.

| Rate | TV vs Batch | RMSE vs Batch | RMSE vs Supplied Batch | Return vs Batch | TV vs Split | RMSE vs Split | Return vs Split |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 2 | 9/1/10 | 20/0/0 | 15/0/5 | 11/0/5 | 2/1/17 | 0/0/20 | 2/0/14 |
| 8 | 16/1/3 | 20/0/0 | 10/0/10 | 16/0/0 | 0/1/19 | 1/0/19 | 1/0/15 |
| 16 | 16/1/3 | 20/0/0 | 10/0/10 | 16/0/0 | 0/1/19 | 0/0/20 | 0/0/16 |
| All | 41/3/16 | 60/0/0 | 35/0/25 | 43/0/5 | 2/3/55 | 1/0/59 | 3/0/45 |

- **Noise, rate 2, B = 32.** Batch is closer in the mean. Its second mass is 0.561654 against the target 0.562177. Group gives 0.559290 but cuts packet RMSE from 0.408366 to 0.103582. Split reaches 0.058921.
- **Tied, rate 16, B = 2.** Both means are correct. RMSE is 0.499832 for Group and 0.499999 for sampled Batch. This is the smallest margin. Supplied Batch reaches 0.000872 because it often keeps the exact prior.
- **Rare, rate 8, B = 2.** Group's only RMSE win over Split is 0.462697 against 0.486762. The target is 0.464277. Group gives the better action only 0.023310 in expectation. Split gives it 0.541904. Group's only two mean TV wins against Split are Rare at rate 2 with B of 2 and 8.

Group also wins on packet RMSE in 39 of 60 comparisons with Rows,
35 with Pair, and 57 with Twins. Pair integrates over both possible winners.
Against row j, row i receives `(1+R_i-R_j)/2`. Averaging over all
unordered pairs gives row weight `1/B + (R_i-mean(R))/(B-1)`.
With prior p on the second action and mean gap d, expected second mass
is `p+p(1-p)d` by independence. This shifts toward the better action
for B of at least two and preserves equal means. On that domain
increasing B alone cannot change the mean or track a varying rate.
With one row no pair exists. Returning its label would give mean p.
The positive budgets in the table are all even and start at two.

## Matching the Proposal Limit

The [follow-up](reserve.md) separates drawing more labels for the residual from fitting those draws inside a hard cap. This table counts Group wins by packet RMSE. There are 20 cases per rate and no ties. The first three controls can exceed B proposals. The last five draw exactly B labels and fit at most B−1 positive lengths.

| Residual Rule | Rate 2 | Rate 8 | Rate 16 | Total |
| --- | ---: | ---: | ---: | ---: |
| Original, one label | 20 | 20 | 20 | 60 |
| Original, two labels | 17 | 15 | 16 | 48 |
| Original, known prior | 15 | 10 | 10 | 35 |
| Capped, one label | 20 | 20 | 20 | 60 |
| Capped, up to two | 20 | 15 | 16 | 51 |
| Capped, all remaining | 20 | 11 | 12 | 43 |
| Capped, all remaining even on a zero | 20 | 11 | 12 | 43 |
| Capped, known prior on overrun | 15 | 10 | 10 | 35 |

On Tied at rate 16 and B of 2, two draws on overrun lower original Batch RMSE to .353553 at 2.000012 expected proposals. Capping proposals gives .353555 against Group's .499832. The capped plan averages only .000031 returns. On Rare at rate 8 and B of 2 the corresponding RMSE values are .457177, .457268, and .462697. The original two-draw rule uses 2.007801 expected proposals. The capped plan uses .024153 expected returns and gives label 1 mean mass .015749 against Group's .023310. Even with equal proposal counts, the methods spend different fractions of the return budget. Lower error can come from a more stable estimate of an almost unchanged prior.

## Missing and Unique Labels

With N independent proposals the second label is absent with probability `a=(1-p)^N` and the first with probability `c=p^N`. Every rule restricted to those labels has mean mass between c and `1-a`. Its squared packet error is at least `a t^2 + c (1-t)^2` in expectation. On Rare with rate 16 and B of 32, a is 0.604141 for Group. Its RMSE floor is 0.761178 and its actual RMSE is 0.790608. Its probability of losing half a return unit is 0.656148. The same cost in returns cannot make up for the missing action.

On a continuous uniform menu with Bernoulli returns of mean x, independent labels almost surely do not repeat. Group and Rows coincide. Conditional on success or failure, the mean coordinate is 2/3 or 1/3. Sum the normalized weights over a binomial count of successes with probability 1/2. Even unlimited rows cannot drive the expected coordinate above 2/3. For Twins the three success counts have probability 1/3 each and conditional means 1/4, 1/2, and 3/4. Pair gives 7/12 by adding the variance of x to its mean. At B of 32 the expected returns are

| Rate | Target | Group and Rows | Pair | Twins |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.656518 | 0.625169 | 0.583333 | 0.636707 |
| 8 | 0.875336 | 0.666547 | 0.583333 | 0.743801 |
| 16 | 0.937500 | 0.666667 | 0.583333 | 0.749513 |

With deterministic returns x the three exponential rules instead converge to the target by the law of large numbers. In either case a finite sparse packet has TV one against a continuous target. The table compares expected returns.

Give the lower half Bernoulli returns of mean 3/8 and the upper half constant 1/2. The sampler has no partition information. At rate 8 the better half should receive 0.731059. Group converges to 0.046542 since the expected weights of the halves are `(5+3 exp(8))/8` and `exp(4)`. Twins raises the limit to 0.109245 by replacing the first weight with `((5+3 exp(4))/8)^2`. Thus even infinite coverage at a fixed replication count can favor the lower mean.

## Reproduction

Use Python 3.11 or later from this directory. [The calculations](fixed.py) sum over binomial label counts and independent conditional return counts. [The comparison](compare.py) computes Batch separately by enumerating the product of returns at each length and propagating moments centered at t. The two Batch and Split RMSE conventions, means, and mean TV agreed with the separate race programs within 6 × 10⁻¹³ over 600 fields at printed precision. [Tests](test_proposals.py) enumerate ordered packets and check the protocol digest. A two-row Twins test originally used exact equality to 1/2. The computed value differed by one floating-point step. The test now uses the registered tolerance. No calculation or table changed.

```sh
python3 -BS test_proposals.py
python3 -BS compare.py --group | cmp - group.tsv
python3 -BS compare.py
python3 -BS compare.py --batch
python3 -BS compare.py --summary
python3 -BS compare.py --continuous
python3 -BS compare.py --limits
python3 -BS reserve.py --summary
python3 -BS reserve.py
```

The default output of `compare.py` prints every fixed control. At B zero each uses one prior draw. Supplying the prior gives a deterministic target with zero proposal cost and RMSE equal to mean TV. The supplied column records that alternative. At positive B the column repeats the same error. Distinct counts refer to represented labels before weighting. Split represents both labels at positive B.
