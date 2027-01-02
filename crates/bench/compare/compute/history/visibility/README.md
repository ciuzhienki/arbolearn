# When Training Histories Hide the Right Decision Rule

**Check which observations stay together before fitting a longer memory.** Three mechanisms produce the same distribution of every independent three-step training record. They favor different actions on longer histories. One pair even agrees on every correlation between two observations. No number of the short records distinguishes that pair. Keep the current learning defaults.

The [protocol](protocol.md) separates prior exploratory calculations from the new identification bounds. This is an analytical study of specified probability laws. No benchmark of a trained neural model or search implementation follows from it.

## An Earlier Ceiling on the Value of Memory

A check on the [earlier transfer tasks](../attribution/README.md) motivated the change of problem. The [calculation](checks.md#how-much-can-memory-help-on-the-earlier-tasks) specifies two equally likely laws, the original and a change from p to 0.1 + 0.8p. Under this prior, conditioning on the entire episode history adds zero expected return on Recovery and Buffer above the best policy using the current observation. On Throughput the mean gain is 0.000056 over eight coordinates. It comes entirely from 11/16, with a gain of 0.000447. One stored bit plus the current condition suffices. Other priors and changes can give different gains.

## One New Choice at the End of a Log

Observe five binary outcomes, one after each action. The learner can recover a signed signal from each action and outcome. Then choose between a known price uniform on [0, 1] and a contract paying one if the next sign is positive, zero otherwise. The next outcome never enters training. Both actions during observation must reveal their outcomes. This excludes histories censored by earlier safe choices.

In the hidden model H, an unobserved sign switches over time. Each observation is a noisy indication of that sign. A nonlinear update of one scalar gives the exact next probability when the parameters are known. Pair uses only the last two observations. Linear is the best affine predictor from the entire history. Both also define valid alternative mechanisms if we generate each observation from that rule's forecast. The [derivation](identification.md) explains why this matters.

## Regret That More Short Records Cannot Remove

Choose H or one named alternative with equal probability once for training and a **single deployment episode**. Retaining previous deployment histories would supply additional longer records. Grant the learner both mechanisms and their parameters. The first three observations have identical distributions under either mechanism. The five deployment observations may help distinguish them. Even the best terminal decision with those observations still loses return against knowing which mechanism is true.

| Parameters | Alternative | Loss if H Uses the Alternative | Loss if the Alternative Uses H | Best Loss With Any Number of Triples | Variation Distance at Four Steps |
| --- | --- | ---: | ---: | ---: | ---: |
| Strong | Pair | 0.007426 | 0.007328 | 0.001775 | 0.056410 |
| Strong | Linear | 0.003053 | 0.003183 | 0.000754 | 0.051579 |
| Middle | Pair | 0.005020 | 0.005122 | 0.001246 | 0.059524 |
| Middle | Linear | 0.001490 | 0.001501 | 0.000372 | 0.038462 |

The fourth observation is informative for these pairs. At Strong the optimal classifier of H versus Linear with one four-step record reaches only 52.58% accuracy. A [supplementary calculation](identification.md#strict-improvement-in-the-known-pair) shows that this record still strictly reduces optimal regret from 0.00075427 to 0.00074941. A different alternative can agree on all four-step records and disagree later.

The intervals below bound the **best average regret** when the learner receives four-step records and can use both mechanisms. They combine the [planned lower bound](identification.md#bounds-on-terminal-regret) with an upper bound derived after review. Endpoints round outward.

| Parameters | Alternative | 48 Four-Step Records | 192 Four-Step Records |
| --- | --- | ---: | ---: |
| Strong | Pair | [0.00059082, 0.00134740] | [0.00008628, 0.00055711] |
| Strong | Linear | [0.00035800, 0.00065236] | [0.00011192, 0.00040188] |
| Middle | Pair | [0.00058480, 0.00106525] | [0.00017874, 0.00064860] |
| Middle | Linear | [0.00025263, 0.00035314] | [0.00015144, 0.00030030] |

Every upper endpoint is below the corresponding optimum with independent triples. This proves a benefit within each specified comparison. The intervals leave its size uncertain and do not establish the benefit of any particular fitted learner. The budgets cost 192 and 768 observations. With triples those budgets buy 64 and 256 independent records. The number of resets differs. The comparison makes no assumption of equal elapsed time.

## Can the Learner Estimate the Hidden Model?

Now assume H is true. Estimate its two constants from the same training triples for all rules. The [estimation checks](checks.md) describe weak signals, finite calibration costs, and the limit of a one-bit summary. Each entry below is expected terminal regret relative to the exact H forecast for the deployment law. Smaller values are better.

| Training | Deployment | Triples | Hidden | Pair | Linear | Last Sign |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Strong | Strong | 64 | 0.004661 | 0.008878 | 0.006238 | 0.016819 |
| Strong | Strong | 256 | 0.002335 | 0.007799 | 0.004573 | 0.016205 |
| Middle | Middle | 64 | 0.004275 | 0.006714 | 0.004766 | 0.011988 |
| Moderate | Moderate | 256 | 0.001706 | 0.001190 | 0.001561 | 0.002586 |
| Strong | Middle | 64 | 0.008969 | 0.009690 | 0.006896 | 0.017199 |
| Middle | Strong | 64 | 0.008443 | 0.013697 | 0.009222 | 0.022424 |
| Strong | Moderate | 64 | 0.022209 | 0.013821 | 0.012077 | 0.018991 |

Under H on Strong the hidden recurrence beats Linear with the same estimates. It still loses to Linear with the true parameters at 64 triples and passes it at 256. The result reverses when moving from Strong to Middle at 64 triples. On Moderate, Pair still beats the hidden recurrence at 256. With independent signs, a constant prediction of 1/2 is optimal and all four fitted rules lose return.

The [supplementary sensitivity checks](checks.md#changing-the-fitted-rule-or-the-actual-mechanism) also combine finite estimation with a change of mechanism. Under either alternative at Strong with 64 triples the hidden forecast loses to both other fitted methods. At four triples even a common change to the estimator reverses the comparison against Linear under H.

A useful follow-up needs a stream where both earlier actions expose their outcomes, enough linked observations to check the proposed mechanism, and a real terminal choice sensitive to probability errors. Compare first with the two-observation rule and the whole-history linear rule. A lower training loss or more independent short histories alone would resolve none of the structural ambiguity.

## Reproduce

Use Python 3.11 or later and its standard library. The [source hashes](source.sha256) bind the protocol and original scripts before computing the identification tables. The [supplement](supplement.py) checks the later upper bound, memory accounting, and sensitivity to estimation. The [checks](test_visibility.py) independently enumerate hidden paths, verify the four-step identities, and compare the finite estimation calculation with exact arithmetic. The scripts write summaries to standard output. No archive, network connection, or random seed is needed.

```sh
cd crates/bench/compare/compute/history/visibility
sha256sum -c source.sha256
python3 -BS test_visibility.py
python3 -BS ceiling.py
python3 -BS screen.py
python3 -BS supplement.py
```

The first block from `screen.py` assumes known parameters. The second reports both directions of model error, the best loss with a fair prior on the mechanisms, four-step variation distance, and two lower bounds. The third uses all possible frequencies of the training records. See the [reproduction details](checks.md#checking-the-output) for output hashes and precision.
