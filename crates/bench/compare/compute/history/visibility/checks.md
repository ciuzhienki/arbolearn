# Checks on the Decision Experiment

## How Much Can Memory Help on the Earlier Tasks?

The previous [attribution calculation](../attribution/README.md) allowed decisions to use coordinate, stage, and condition. [This extension](ceiling.py) keeps its [three public models](../first/world.py) and [probability functions](../lspi/collect.py). The original law and its changed version are equally likely and remain fixed for the three stages of an episode. The initial condition is a separate fair bit. The discount factor is 19/20. Changing a probability p replaces it with 0.1 + 0.8p. The learner knows both possibilities. It sees condition changes and its own actions. Observed payoffs on the first two steps supply no additional information given these observations.

For each of eight coordinates, enumerate all nine assignments of the first action to the two possible initial conditions. There are four possible condition prefixes at the second decision. Enumerate their 81 assignments. At the third step group the prefixes according to the retained information. For each group and current condition, choose the action with greatest expected value weighted by the joint mass under both laws. This accounts for past actions affecting the probability of reaching a condition. Expected return is linear in a distribution over deterministic policies, so additional randomization cannot improve the best of them.

The reference without memory must also choose the same second action for both prefixes ending in each condition. In the one-bit calculation, retain the initial condition until stage two, then consider every partition of the four prefixes into at most two groups before the last observation. Full memory keeps all four prefixes separate. A controller keeping the previous condition and action can use the action to convey earlier information.

| Task | Return without Memory | Gain from Previous Condition and Action | Gain from Initial Condition | Gain from One Bit | Gain from Full History |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recovery | 1.4774157581 | 0 | 0 | 0 | 0 |
| Throughput | 0.2171672238 | 0.0000355543 | 0.0000387945 | 0.0000558132 | 0.0000558132 |
| Buffer | 0.2967761530 | 0 | 0 | 0 | 0 |

The returns without memory agree with the averages of the two common-policy columns in the [original bounds](../../../../measurements/samples.md) (`../attribution/bounds.tsv`). The table shows `last_pair_gain`, which here equals `previous_gain` for the previous condition alone. The `sites` column counts coordinates with any gain from full history. Only 11/16 in Throughput benefits, by 0.00044651. A second calculation at that coordinate uses the posterior of the law in a recursive optimization.

These gaps compare two optimal returns under the stated prior, averaged over eight equally weighted coordinates. More information may increase both returns without ordering the differences between them. For example, revealing which law holds makes the current condition and stage sufficient once the coordinate is known. The gain from memory then vanishes even on Throughput. Other priors or changes to the dynamics could leave more room for memory.

## Estimating the New Contract From Short Records

For each independent triple of signed observations use two numbers.

```text
T = (U₁U₂ + U₂U₃)/2
J = U₁U₃ = 2T² − 1
```

Their means are a and b in the [hidden family](identification.md). The probabilities of T being +1, −1, or zero are `(1+2a+b)/4`, `(1−2a+b)/4`, and `(1−b)/2`. For M observations of T it suffices to count positives and negatives. These counts have a multinomial law. [The calculation](moments.py) integrates all pairs of counts. Treating the two adjacent products as independent labels would be incorrect.

The [projection rule](protocol.md#comparisons-and-work) clips the observed moments to a feasible region before computing the two ratios. This introduces bias. Near a = 0 the two ratios are unstable even when both moments are estimated well. At Strong, only four triples give expected regret 0.023434 for the hidden forecast against 0.023553 for Linear. At Fast and 64 triples, the Last Sign rule loses 0.001200 against 0.001894 for the hidden rule. With known parameters, Linear would lose only 0.000003 at Fast.

## Changing the Fitted Rule or the Actual Mechanism

The projection gives every method a shared assumption about the feasible moments of H. General two-sign or linear models need not satisfy it. Although population persistence is strictly below one, the fitted ratios can reach one. At estimated q = 1 all four rules reduce to estimated persistence times the last sign. On Strong this happens with probability 0.68256 at four triples and 0.01864 at 64. With four triples the event that all T equal +1 alone has probability 0.6984⁴, about 0.238. Both estimates then equal one and the last sign controls the forecast even after an apparent contradiction.

Clipping need not maximize likelihood. Take three positive T and one negative. The fitted a and b are both 1/2. On the same boundary b = a, setting both to 2/3 multiplies the likelihood by `(6/5)³ × (2/3) = 144/125`. The comparison allows the same closed boundary for both estimates.

The [supplement](supplement.py) checks sensitivity after review. Hold the true parameters at Strong, draw all triples and the new episode under the indicated mechanism, and use regret against that mechanism throughout. The triples have the same law under all three. In the rows marked Yes, multiply estimated q by M/(M + 1) for all methods. This shifts both fitted moments toward zero and leaves the fitted persistence unchanged. No deployment feedback chooses the multiplier or estimator.

| Triples | Shrink | True Law | Hidden | Pair | Linear | Last Sign |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 4 | No | H | 0.023434 | 0.025080 | 0.023553 | 0.027690 |
| 4 | Yes | H | 0.015071 | 0.017761 | 0.014609 | 0.025157 |
| 64 | No | H | 0.004661 | 0.008878 | 0.006238 | 0.016819 |
| 64 | No | Pair | 0.012775 | 0.001451 | 0.008571 | 0.009393 |
| 64 | No | Linear | 0.006861 | 0.005825 | 0.003185 | 0.013767 |
| 64 | Yes | H | 0.004480 | 0.008801 | 0.006107 | 0.016805 |
| 64 | Yes | Pair | 0.012568 | 0.001375 | 0.008488 | 0.009379 |
| 64 | Yes | Linear | 0.006657 | 0.005749 | 0.003055 | 0.013753 |

The small lead over Linear at four triples under H reverses with this common change. At 64 triples it survives under H, but both competing models beat Hidden when either alternative generates the observations. The script prints the remaining four-triple rows. These cases test the sensitivity of a particular estimator. They give no independent evidence for choosing shrinkage.

## Strong Controls on the Same Five Observations

For known parameters, Pair and Last Sign condition on the last two signs and the last sign respectively. Linear minimizes expected squared error among all affine forecasts of the next sign. The hidden recurrence gives the conditional mean. Zero predicts no tendency toward either sign and hence a contract value of 1/2. Its expected return is 0.625. Add the Zero column below to 0.625 for the optimal expected return at each point.

| Point | Pair Regret | Linear Regret | Last Sign Regret | Zero Regret | Final Compression Regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strong | 0.007426 | 0.003053 | 0.016001 | 0.062209 | 0.002130 |
| Middle | 0.005020 | 0.001490 | 0.010973 | 0.030973 | 0.002804 |
| Moderate | 0.000629 | 0.000118 | 0.002330 | 0.010268 | 0.002118 |
| Fast | 0.000050 | 0.000003 | 0.000329 | 0.002283 | 0.000329 |
| Faint | 0.000015 | 0.000000013 | 0.000024 | 0.000034 | 0.000010 |
| Fresh | 0 | 0 | 0 | 0 | 0 |

The one-bit reference sees the **whole prefix before compression**, then must compress before the independent price arrives. Given two possible forecasts, assign each history to the nearer one. Given an assignment, predict the weighted mean in each group. Hence some optimal partition is contiguous in the sorted list of true forecasts. The calculator checks every split. The result bounds controllers whose entire information from these observations at price time consists of one bit. Granting the last observation as well changes the bound.

### What Fits in One Bit?

The [supplement](supplement.py) also optimizes a controller that may retain just one bit between signs. Time and the true parameters are known. After the fifth update the decision either sees only that bit, or receives the preceding bit and the last sign together. The second interface permits Pair by retaining sign four. All three columns below give regret under H.

| Point | Full History Then One Bit | One Bit After Each Sign | Previous Bit and Live Sign |
| --- | ---: | ---: | ---: |
| Strong | 0.002130 | 0.009120 | 0.004540 |
| Middle | 0.002804 | 0.006755 | 0.003286 |
| Moderate | 0.002118 | 0.002118 | 0.000573 |
| Fast | 0.000329 | 0.000329 | 0.000050 |
| Faint | 0.000010 | 0.000017 | 0.000011 |
| Fresh | 0 | 0 | 0 |

To enumerate the possibilities, represent one bit value by its mass p and the sum s of the next-sign forecasts weighted by their probabilities. The other bit value has mass 1 − p and sum −s. Splitting a cell (p, s) on sign u gives

```text
new mass = (p + u s)/2
new sum  = ρ(s + q u p)/2.
```

This follows from the [hidden update](identification.md#hidden-signs-and-a-single-scalar) because the denominator cancels the sign probability. Start from a constant bit. Each next bit is a subset of the four resulting cells. Enumerate the eight choices up to swapping bit names at each step. The final forecast in each positive-mass cell is s/p. Subtract the sum of s²/(8p) over those cells from Zero regret. Giving the final decision a live sign means using all four cells before the last compression. Mixing deterministic controllers cannot beat the best one. All updates exclude extra storage through actions or other observations.

At Moderate and Fast even Pair beats the first column. It uses more information at the terminal choice. The earlier three-stage tasks likewise allow a current condition in addition to the stored bit.

### Why Multiplying the Final Score Cannot Always Help

At Middle write each history as five signs. The exact next forecast ranks `−−−−+` above `+−−+−`. It also ranks `+−++−` above `−−+−+`. Adding the two preferred vectors yields exactly the same sum as adding the two alternatives. A single affine score therefore cannot satisfy both strict comparisons. Any monotone calibration of that score must also fail at least one. A wrong ordering costs positive expected return because the price has positive density between distinct forecasts. This argument permits any five weights and an intercept. It does not rule out an arbitrary nonlinear decoder or a table indexed by all 32 histories.

## Deployment and Recovery

The hidden update keeps two constants and one running number per stream. Computing training counts requires a counter for each of the two extreme outcomes and a total. Neither operation needs a second policy, a validation split, or a history of model snapshots. The nonlinear recurrence and Linear are alternative single forecasts. Evaluating two mechanisms and averaging their forecasts is a more expensive reference used only for the information bound.

The scalar [policy interface](../../../../../../src/rl.rs) receives the current observation. The preceding transformed outcome must therefore be visible in that observation or supplied through a suitable environment adapter. Charge any outcome still visible at the terminal price as extra information. For the stored-bit case supply only the price and retain the updated bit internally. Clear the scalar on episode reset. A [batched policy](../../../../../../src/rl/_runner/_batch.rs) needs separate state per lane, including the correct first-row flag. A failed batch must leave the previous state recoverable. For exact resumption also restore the lane association, episode position, any pending action, and the random stream. If the surrounding application already has a learned policy, the scalar could be a feature of one forward pass. The contract itself needs only arithmetic.

## Checking the Output

The first two blocks of `screen.py` use rational arithmetic before display, with integer square-root bounds for the training overlap. The finite estimation block integrates the multinomial weights in binary64. The [tests](test_visibility.py) compare a small case to exact fractions. The separate `ceiling.py` uses integers with a common denominator at each coordinate. The post hoc `supplement.py` uses rational numbers for the bounds, bit controllers, and triple probabilities. It sums fitted forecast errors in binary64.

The following are reference SHA-256 values for the complete standard output, using line feeds. They describe the displayed precision. The tests check identities separately.

```text
dde8b46b48cfcd9abbc7b1cc369f622c77708165c5703e9f358372eb920d39b2  ceiling.py
416c24a1943ce26c90372580300e2eaec4d8d3845bd45f391d87c3c8bec25d7a  screen.py
15301531c4b3637a20ad80ad9a9065e8e5d7adb25aab771d8e03fc3ab5b0992a  supplement.py
```
