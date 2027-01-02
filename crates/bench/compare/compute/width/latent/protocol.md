# Can Two Forecasts Reveal Where to Search?

## Question

The [known overlap study](../dependence/README.md) could identify repeated observations. Here the planner sees only the two hit counts for each offer. Can a moment estimate of precision improve placement over nominal size, a count of equal forecasts, or a cheap gain estimate? Can a simple equality count recover nearly all of that improvement? Test new strengths of dependence and a change in the offer distribution separately. This is the same contract task. It supplies no evidence for unseen task families.

## What Can Be Identified?

An independent pool has eight menus of 32 offers. Draw nominal size n uniformly from 4, 5, and 6 for each menu. Each offer has a latent success probability p. Its two forecasts each contain n Bernoulli trials. Pair positions across forecasts. Keep the first pair independent. For each remaining pair independently copy the first result into the second with probability r. Otherwise generate the second independently. Use one hidden r for the whole menu. The policy receives only n and the two aggregate success counts A and B per offer. Neither paired outcomes nor sample identifiers are available.

Conditional on p, n, and r the errors of the forecast means have correlation `rho = (n-1)r/n`. The variance of their average is `p(1-p)(1+rho)/(2n)`. Thus the effective size for the variance of this average is `2n/(1+rho)`. It differs from the number of distinct observations. Compute two statistics over the 32 offers.

```text
D = sum (A-B)^2
V = sum [A(n-A) + B(n-B)]
```

Given any fixed offer probabilities, `E[D] = 2n(1-rho) sum p(1-p)` and `E[V] = 2n(n-1) sum p(1-p)`. Estimate `d = 1-rho` by `(n-1)D/V`, clipped to [1/n,1] since at least one pair is independent. Keep the original fallback d of one when V is zero, which can overstate precision. Estimate effective size by `M = 2n/(2-d)`. Only a ratio of expectations gives the exact identity. The finite-menu ratio can be biased and clipping adds bias. This statistic cannot identify individual copies or the posterior conditional on both counts. With different correlations across offers the ratio targets a variance-weighted average. Other common errors could violate the moment model.

An exact match on every offer is a poor shortcut here. At least one independent pair per offer bounds the conditional probability of equal counts by `p^2 + (1-p)^2`. Convolution with the differences from other pairs cannot increase the largest point mass. Integrating over the uniform and Beta(3,1) priors below gives per-offer bounds of 2/3 and 0.7. Taking the product across independent offers gives an upper bound of `0.7^32`, about 0.0000111 per menu. Report exact matches, zero denominators, clipping, and sensitivity to separately dropping entire pools with an exact menu match or zero denominator. Keep all pools for the primary analysis.

## Panels and Transfer

Use development and validation panels of 192 new pools each. Use two new independent blind panels of 2,112 pools each. Commit [four salts](../../../../measurements/samples.md) (`commitments.json`) as SHA-256 digests of independent 256-bit lowercase hexadecimal strings. Generate each salt with `secrets.token_hex(32)` and hash the ASCII text without a newline. Keep the strings outside the source copy until both blind panels finish. Include the commitments, protocol, and executable inputs in `source.sha256`. This is local custody without an independent timestamp or external custodian. The first 64 bits of SHA-256 over `latent:<salt>:<decimal index>` give each pool seed, starting at zero. Reject duplicate seeds. Freeze the protocol, executable inputs, and seed commitments before collection. Lock fixed choices before creating blind tasks. Open both blind panels together. Retain partial records and disclose interruptions. Only an interruption before inspecting results permits a repeat of that incomplete panel with unchanged settings.

Draw a low r uniformly on [1/8, 3/8] per menu. Draw independent fair bits for stronger copying and the alternative offer prior. Draw three independent uniforms per offer. Each blind pool has four paired views.

- Under low dependence use the low r. Under mixed dependence add one half to r on menus with the first bit set. The new high range [5/8, 7/8] can reverse the ordering by true precision between different nominal sizes in the same pool. In the low condition the true size ranges for 4, 5, and 6 are disjoint. All reversals across sizes there reflect estimation noise.
- Under the original prior use the first uniform for p. Under the shifted prior use the maximum of all three uniforms on menus with the second bit set. This gives a hidden mixture of uniform and Beta(3,1) menus. The latter put more mass near one and can reduce disagreement at unchanged dependence.

Cross the two conditions for each factor. Reuse uniforms for the copy indicators, forecast trials, and 16 independent payment trials per offer across views. Include only low dependence with the original prior in development and validation. Never tune on the shifted views. The blind conditions share pools. They are paired stress tests, without increasing the independent sample size.

## Common Decisions

Use recurrent budgets B of 16 and 32 in each view. Pay for one initial prediction per menu including every skipped menu. Zero returns a uniform seeded draw in the highest tie of K equal to A+B. Order candidates by descending K and ascending index with that fallback moved to the front. All schedules share this order. No policy sees true rates, copy probabilities, priors, or payment counts before search. Only the explicitly marked reference receives a count of shared identifiers.

Use the [same serial search](../dependence/protocol.md#decisions-and-cost) with four visits per pair. Width W spends 2W recurrent calls. A selected offer's second visit reveals the additional payment successes h via the edge value `0.95 (9K/(2n)) + 9h/320`. Require exactly two visits per selected offer and integer recovery. Propose the first maximum of K+h on the paid prefix. Retain the common [protection rule](../switch/protocol.md#conditional-loss) against zero search. Compute posterior gains from the successes divided by 2n+18, times nine, and round each probability of losing more than 0.5 upward to a basis point. Enumerate positive proposals to maximize summed gain subject to at most 5% modeled pool risk, breaking ties by lower risk and then smaller mask.

The initial forecast, readout, and protection always use nominal evidence 2n. The only policy change at a given width is placement. Placement can still change the error in the common guard because dependence affects its calibration. Report proposals before the guard as well as protected actions. The working model assumes independent evidence and a uniform prior. Both copy dependence and the changed prior can invalidate its risk estimate. No conditional guarantee applies here.

## Placement and Controls

Each paid method spends the full budget. Fixed two, four, and eight search the first B/(2W) menus at their respective widths. All other paid methods search four offers on B/8 menus. Break ties by menu index.

| Schedule | First Menus Chosen |
| --- | --- |
| Nominal | Smallest n |
| Equal | Smallest n, then most offers with A equal to B |
| Raw | Smallest M using d of `3D/(32n)` clipped to [1/n,1] |
| Moment | Smallest M using the ratio above |
| Identifiers | Smallest `2n/(1 + J/(32n))`, where J is the number of copied trials |
| Proxy | Largest nominal score below |
| Scaled | Largest score with M in the variance calculation |
| Equal size | Smallest size inferred from the match rate below |

Use exact integer cross products to order sizes. Raw substitutes the uniform expectation of p(1-p) for the per-menu estimate. This expectation is 1/6 under the uniform prior and 0.15 under Beta(3,1). This changes the expectation of d before clipping under raw by a factor of 0.9. Identifiers is a privileged reference. Knowing how many trials were copied does not determine the best placement. The original equal schedule breaks ties within n only.

Equal size allows a cheap equality count to change the order between different nominal sizes. Let e be the fraction of offers with equal hit counts. Under the uniform prior the probability q(n) of equal counts with n independent pairs is

```text
q(n) = sum from k = 0 to n of choose(n,k)^2 / ((2n+1) choose(2n,2k)).
```

With every possible pair copied, q(1) is 2/3. Interpolate linearly between the two endpoints. Use the projection of `(e-q(n))/(2/3-q(n))` onto [0,1] to estimate r, multiply by `(n-1)/n` to estimate rho, and rank by increasing effective size. The true relationship need not be linear. Use this schedule for the primary comparison with moment. For calibration alone, also invert the uniform-prior curve obtained by averaging q(n-j) over the binomial distribution of j copies in n-1 pairs with copy probability r. Use 54 bisection steps on the unit interval. This diagnostic estimates correlation offline and makes no decisions. A gain over linear interpolation cannot establish that equality counts are intrinsically insufficient.

Adapt the [earlier gain proxy](../precision/protocol.md#estimating-search-gains). For each leading offer let `m=(K+1)/(2n+2)`. Set `v=16m(1-m)/((L+3)(L+18))`, using L of 2n for proxy and M for scaled. For each of three challengers i let g be the difference in m between fallback and challenger. Sum `4.5(sqrt(g^2+v_0+v_i)-g)` over challengers. Rank by this sum rounded to the nearest millionth with ties upward. Scaled changes only the variance input and serves as a diagnostic. Neither score is a guaranteed bound under this observation model.

Run zero and all three fixed widths separately at both budgets in development and validation. At each budget advance the two fixed widths with highest mean development return per menu. Select the better by validation return. Resolve either tie by smaller width. Retain this choice in every blind condition and compare against all fixed widths. The placement rules have no fitted parameters or calibration labels. Execute all twelve schedules independently on every blind view and budget. These comparisons cannot establish the best combination of width and placement. Only fixed allocation varies the width.

## Accounting and Review

Use one pinned CPU and one process per panel. Generate the observation counts and raw payment bits once per pool. Charge actual generation times and counts separately. Distinguish primitive uniform draws, distinct Bernoulli observations in a view, nominal inputs, and payment observations used. Include every simulated transition, initial row, recurrent row, and rejected proposal. State the costs of selection, table construction, and blind evaluation separately.

Time each eight-menu decision from fitting the forecasts from A and B through scheduling, recurrent payment fitting on demand, search, reading the actions, protection, and release. Exclude generation of the synthetic counts, independent review, serialization, and compression. Include calculation of the active method's scores. Charge the risk table once per panel process and amortize it over that panel's pools for each paid policy standing alone. Zero needs no table. Compare the complete amortized times.

Use the view order low, low with prior shift, mixed, and mixed with prior shift. Number the eight blind cells by view and increasing budget, starting at zero. Rotate the cell order by pool index plus its integer quotient by 24. Inside cell c rotate a Williams order of the twelve schedules by pool index plus c. Use offsets `0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6`. A complete block of 24 pools balances schedule positions and predecessors within cells. Every four blocks balance their positions against cell order. This does not balance predecessors across cells.

Use independent code to regenerate every observation, check recovery of paid counts, verify placements and scores, and reproduce the decisions. Report mean and absolute errors of estimated correlation relative to its generating target, including by nominal size, hidden strength, and prior. Count changes in placement and actions separately. Report coverage of the best offer, final hits, mean regret, severe losses and gains, the worst loss with its location, and costs against all schedules.

## Tests

Each of eight scenarios has ten one-sided requirements or comparisons. Apply a Bonferroni tail of 0.05/80. For each use a corrected pooled bound and require the same observed direction in both blind panels. Where a test requires several inequalities, each must clear the same tail. The unit is an independent pool. A zero estimated variance never establishes a mean gain.

1. Moment improves mean expected return per menu against zero and each fixed width, including fixed four at matched width.
2. Moment improves over nominal size.
3. Moment improves over equal size.
4. Moment improves over raw.
5. Moment improves over proxy.
6. Equal size improves over nominal size.
7. Equal size retains at least 90% of moment's improvement over nominal size. Require a positive lower bound for `equal size - 0.9 moment - 0.1 nominal` and positive results in items 2 and 6.
8. Against zero, the probability of any loss above 0.5 on any menu under moment has upper limits below 5% both among all pools and among pools with any changed decision.
9. Repeat item 8 against both the selected fixed width and fixed four. Require both comparisons with their own changed pools.
10. Require a positive lower bound on 1.02 times fixed decision time minus moment decision time against both the selected width and fixed four. Include the same table charge on each side after multiplying the fixed decision time. This allows 2% overhead on the decision work alone.

For returns use paired per-pool differences with sample standard deviations and approximate normal lower bounds. A single contrast needs about 0.0626 paired standard deviations for 80% power. Joint power can be much lower. Use exact one-sided binomial upper limits for risk. At most 166 of the 4,224 pools may be affected overall. Even with zero losses at least 144 changed pools are needed. Mark insufficient denominators. No changed pools provide no conditional evidence. For time use paired 24-pool block means, center separately by panel, and estimate variance with Bartlett weights of `1-lag/(L+1)` through L of 4. Never form lag products across panels. Use the Student critical value with 87 degrees of freedom, based conservatively on the 88 complete blocks in one panel. Only one process runs per panel. The bounds do not capture variability across processes or hosts. This approximate timing comparison needs about 4.18 standard errors for 80% power. Also show L of 0 and 16. Require the lag 16 result for timing stability.

Items 1 to 5 address the added value of the moment rule. Items 6 and 7 address the usefulness of a simpler signal. Actual latency is measured separately. Failure to distinguish two methods does not establish equivalence. Require items 1 to 5 and 8 to 10 for replacing fixed search in a scenario. Report each scenario separately even when transfer fails. All other comparisons are descriptive, including comparisons using every fixed width for risk and time.

## Review before Collection

The first draft had SHA-256 `237b162435c59f265a241b9ef0cbafc7184113fb0058e9e23dcb09aac8d7ae1b`. Review identified a limitation of breaking ties by equal counts within n. Before collection we replaced the shifted diagnostic with equal size, made that stronger control primary, and added fixed four to the risk and time intersections. We tightened the range of d and applied the timing margin to decisions before adding the shared table cost. The commitments and number of tests stayed unchanged.
