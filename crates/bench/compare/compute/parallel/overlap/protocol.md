# Does Conditioning on Counts Improve a Delayed Decision?

## Scope and Decision Before Data

Preregistered development and independent measurement plan. Freeze this document and its implementation before drawing development inputs. A second freeze and independent key are required before the main measurement. This is an independent single-decision screen. All numerical choices precede evaluation. Retain the existing default search. A positive result could justify a new blind problem with a real expensive predictor. This study alone cannot justify a production option or a hardware claim.

A controller can pay a known premium to change the initial displacement of a load. It must then commit to a fixed correction routine. The two actions can reach the same public displacement with different densities. An initial forecast may miss a common shift in the terminal payoff. The question is whether conditioning on the exact action counts improves the raw net return per decision over a centered contrast, a predicted baseline, or deliberate allocation of the samples.

- **Passive access.** Receive independent labeled trajectories with both model scores at each sampled point. Test All against every other method that can use this information. Pair is also a control. No control of latent uniforms.
- **Active access.** Allow choice of model quantiles, simple strata, coupling, and direct draws from two known residual laws. Test each full conditioning method chosen in advance against all cheaper or structurally different controls. These comparisons are descriptive. The analytic ceilings below rule out using them to justify the proposed expensive experiment. A passive benefit can survive as a conditional research finding if generation cannot be changed. Do not route inputs to different methods by state or observed samples.

All, Pair, Row, and Balance follow the fixed-count derivation in `crates/bench/compare/compute/parallel/matching/`. Use only the companion `center.md` there for the contrast derivation, SHA-256 `68bebbb6ac39730cc3f8d3699f836a39f7d4b334de5d9fdf6b348f73d8fcfc81`. We add genuine control of the generation law and changes in a known action cost. The scope is a raw contrast under fixed continuation, without recursive guarantees for the new rules.

## Model and Information Timing

At each decision compare A and B. Charge costs `max(C,0)` and `max(−C,0)` respectively. Choose A only when the estimated gross difference strictly exceeds C. Choose B on exact ties. The public input is C plus one common, fixed forecast call supplying a predicted baseline p and the two normalized planning kernels. The call is synthetic. Its outputs model access to a cheap predictor. No neural inference, training, or tuning is measured.

The continuous design uses a displacement z on [−1,1] with densities `A(z)=(1+αz)/2` and `B(z)=(1−αz)/2`. Take `α=l/4`. Thus `M=(A+B)/2` is uniform, `δ=(A−B)/(A+B)=αz`, and `TV(A,B)=α/2`. The contrast magnitude varies across the entire interval. No component membership is supplied.

Each rollout starts at x₀=z. The concealed environment context has a direction b, a gate, a baseline error e, and a noise amplitude σ. Use the following motion and payoff.

```text
t = 1,...,24
xₜ = xₜ₋₁ + clamp(b/2−xₜ₋₁, −1/32, 1/32)
P = (1/24) Σ |xₜ−b/2|
g = 1 if b x₁₀ is in the specified gate, else 0
I = 1 for the bottom eighth of a fresh uniform shock, else 0
Y = p + e − P − 2g + σ (1/4 + g)(1/8 − I).
```

The two gates are `[9/32,11/32)` and `[18/32,20/32)`. The first exposes a common region to a serious loss. The second lies near the edge favored by one action. A hit costs eight times the largest purchase price. The shock has zero mean and a larger range near a hit. Common shocks cannot generally cancel the whole disturbance.

The controller gets the action labels where appropriate, z, the two model scores, and the scalar Y. It receives no b, gate, e, σ, shock, path, hit indicator, true value, or scorer access. Active methods set quantiles or request shared randomness before seeing rewards. They cannot ask for a better quantile after the call. The response function is a black box to each estimator. Common context is held fixed within a decision. No policy may learn a map from the finite test catalog or infer a ground-truth model from keys, job order, or neighboring rows. This restriction represents an expensive simulator with a cheap first density. If the full response formula and hidden context are available, direct integration is the reference and sampling has no demonstrated purpose.

A real deployment would require an analogous conditional law under both actions and the ability to score a **planning** transition. This experiment matches the evaluation and planning laws to isolate the estimator. Its candidate decisions use no true deployment probabilities or withheld labels. The analytic comparison will report the cost of scoring both model densities. It must not be represented as a test with model error.

### Frozen Factor Grid

| Input | Values |
|---|---|
| Public tilt l | 2, 3 |
| Signed cost C | −1/4, −1/8, 0, 1/8, 1/4 |
| Public forecast p | −1, 1 |
| Hidden baseline error e | −1/2, 0, 1/2 |
| Hidden direction b | −1, 1 |
| Hidden gate | Central, edge |
| Hidden shock multiplier σ | 0, 1 |

Use all 480 cells at equal weight. p is an independently supplied predictor of the common offset, and e is its error. Each forecast is established before any transition. A fixed midpoint correction is specified below. No label is used to fit the predictor, select a correction, or change the grid. The ideal baseline needing the actual conditional mean is excluded from all choices and gates. Report by individual cost, zero or nonzero noise, gate, tilt, direction, forecast, and error. Also report the crossing of cost, noise, and gate. Also report the slice at e = 0 and the pooled nonzero slice. Only Zero can respond to p at fixed e. The varying e affects fixed centers. Other methods see a common translation. Repeats over crossed factors carry the declared weights but do not provide independent replications.

The exposed impulse is a modest noise perturbation. Under M its mean conditional variance is `(7/64) ((31/32)/16 + (1/32)(25/16))`, close to 0.012. The gate term alone has variance `4(1/32)(31/32)`, about ten times that. This grid does not address the regime of almost pure noise.

## Exact Executable Model and Sign Certificate

Use Q = 65,536 bins and their midpoints. This is a finite machine model for a continuous scoring problem. For bin j from zero to Q−1 put `qⱼ=2j+1−Q` and `zⱼ=qⱼ/Q`. Let `D=4Q²=2³⁴`. The bin masses in units of 1/D are `4Q±lqⱼ`. The cumulative masses before bin k are

```text
F_A(k) = 4Qk + l k(k−Q)
F_B(k) = 4Qk − l k(k−Q).
```

Invert the integer uniform u in [0,D) with `F(j) ≤ u < F(j+1)`. Search by bisection and check both endpoints. The sampler needs no retry. The model contrast is `δⱼ=lqⱼ/(4Q)`. Its mean square under M is `r=l²(Q²−1)/(48Q²)`. The grid total variation remains `t=l/8`. These are fixed properties of the proposal model. Supply them to each estimator able to use them. Any later setting needing a numerical overlap integral must count it separately.

Independent scoring can sum over all Q grid points using rational masses. Compute mean path costs using the identity `|xₜ−b/2|=max(|z−b/2|−t/32,0)` where t is the step. Integrate the independent impulse exactly by dropping its zero mean. Keep the issue of trajectory order separate from this scorer. A second verification should integrate piecewise densities, using the following boundaries.

- All 24 path cost terms have slopes of magnitude at most one. Their breakpoints align with bin boundaries. The two intervals that yield a hit in the oriented variable `bz` are `[−1/32,1/32)` and `[28/32,30/32)` up to endpoints. Both boundaries also align, so their masses agree exactly with the continuous calculation.
- Within a bin let u measure position relative to the midpoint and s be the slope of the mean payoff there. The integral error from multiplying the affine payoff by an action density is exactly `±αs∫u² du/2 = ±αs/(3Q³)`. Thus a per-action value differs by at most `α/(3Q²)` and the gross gap by at most `2α/(3Q²) ≤ 1/8589934592`.
- Flag every true grid margin `|Δ−C| ≤ 2α/(3Q²)` before any claim about the direction of the true continuous choice. Retain all such cases for the finite study. The regret of a fixed choice changes by at most this same bound. The certificate covers ground-truth labels and fixed actions only. Even a very small displacement change can flip a sampled score near a threshold. Do not claim continuous decision rates or an ordering of the continuous algorithms.

Use exact integer scores scaled by `24Q` for Y and `4Q` for δ. For m = 2 the count likelihoods have four integer factors below 2¹⁹. Count numerators, signed sums, and comparisons fit signed 128-bit integers if ratios are cross multiplied after canceling common denominators. Check all multiplications, divisions, and additions. Validate independently against unbounded arithmetic before sampling. A representational failure is an invalid run. Never repair a near tie with a floating tolerance.

## Candidate and Control Rules

Use two observations per action or per residual law for a total of four. Within a repeated sample pair, use the same fixed first and second index. For a record packet let N = 4, `dᵢ=δ(zᵢ)`, `s=Σ dᵢ²/N`, and `S=2Σ(dᵢ−mean(d))Yᵢ`.

| Code | Estimate of the Gross Advantage |
|---|---|
| Direct | Ordinary difference of the two sample means |
| Pair | Conditional difference after erasing the two source assignments within each pair independently |
| All | Conditional difference after erasing the assignments of all four records, preserving the two quotas |
| T | `S/(N−1+r)` |
| U | Compare `S−C(N−1+s)` with zero |
| Overlap | Balance with center `Σ(1−dᵢ²)Yᵢ / Σ(1−dᵢ²)` |
| Row | Difference of the two mean returns using separately normalized weights `1+dᵢ` and `1−dᵢ` |
| Zero | Balance at zero |
| Forecast | Balance at p |
| Mid | Balance at `p−1/2` |
| Pilot | Spend A0 and B0 on a center and use the held pair A1 and B1 |
| Cross | Average Pilot with the estimate obtained by exchanging the two pairs |

Balance at a fixed c gives `Σ dᵢ(Yᵢ−c)/2`. Keep the choice cost separate from each sampled Y. U compares signed scores and its ratio can be biased. For independent draws `E S=(N−1+r)Δ`. Its fixed cost score therefore has mean `(N−1+r)(Δ−C)`. This does not control greedy regret. Overlap exactly matched All for the earlier three-outcome example and may be biased here. Include the zero-search, zero-rollout comparator Cheap, choosing A when C < 0. Pilot and Cross apply only to I. For a held pair j, average the two returns in the other pair to obtain the center c. Estimate `Σ dᵢ(Yᵢ−c)` over the two held records. The center is independent of that pair conditional on the context, so the contrast has the right mean. Cross uses both orientations within the same four records. This charges a pilot without buying more trajectories.

The Mid correction of 1/2 is a coarse half unit for the tracking cost. The largest movement cost before the gate is 71/64. Half its range rounds to 1/2 on a grid of half units. The gate is a separate exceptional loss. This is a fixed design choice preceding calculation of the analytic grid. Mid can nearly match an optimal center on some slices. Report the empirical error of All against the theoretical variance curve of Mid at each tilt, gate, direction, and impulse scale using the known center calculation in `noise.md`. Evaluate the predicted offset once per packet, without treating the repeats as new observations. Give the signed interval of e on which Mid has lower theoretical mean squared error than the empirical error of All, with no inference on the interval endpoints. Avoid symmetric thresholds on the absolute value of e when the interval is off center. No procedure is selected using these diagnostics.

### Twelve Ways to Supply the Four Outcomes

Index the two slots of each input by j = 0, 1. Every simulation packet begins from the same four independent rank words and four independent shock words. Each word is uniform on integers in [0,D). Pair the results across methods. A stratified rank for slot j is `jD/2 + floor(u/2)` with independent u unless otherwise stated. Sharing a shock means supplying its underlying uniform to the simulator. No estimate is allowed to inspect it.

| Design | Displacements and Impulses | Reported Rules |
|---|---|---|
| I | Independent displacements and impulses | All twelve in the preceding table |
| G | Independent displacements and one common impulse across all four | First ten, through Mid |
| S | Separate rank strata for each action, independent impulses | Direct, All using all four slot kernels, Zero, Forecast, Mid |
| SG | As S with one common impulse across all four | Direct, All using all four slot kernels, Zero, Forecast, Mid |
| C | Common rank and impulse within each cross-action pair | Direct |
| SC | Common stratified rank and impulse within each cross-action pair | Direct |
| Systematic | One random rank offset in the first half, translate by D/2 for the other stratum, share across actions. Use a common impulse per pair with the next offset shifted by D/2 modulo D. | Direct |
| RI | Independent draws from each signed residual law | Residual difference |
| RS | As RI with separate rank strata | Residual difference |
| RC | As RI with common rank and impulse in each pair | Residual difference |
| RSC | As RS with common rank and impulse in each pair | Residual difference |
| Mirror | As RSC but use complementary rank `D−1−u` for the negative residual | Residual difference |

When sharing across actions, take the A or positive slot's word. When sharing across the whole batch, use its first slot. Every row evaluates all four generated records even if their realized values agree. The Systematic design shares both action ranks in a stratum and uses the A first impulse as its first offset.

For I and G the All likelihood for an assignment is the product of its four action masses, normalized over the six subsets of size two. G conditions on the common impulse, which is independent of all source choices. This preserves the conditional argument for linear scores, even if the noise norm ordering does not hold for G. For S and SG, the slot likelihood for action a, stratum j, and observed bin k is the length of the intersection of the two integer intervals

```text
[F_a(k), F_a(k+1))    and    [jD/2, (j+1)D/2).
```

Average over all 24 permutations of tagged records with product weights from these four slot kernels. Retain ties as distinct tagged draws. Independence conditional on a single common impulse again suffices. Counting a bin that spans the half boundary as belonging entirely to one stratum would change the posterior. The fixed-center Balance controls use the same stratified records. Each action's two marginal strata average to its model law. Linearity keeps those controls unbiased. No conditional estimator fitted for independent draws is applied to ranks coupled across actions. U is called Sample in the earlier small examples.

### A Simpler Centered Control for Stratified Inputs

The 24-term calculation is unnecessary for nearly every S and SG assignment. Let β and α₀ denote the median bins under B and A. Their cumulative mass intervals straddle D/2 and β < α₀ for both tilts. Outside those two bins an observation can occupy exactly the following slots.

| Bin | Possible Sources |
|---|---|
| Below β | A0, B0 |
| Between β and α₀ | A0, B1 |
| Above α₀ | A1, B1 |

Each outer group has one or two records. A singleton at the low end must come from B0. A singleton at the high end must come from A1. Two records in either outer group occupy both of its slots. The middle then has either a forced assignment, a pair, or no records. Each doubleton uses two original kernel masses per record. Sum the two products within that pair, independently of assignments elsewhere. Their likelihoods factor, so this is exactly All with at most two ordinary Pair updates. Singleton coefficients are ±1/2. Pair coefficients are opposite. The whole estimator is invariant to a common reward shift.

For a low-cost alternative, fall back to Direct on the **entire batch** if any record lies in either median bin. That event depends only on the unordered observations. On this event the conditional mean of Direct given those observations still equals All. This preserves the expected contrast. The four slot masses at one bin sum to `2(A+B) = 4/Q`. The chance of fallback is at most `8/Q` by a union bound. Even if every fallback changed a decision, the absolute expected net difference on this grid would be at most `(8/Q) × 89534968615/412316860416 < 0.000027`. The cost is two precomputed median indices per tilt, four bin checks, and up to four two-factor products. This [structural control](test_ceiling.py) needs no extra samples. It is a deterministic ceiling on the value of using full enumeration. Keep both original 24-term scores for diagnostics. Neither can justify that extra computation under the proposed 1/200 threshold. A win over fixed centers alone cannot be attributed to matching.

**Mirror check.** For the central gate and C = 0, Mirror always gives the correct greedy action. The rank reversal produces z and −z with z positive. The gate depends on `|z|` there and the common impulse cancels. The path penalty is weakly increasing in initial distance and strictly increasing above 1/32. The more distant start is over 1/2 from the target. Each paired difference therefore has sign b. Integrating the same comparison against the positive residual density gives that sign for the true difference. Check this property in every applicable packet. Never use b to choose an action.

### Why Deliberate Allocation Is a Strong Control

For `t = TV(A,B) > 0` let P and Q′ be the normalized positive and negative parts of A−B. Then

```text
Δ = t (E_P Y − E_Q′ Y).
```

Here the two residual masses in integer units are `16 max(qⱼ,0)` and `16 max(−qⱼ,0)`. On the positive side the cumulative mass before bin k is `16 max(k−Q/2,0)²`. The negative side uses the increasing cumulative function `F₋(k) = D−16 max(Q/2−k,0)²`. Thus the same rank approaches `(√v,−√(1−v))` in the continuous model and the complementary rank gives `(√v,−√v)`. Both support one exact inverse per record with no rejection. Use t times the difference of the residual sample means. These are contrasts for a single decision. They do not recover each absolute action value.

For independent residual draws, decompose A and B into their common part of mass 1−t and their respective residuals of mass t. Mixture variance is at least t times each residual variance. Hence

```text
Var RI = t² (Var_P Y + Var_Q′ Y)/m ≤ t Var Direct.
```

For independent noise of constant variance σ² the contribution is `2σ²t²/m`. This attains a lower bound if the generator can change. To see it, assume the same rule across bounded f and a linear estimate with weights independent of the response noise. Require the right mean at `f=sign(A−B)` and at zero. The expected contrast is 2t, so the squared inner product bound gives `E Σ cᵢ² ≥ 4t²/N`. This statement requires conditional mean f given the design, no response-dependent allocation, and independent residual errors. It does not apply to imposed noise coupling. Since `t²=(E_M|δ|)² ≤ E_M δ²`, deliberately changing the proposal can beat the fixed-design noise floor. There is no general comparison with All for varying variance, design variance, or greedy choices.

The construction uses the familiar [Jordan decomposition in policy estimation](https://arxiv.org/abs/2004.04843) and the same normalized residual measures as [coupling based on total variation](https://proceedings.mlr.press/v130/wang21d.html). It applies them to the exact difference of two finite actions. It needs an actual residual sampler. Buying a large number of rejected or unscored proposals outside the declared budget would invalidate the comparison.

## Analytic Opportunities and Limits

The following margins use the exact integer grid. Each entry is Δ minus C, rounded here to nine decimals, for b = +1. For b = −1 reverse the row and negate it. Neither the common shift nor the impulse scale affects this table. The [independent scorer](geometry.py) also integrates the continuous densities. Before collecting observations, print the table using `python3 -BS geometry.py`.

| Gate | Tilt | −1/4 | −1/8 | 0 | 1/8 | 1/4 |
|---|---:|---:|---:|---:|---:|---:|
| Central | 2 | 0.431533813 | 0.306533813 | 0.181533813 | 0.056533813 | −0.068466187 |
| Central | 3 | 0.522300720 | 0.397300720 | 0.272300720 | 0.147300720 | 0.022300720 |
| Edge | 2 | 0.374893188 | 0.249893188 | 0.124893188 | −0.000106812 | −0.125106812 |
| Edge | 3 | 0.437339783 | 0.312339783 | 0.187339783 | 0.062339783 | −0.062660217 |

No ground-truth sign is uncertain at the grid error bound. Of the 40 distinct geometries with costs, two have absolute margin at most 1/1024. Four lie within 1/1024 of the severe error threshold 1/8. Keep the original threshold and report each of these two slices and its complement. A count of mistakes can overstate the importance of a near tie. The closeness of some points to the severe threshold also precludes extrapolation of that rate to a changed grid.

**Active gain limit before the experiment.** The [deterministic calculation](boxes.md) uses only cases where the candidate must choose incorrectly. It counts whole groups of four displacement intervals. For each group compare the sign of the unnormalized price difference over the entire box to the true sign. Allowing the payoff to vary independently of the displacement can only weaken this bound. Use zero as a regret lower bound everywhere else, including the entire half with noise. The exact net gain over Mirror is **at most 0.002176 for I or G All and at most 0.000504 for S or SG All**, below 1/200 regardless of study size. The [reproduction](boxes.py) requires no sampled packets. An independent enumeration over labeled slots using full permutation scores gave the same fractions. The separate power calculation below explains why the sampling experiment would be uninformative for this threshold even against a perfect active decision.

**Risk correction before the experiment.** The gate loss already enters net return. The exact net optimum would increase the raw gate rate over Cheap by `319/81920`, more than the proposed allowance of 1/400. Retain this raw comparison descriptively. For the guard, let G be the probability of hitting the gate under an action. At each input use

```text
avoidable(action) = max(G(action) − G(net optimum), 0).
```

It is zero at the exact optimum. In the absence of a unique optimum, tie to B. In this grid Cheap also has zero avoidable risk. Six of the forty inputs can incur positive avoidable risk. Their average possible contribution over the full grid is `203/40960`. Report both the raw and avoidable quantities. Gate occupancy and its joint probabilities with an impulse and a live impulse are exact expectations under the selected action, `G`, `G/8` and `σG/8`. The avoidable measure is an asymmetric error diagnostic on six cells. It gives no absolute safety guarantee. For example, it is zero even at a high-risk optimum. Across these cells a fair coin has grid average `203/81920 < 1/400`. Near a tie the diagnostic changes abruptly when the optimum changes. A safety-critical use would need a separately chosen risk constraint.

## Costs and Records

The primary score is **expected net return per decision** in the original utility units. Keep work separate. Each search method has one common forecast and kernel application, four inverse operations of sixteen bisections plus two endpoint checks per draw, four controller paths of 24 transitions, and four terminal responses. A call to the synthetic root head is a logical charge for common input data. It has no measured network delay. Cheap consumes the known price only. No method gets a fifth trajectory. The pilot consumes two of the four paths. Cross reuses those same two pairs.

The [cost ledger](catalog.py) gives the logical work per rule. Every design has an input budget of eight words. Systematic uses two independent words, paired designs use four, G and SG use five, and the remaining designs use eight. Direct and residual estimates need no density scores after generation. Centered estimates use pairs of model scores on all four observations, except that Pilot needs scores only for the two held records. Pair evaluates four possible pair assignments in total. All on I and G evaluates six products of four masses. All on S and SG uses sixteen slot scores and 24 likelihood products. Known r, signed residual masses, and the inverses are available in closed form on this problem. There is no sorting, rejection, external calibration, or tuning. No neural network or separate predictor is trained. The additional cost of learning or approximating these quantities on another task must enter a future budget.

Within a design every estimate uses the **same** four records. Across designs share only the prescribed random inputs. Recompute each path for each design, including the cases with coincident displacements. Supply each variant's shifted total to the scoring rule. Reuse each trajectory for all forecast, shift, and impulse variants and all five prices. The implementation records elapsed generation and exposure plus reduction by shared design and shard, and end-to-end elapsed time per shard. Python records separate verification and report costs. These figures include instrumentation and shared arithmetic. They cannot identify marginal per-rule latency. Each reported method points to its actual shared timing category. No speed claim or reduction in call count follows from shared replay.

| Phase | Blocks | Independent Packets | Paths in Replay | Control Steps | Choices per Rule | Score Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Development | 256 | 2,048 | 98,304 | 2,359,296 | 122,880 | 3,932,160 |
| Main | 4,096 | 32,768 | 1,572,864 | 37,748,736 | 1,966,080 | 62,914,560 |

These counts cover the Rust replay. The independent Python verification repeats the decisions using direct finite formulas and a separate permutation sum. Report that work separately. Replaying for correctness supplies no extra observations for inference.

### Integer Endpoints

A score record contains 40 little-endian signed 32-bit ceilings `ceil(2²⁴ times estimated gross difference)` in the exact order of [the ledger](catalog.py). For U record the associated ratio. Cheap uses a zero comparison and reports no estimated value. All five prices lie on this grid. For any integer k, `ceil(x)>k` if and only if `x>k`. Check the ceiling at runtime with integer inequalities and verify every price sign independently using unbounded arithmetic. Discrete choices incur no rounding error. For descriptive score dispersion use the stored ceilings divided by 2²⁴. The within-cell variance uses the population divisor n for the observations in that cell. The individual errors are less than 2⁻²⁴, and the change in within-cell standard deviation is at most 2⁻²⁴ by the centered norm inequality. For the center diagnostic the squared errors differ by less than `64 × 2⁻²⁴` since all estimated differences have magnitude below 24 and the true gap is below one.

An absolute return is below seven. Each action or slot mass is below `7Q` in integer units. The largest assignment sum is bounded by `24(7Q)⁴` and a signed numerator by `24(7Q)⁴ × 4 × 7 × 24Q < 2¹⁰⁷`. Pair uses only two products per two records. The contrast formulas use sums of four scores, squares, weighted returns, and at most products of these sums. With `|dᵢ| ≤ 3/4` their integer numerators are below the assignment bound. Reduce the reporting scale against the payoff scale to 32/3. Multiplying by 32 gives less than `2¹¹²`, with slack for verifying the adjacent ceiling. Use checked Rust overflow even when optimizing. Any overflow, mismatch, missing packet, or incomplete timing log invalidates the run.

## Randomness and Frozen Comparisons

An independent operator generates a separate raw 32-byte key **after** each source freeze and records its SHA-256 commitment before collection. Require distinct keys for the phases. For each phase generate a single continuous SHAKE256 stream from the ASCII domain concatenated with the raw key bytes, as in [the standard library expander](inputs.py). The development domain is `overlap-dev-v1`. The main domain is `overlap-v1`. Do not reset a stream at shard boundaries. Record source and worker executable digests before each collection. A digest of `run.json` is an archive check created after collection. It cannot certify a prior commitment or when an experiment occurred. Independent operation and preservation of the pre-collection records remain necessary. The [reviewer](review.py) replays both raw archives when reviewing a main study. Reject missing or extra records, inconsistent times, phase reuse of a key or an input, score or receipt digest, or incomplete comparison sets.

Take eight consecutive little-endian 64-bit words for each packet, keeping the low 34 bits of each. The four ranks precede the four impulse words in A0, A1, B0, B1 order. Input order is block, direction, tilt, and gate, in the declared order of the factors. Output order within a packet is impulse scale, public forecast, and baseline error. The five costs use that same output. The analysis treats the stream as independent uniform words. This assumption concerns search randomness conditional on the declared grid. The intervals give no coverage guarantee on unseen tasks.

There are 41 methods including Cheap. For passive access compare I All with the other eleven I rules and Cheap. For active access compare each of I All, G All, S All, and SG All with the 37 methods outside this four-method set, including Cheap. These give 160 comparisons including 12 repeated passive contrasts. Keep the full count in the simultaneous bounds. Only passive access can qualify for higher-cost study. The six comparisons among the four candidates are descriptive. They never determine a pass or a stop. Report all controls relative to ordinary I Direct, including signed residual and common randomness controls, with results by price, impulse, forecast error, gate, and tilt. Never report a per-state oracle choice among these methods as an implementable policy.

### Development Can Rule Out a Large Gain

Run 256 blocks only. This stage may exclude a particular candidate from a costly next experiment. It cannot establish a positive result. For each comparator let X on one independent packet be the average of `|Δ−C| 1[choices disagree]` over its 60 forecast, error, price, and shock combinations. The gross gap Δ is the true fixed difference at this input. This weighted disagreement is an upper bound on the possible net gain, even if every disagreement favors the candidate. Report conventional disagreement, X, and actual paired gains. In particular preserve All against T, U, Mid, and Cheap. For zero cost the signs from Row, T, and U must agree in both I and G because all use the sign of sample covariance.

There are 2,048 independent packets with equally represented geometries and possibly different laws. Use the common deterministic upper bound `L = max_geometry mean_cost |Δ−C| = 299397808067/1099511627776`. For `X/L` in [0,1], write p for its observed average and q for the average of its expectations. For any negative λ, the chord bound on the exponential gives a product of terms `1 + (exp(λ)−1) E[X/L]`. The arithmetic and geometric mean inequality bounds this product by `(1+(exp(λ)−1)q)ⁿ`. Markov's inequality optimized over negative λ then bounds the lower tail at p ≤ q by `exp(−n kl(p,q))`, with binary relative entropy kl.

Invert this bound on the upper side at `n kl(p,q) = 9` and multiply by L. The simultaneous error probability is at most `160 exp(−9) < 0.05`. At zero disagreements the endpoint is `L(1−exp(−9/n))`. At p = 1 the endpoint is L. The [implementation](blocks.py) brackets the endpoint from above by bisection on multiples of 2⁻⁴⁵, evaluating a conservative lower bound on kl. Log inputs are positive rational numbers with numerator and denominator below 10¹⁰⁰. Use 72 significant decimal digits. The log of a rounded ratio has absolute input error below 10⁻⁷⁰ and the logarithm itself has magnitude below 231. Deduct 10⁻⁶⁰ from each rounded natural logarithm for a downward allowance. Print upper endpoints rounded up again.

**Stop only for a certified ceiling.** If any declared four-call comparator yields an upper endpoint below 1/200, record that ceiling for this candidate in that access setting. All such controls have the same number of terminal calls. Their generation laws can differ. If this happens for passive I All, do not start the main study. The separate analytic ceilings already preclude an active budget decision. Cheap is an additional zero-call bound and its true maximum improvement is about 0.03358, above this threshold. Wide intervals or low observed gains cannot by themselves eliminate a candidate. Report what useful mechanisms remain. Do not tune the grid, algorithms, or thresholds to rescue a result. No development record enters a later estimate.

### Independent Measurement for a Budget Decision

Only if passive I All survives development, freeze again before an independent main study. Preserve the full 160-comparison matrix for context if it runs. A candidate excluded in development does not become eligible by chance in the main results. Use 4,096 independent blocks. Score every policy against the true consequences of its chosen action. Report gross and net return, regret, best action hits, losses at least 1/8, gate rates, paired wins and losses, worst increase in regret, and score dispersion. An exact equality in true value would count both actions as correct. Preserve tie counts and both threshold slices.

For each pair average the following across all 480 inputs in each block. Take candidate minus control in net return, severe error frequency, and avoidable gate probability. Bound the absolute values by the corresponding averages of absolute net margin, indicator of absolute margin at least 1/8, and difference in avoidable risk magnitude. These fixed bounds are

```text
L = (89534968615/412316860416, 13/20, 203/40960).
```

Construct both endpoints using [the empirical Bernstein bound in Theorem 4](https://arxiv.org/pdf/0907.3740#page=2) scaled to [−L,L]. There are 480 simultaneous quantities. Use `ceil(ln(4×480/0.05)) = 11`. With n blocks and unbiased sample variance v the radius is

```text
sqrt(22 v/n) + 154 L/[3(n−1)].
```

The range, sums, and variance use exact rational arithmetic. Round square roots upward to multiples of 10⁻¹⁴ and displayed endpoints outward to multiples of 10⁻¹². The three minimum radii even at zero variance are about 0.002722, 0.008148, and 0.0000622. In particular the gain estimate must exceed about 0.00772 to make the primary limit possible. At a hypothetical standard deviation of 0.03 in net gain, the radius is about 0.00492. The grid could distinguish a gain of 0.01 at that dispersion. A smaller effect or greater dispersion can leave this study inconclusive.

**Higher-cost predictor screen only.** Passive I All qualifies for that budget if it survived development and its lower net gain limit exceeds 1/200, its upper excess severe error limit is at most 1/40, and its upper excess avoidable risk limit is at most 1/400 against every declared comparator. A miss is compatible with useful scientific evidence or a cheaper improvement in the generator. It does not disprove an entire algorithm family. The target is a possible gain of four percent of the smallest nonzero purchase increment. It does not encode a utility price for compute. A default change would need independent task families and different budgets.

### A Joint Power Ceiling for Active Access

The most informative control is Mirror. This calculation uses the distribution of ranks, without drawing any packets. On each stratum the difference of the tracking costs at −z and z is a function of the positive bin alone. At a central gate the penalty and shock contributions cancel. An edge gate can be reached only in the second stratum. For b = +1 write `u(z) = 24Q (P(−z) − P(z))` and let g mark an edge hit on the positive side. Then the paired score in units of `1/(24Q)` is

```text
u(z) + 24Q g (−2 + σ(1/8 − I)).
```

Reverse its sign for b = −1. Multiply the sum of the two paired scores by l/16 in the original units. For each positive bin, intersect its residual rank interval with each half of the rank range. These lengths are its integer weights. Include both impulse outcomes in the second stratum with weights seven and one when it hits. The first stratum has g = 0. The two rank draws and the second shock are independent. The two noise scales share those draws. The [exact calculation](mirror.py) sorts the first score and counts its mass between consecutive price cutoffs under each second score. Ties favor B in both directions. This gives the distribution of one packet's regret averaged over **both** scales and all five prices. Forecast and shift do not affect Mirror.

Let R be the average of the eight packet regrets in one block. The R values across blocks are independent and identically distributed under the stream assumption. Sum variances of the eight packet regrets divided by 64. Convolve their distributions up to the threshold `R ≤ 1/256`, discarding larger partial sums since regret is nonnegative. The resulting quantities are

| Quantity | Rounded Value |
|---|---:|
| Mean of R | 0.007487196357 |
| Variance of R | 0.00002904066040 |
| Largest packet excess over its mean, divided by eight | 0.01674173542 |
| Probability `R ≤ 1/256` | 0.3498196137 |

Every candidate's net advantage over the same Mirror decision is at most R in each block, even if that candidate knows the true optimum. A perfect decision would achieve an expected gain exceeding 1/200. The four proposed candidates cannot do so under the preceding deterministic bounds. The following argument concerns the ability to **certify** a gain at this fixed sample size.

Let n = 4096. Except on an event of probability bounded by `exp(−2 n (0.3498 − 0.30)²) < exp(−20)`, at least 30% of blocks have `R ≤ 1/256` by the bounded indicator tail bound. To see this, the log moment generating function of a centered indicator has second derivative equal to a tilted Bernoulli variance, bounded by 1/4. Integrating twice, adding across blocks and optimizing the negative exponent gives the stated inequality.

For any passing candidate, let a be its observed mean gain over Mirror. Even with zero variance the rule requires `a > d = 1/200 + 154 L_net / (3(n−1))`. Here d exceeds 0.007722. On the count event, at least 30% of gains are at most 1/256. Splitting off such a group and using just the variance between the two group means gives

```text
v ≥ n/(n−1) × (3/7) × (a − 1/256)².
```

Thus the required mean satisfies `a > d + 0.047(a − 1/256)`, hence `a > 0.00791`. This would require the observed mean of R to exceed 0.00791 as well. Write V for the variance of R, M for the largest centered packet regret divided by eight, and `ε = 0.00791 − E R`. For the sum over 8n independent centered packet contributions, the variance is nV. The one-sided Bernstein bound is

```text
Pr(mean R − E R ≥ ε) ≤ exp(−n ε² / (2(V + Mε/3))) < exp(−11).
```

For completeness, a centered summand X with `X ≤ M` satisfies `E exp(tX) ≤ exp(t² Var(X)/(2(1−tM/3)))` for `0 < tM < 3`. For negative X use the quadratic Taylor upper bound. For nonnegative X sum the exponential series with `k! ≥ 2 × 3^(k−2)` for k ≥ 2. Apply Markov's inequality to the product at `t = ε/(V+Mε/3)`.

The sum of the two error bounds is below 0.000017. Both events depend only on the common Mirror control. They bound the chance of **any** active candidate passing, without another factor for the number of candidates. Preserve all active outputs as descriptive and evaluate the value of deliberate generation separately. This limitation on the precision of the main screen gives no general ranking of generators or posterior matching.
