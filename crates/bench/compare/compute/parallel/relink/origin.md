# Changing the Reward Zero Can Reverse a Decision

This **post hoc** check uses the [original grid](protocol.md) and its exact finite law. We subtract 1/2 from each recorded final payoff. We still measure fresh deployment success on the original zero and one scale. The true root difference Δ stays fixed. The [decision to defer uniform Pool](README.md) stands.

## How Much Better Than Guessing?

The six reliable cue environments have equal weight. A constant zero label has mean squared error (MSE) `E[Δ²]`. Its fair tie gives the same regret `E[|Δ|]/2` as a random choice, with no simulator calls. The other rows each use 66 calls. Absolute bias averages the magnitude of the bias in each environment. Reversals count only strict preferences that switch direction on the very same batch.

| Rule | Absolute Bias | MSE | Regret | Centered MSE | Centered Regret | Reversals |
|---|---|---|---|---|---|---|
| Zero | 0.04522379 | 0.002968472576 | 0.02261189 | 0.002968472576 | 0.02261189 | 0 |
| Uniform Pool | 0 | 1053.9313 | 0.02207986 | 405.0413 | 0.02175531 | 3.74% |
| Direct Pool | 0 | 0.297311 | 0.02112766 | 0.297311 | 0.02112766 | 0 |
| Direct Table | 0.04522154 | 0.002968400512 | 0.02122970 | 0.002968189361 | 0.02072361 | 2.70% |

Uniform Pool reduced regret from guessing by 2.35%. Direct Pool reduced it by 6.56%. The candidate captured about 36% of that improvement. Among the independent rules unbiased **in each environment**, direct Pool and direct Present tie for best MSE. Uniform Pool still misses both [thresholds](protocol.md#outcomes-and-decision) against direct Pool. Common needs shared simulator inputs and stays outside this comparison.

Direct Table beat zero on MSE by only 0.000000072064. Biases of opposite signs cancel in the [signed averages](../../../../measurements/samples.md) (`summary.tsv`). Before a meeting Table sees just one action at each key and repeatedly multiplies by its target probability. Centering changes the assumed payoff of an absent action from zero to 1/2 on the original scale. This changes even the ranking by regret between direct Table and direct Pool.

## A Two-Step Reversal

Both cues are zero. At each step slot zero proposes one and slot one proposes zero. The target favors zero with probability 3/4. Proposals are uniform. Both modes become one after the first step and stay there. The hidden types are one and zero respectively, so the final payoffs are one and zero. This event has positive probability.

The first step gives Pool weights 1/2 and 3/2. At the shared key, the weighted mean of the two outcomes is 1/4. Centering changes it to −1/4. Multiplying by the initial weight difference gives the same switch from +1/4 to −1/4 in the estimated root difference. Table has first weights 1/4 and 3/4, so its difference switches from +1/8 to −1/8.

## Why the Adverse Cue Can Mirror the Reliable Cue

Flip each type Z to 1−Z, its prevalence θ to 1−θ, and accuracy a to 1−a. Keep the public paths fixed. Their law is unchanged, each reward R becomes 1−R and Δ changes sign. The centered labels then negate exactly. Selection probabilities complement each other under fair ties. Ties, MSE, and regret agree. Absolute success need not agree. The two channels thus test the same centered mechanism under a relabeling.

For example, original direct Table regret was 0.021230 and 0.020586 on the two channels. Centering gives 0.020724 on both. Original uniform Pool MSE was 1053.93 and 589.41. Centering gives 405.04 on both. A strict reversal compares centered and original labels, so its frequency can still differ by channel.

Write D and D′ for the original labels in a reflected pair. By linearity their sum M equals the estimated difference with constant payoff one. The centered label is `(D − D′)/2`. Its bias is half the bias difference. Its MSE equals the average original MSE across the pair minus `E[M²]/4`. The [calculation](origin.py) uses the original second moment recursion with both terminal outcomes set to one for this last term.

For choices it separately counts histories. The excess of cue follows in slot one before the **first** meeting fixes the incoming sign. After sharing, the excess starting at the **last** meeting fixes the relative sizes of the final coefficients. This second count matters when the two centered rewards have opposite signs. It recovers all 270 independent cases' original choices and ties. The 18 Common cases keep their original decisions because both slots have unit mass. The centered reflection holds across all 288 cases.

## Interpretation and Checks

- The output's `missing` averages unobserved target mass over time and public keys weighted by visits. With follow probability q the expectation is `3/4 − q/2` for one draw. Two independent draws at one key reduce it by `q(1 − q)`. Reliable environments average 44.07% missing with uniform proposals and 32.99% with direct proposals. Common repeats the same draw. Zero makes no draws.
- With one path per root, Single and Present estimate the proposal policy difference. Single reads the outcomes. Present gives zero difference at a meeting and otherwise agrees with Single. Its difference equals Pool with target set to the proposal. Only direct sampling guarantees the intended target here.
- In the [permutation proof](identity.md), condition on the tagged tables and every other layer's matching when averaging one layer. Each layer pairs records uniformly and independently, which justifies the replacement. For the constant chain, dividing by likelihood mass alone preserves the initial discounts and gap 1/2. Dividing by discounted mass erases the gap. The reference normalization requires unit discounts.
- The reference checks repeated probability entries for agreement. The [extra tests](test_origin.py) show how to reject impossible totals across distinct observed actions. Partial records cannot certify support for unseen actions. The screen supplies complete binary probabilities.

Run from the repository root with Python 3.11 or newer. The script prints the sensitivity results without changing any registered output.

```sh
d=crates/bench/compare/compute/parallel/relink
python3 -BS "$d/test_origin.py"
python3 -BS "$d/origin.py"
```
