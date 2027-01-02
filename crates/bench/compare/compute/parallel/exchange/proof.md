# When the Order Can Change

## The Permutation

Start with the [ordered race](../race/law.md). Positive complete groups consist of a length, an action, and all its observed returns. The terminal event is a zero or an overrun. If it is a zero, keep that proposal last. Use the same independent fallback sample for any residual mass on an overrun.

Condition on the unordered collection of positive complete groups and the terminal event. Every order fits. Given an ordered list, the probability of generating it and stopping is a product of its independent group laws and a stopping probability determined by the remaining capacity. Both are invariant to permutations. For general action spaces the same argument works by permutation invariance of the product measure. Label repeated copies by occurrence before counting permutations. Fresh conditionally independent continuations within each group ensure the product has the requested mean. Sharing randomness across groups could break this symmetry.

**Ends.** Reverse the order of the positive groups. The forward and reversed scalar labels A and C have the same law. For a common target y,

```text
E[((A + C)/2 − y)²] = E[(A − y)²] − E[(A − C)²]/4.
```

The identity holds for each label coordinate and each linear functional of the label. No linear projection has greater variance after this averaging. It also holds with the prior inserted exactly on overrun. Conditional on the positive products, the label of the first success uses the products of all earlier failures. Reversing the order uses all later failures. A prefix and suffix scan suffice. The same improvement need not hold for an argmax.

**Share.** Given the group observations, draw independent success indicators of respective probabilities W. A random order picks each of the successful groups with equal probability. Return the histogram of their labels instead. If there are none, take the common terminal label. This integrates the order even though it samples successes. Its mean agrees with First. When W is binary the indicators are determined. Share then integrates all order randomness remaining in Ends. The conditional variance identity gives the stronger inequality. Fractional products can add ticket noise. In that case, integrating the order and sampling tickets need not dominate keeping an order and integrating the tickets.

These proofs concern a single finite packet. The first-length law remains intact. Sorting proposals by their returns or moving a zero to the front changes it. In the [tests](test_exchange.py), reordering two groups by their values changes the mean. Moving a zero to the front changes another example from 5/8 to 9/16. Neither operation has the required permutation law.

## Integrating Both Sources of Randomness

A single fractional product explains the extra noise in Share. Suppose one positive group proposes label two, W = 1/2, and the exact prior on overrun is 1/2. First and Ends both return 3/4 for this coordinate. Share gives either 1 or 1/2 with equal probability. Its conditional variance is 1/16.

A calculation after the original comparison removes this noise. Assign each positive group an independent uniform ordering key. Given key u for group i, the chance that any other group j succeeds before it is u Wⱼ. Integrate over u to get the label weights

```text
vᵢ = Wᵢ ∫₀¹ ∏ⱼ≠ᵢ (1 − u Wⱼ) du
D  = ∏ⱼ (1 − Wⱼ).
```

With two groups the first weight is W₁(1 − W₂/2). The weights v sum to 1 − D because the sum of their integrands is the negative derivative of the product over all groups. Give D to the same terminal label. Conditional on the unordered positive groups and that label, this is the conditional mean of First, Ends, and Share. Thus each has at least as much mean square error for any fixed target. With binary products the result is Share. The argument concerns exact arithmetic and leaves the cost of integration open.

## Verification without Sampling

Let p denote the probability of label two. In each positive group write I for the indicator of label two and set X = (I − p)W and U = 1 − W. A smaller independent packet at remaining capacity has primed quantities. For the positive prefix, define the centered forward score F, reverse score R, and residual coefficient D. They start at (0, 0, 1) on an immediate stop. Adding one positive group at the front gives

```text
F = X + U F′          R = R′ + D′ X          D = U D′.
FR = X R′ + X² D′ + U F′ R′ + UX F′ D′.
FD = XU D′ + U² F′ D′.
```

The terminal label Y is independent conditional on the schedule, with mean p. Its conditional variance is p(1−p) when sampled and zero when inserted exactly. Thus First has value p + F + D(Y−p). For Ends replace F by (F+R)/2. Each term in the recurrences factors across the initial group and the independent smaller packet for fixed first length. Weight by the length law. The [calculation](moments.py) keeps the mixed moments and tracks separately the contributions from a zero and an overrun.

To check Share, retain the probabilities of each count N of positive successes and the first two unnormalized moments of the count of label two among these successes. A failure leaves the counts unchanged. A success shifts N by one and shifts the label count by I. For N positive, divide the first moment by N and the second by N². The case N = 0 has the same terminal law as First on the event of no successes. This offline recursion takes O(B³) arithmetic for all budgets through B. Evaluating [one packet](update.py) is linear in the number of groups and generated returns.

## A Limit on Precision

For sampled terminal labels the remaining conditional variance in First and Ends is at least p(1−p) E[D²]. It is p(1−p) E[D] for Share when conditioning on the success indicators before drawing the terminal label. Even with unlimited capacity there is a positive chance that the first success has length zero. If its mass per attempt is u₀ and the total success probability per attempt is Z, this chance is u₀/Z. On every finite prefix the event of no positive success before stopping includes this event in the coupled infinite sequence. Consequently E[D] ≥ u₀/Z. For binary products E[D²] = E[D]. Otherwise E[D²] ≥ E[D]².

For binary products there is a stronger bound. If no positive group succeeds then First, Ends, Share and the integrated estimator all yield the terminal label. Write y for the target probability. This event alone contributes at least (u₀/Z) [p(1−p) + (y−p)²] to mean square error with a sampled terminal. Even using p exactly on **both** kinds of stop leaves the lower bound (u₀/Z)(y−p)². The latter convention differs from the secondary comparison, which samples a label at zero length.

On Even at λ = 2, u₀/Z = 2/(exp(0.5) + exp(1.5)) and y = 1/(1 + exp(−1)). The resulting lower bounds on root mean square error are about 0.31461 and 0.13198 respectively. Group is already below 0.10 at 32 observations. At λ = 16, u₀/Z falls to about 0.00001228. This argument alone gives little information there. All bounds concern one packet. They leave open different generation laws and multiple independent packets.
