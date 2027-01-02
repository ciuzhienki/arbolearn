# Coverage and Delay under Repeated Shuffling

All probabilities below condition on the complete frozen panel. Write sᵢ for the mean of the estimated weight of label i divided by its common bound. Let ρ be the average of these M numbers, with `ρ > 0`. Draw independent estimates even for later attempts at the same label. Draw fresh independent continuations after selection.

## Which Law Is Exact?

Every pending slot sees a uniform proposal even under a partial shuffle, before looking at other proposals in that round. Its chance of finishing with label i in round t is

```text
(1−ρ)^(t−1) sᵢ / M.
```

Thus its label has probabilities `pᵢ = sᵢ/(Mρ)` and its mean number of trials is `1/ρ`. With independent proposals the whole ordered batch has the product law for deterministic weights. The same genealogy follows across successive selections by conditioning on each new panel, provided every intervening transition and update has the same conditional law. This also requires the same selection schedule. A trigger using unknown exact weights needs separate justification.

The [shuffled variant](race.py) uses distinct proposals for the first h rounds, possibly forever. Its slots are exchangeable. A shuffle keeps each marginal exact but can change how often families disappear.

## Pair Covariance

Assume `2 ≤ N ≤ M`. Let f be any scalar function of the parent label and μ its mean under p. Define

```text
xᵢ = sᵢ (fᵢ−μ)
V = mean of xᵢ² over labels
b = mean of (1−sᵢ)(1−sⱼ) over ordered pairs i ≠ j.
```

The x values sum to zero. While two slots are pending, a shuffle gives them a uniform ordered pair of distinct labels. The expected product of centered scores contributed when both accept immediately is `−V/(M−1)`, by removing the diagonal from the product of sums. If only one accepts, the other has future mean μ. If neither accepts, both resume with fresh randomness. Other slots never change this two-slot transition. Therefore

```text
Cov(f₁, f₂) = −V (1 + b + … + b^(h−1)) / (M−1).
```

Use zero for the empty sum and `1/(1−b)` for unlimited shuffles. For positive h this reduces the variance of the sample mean whenever f varies on the positive support. Apply it to indicator functions and sum to see that pairwise collisions decrease. It does not order nonlinear policy decisions.

Both slots must use **the same function** for this sign guarantee. With functions f and g replace V by the mean product of their respective x values. It can be negative. Number three labels from one, set the acceptance rates to `(1/10, 1, 1/10)`, and take two slots. Ask whether the first label is at least two and the second is three. These increasing events have probabilities 11/12 and 1/12. The joint probability rises from 11/144 under independence to 371/4800 with one shuffle. The covariance is **positive** at 13/14400. General negative association fails.

## Seeing Any Evidence

Let a child of label i reveal evidence with probability eᵢ, independently across children conditional on their labels. Membership of a family is a special case. Let r be the single-slot chance of missing, `Σ pᵢ(1−eᵢ)`. With k pending slots, independent proposals miss everywhere with probability `rᵏ`.

Shuffle just the first round and retry independently. Given proposed label i the chance of eventual miss is `uᵢ = sᵢ(1−eᵢ) + (1−sᵢ)r`. Its uniform mean is r. The probability of missing everywhere is the mean of products of k distinct u values. This is at most `rᵏ`. To see it, fix the sum of these nonnegative numbers. Averaging any pair preserves terms involving just one of them in aggregate and increases or preserves the product for terms involving both. Repeatedly average the largest and smallest until the values converge to their mean.

For each k, going from h to `h+1` shuffles combines the h-round miss probabilities for all remaining counts with nonnegative coefficients. Each coefficient is the probability that the first round leaves that many rejections and no immediate hit. The first-round inequality therefore propagates by induction for every k. Almost sure completion gives the limit. More initial shuffles can only reduce or preserve the probability of missing everywhere **when all slots use the same mark probabilities**.

Apply this argument once per fixed family. Summing survival probabilities shows the expected number of surviving families cannot fall. A comparison of every tail probability of that count would require a separate argument.

## The Last Slot

There is an opposing consequence for any deadline of t rounds. With independent retries, a pending slot finishes within the next `t−1` rounds with probability `z = 1−(1−ρ)^(t−1)`. Given its first proposal i the chance of finishing on time becomes `sᵢ + (1−sᵢ)z`. Apply the same product inequality. The first shuffle reduces or preserves the probability of **all** slots finishing on time. As above, induct simultaneously over all remaining counts and deadlines using the probabilities of each rejection count. Additional initial shuffles cannot increase this probability.

For two slots the chance both are still pending after t rounds is `b^j (1−ρ)^(2(t−j))` with `j = min(t,h)`. Sum over `t ≥ 0` for the expected first completion. Subtract it from `2/ρ` for the expected last completion.

In the [two-label example](README.md#two-parents-and-a-rare-warning), the first shuffle finishes both slots in one round with probability 3/16. Those completed batches have exactly one B, doubling its fraction from 1/4 to 1/2. Independent races have labels independent of their own attempt counts on a fixed panel. Even then discarding unfinished batches can select easier input panels.

## Neutral Paths

With common acceptance rate s, sum the unlimited pair formula over the M parent indicators. The probability that a pair chooses the same label is `2(1−s)/[M(2−s)]`, compared with `1/M` for independent races. With constant population and independent neutral transitions at every generation, a distinct pair traced backward stays distinct at each step with probability one minus the corresponding collision probability. Raise that factor to the number of selections. Equal rates with s below one still lose ancestors over time.

## Parent Selection and Scale

The selector gives a parent draw. A normalizing constant needs a separate estimate. In the example, multiply the fraction of first-round successes after a shuffle by the final fraction of B. Both factors have correct individual means 1/2 and 1/4. Their product has mean 19/128 instead of 1/8. Conditioning on the four success patterns gives this result. A fresh independent probe at a uniformly sampled label supplies an unbiased estimate of ρ for a linear product at additional cost. It cannot supply an exact inverse weight.

## Why Two Other Laws Cannot Be Guaranteed

[Stratified and systematic selection](https://arxiv.org/pdf/cs/0507025#page=3) use one point in each equal stratum, with independent or shared offsets. Take two slots and two weights. One is 1/2, the other is an unknown coin probability p. The second label has target fraction `q = p/(p + 1/2)`. In both schemes its chance of two children is `max(0, 2q−1)`.

This event is impossible at `p = 1/4` and occurs with probability 1/5 at `p = 3/4`. Any almost surely terminating simulator using just independent p coins and auxiliary randomness would need a finite successful transcript of positive probability at the latter parameter. That same transcript has positive probability at the former. This [coin simulation obstruction](https://arxiv.org/pdf/math/0309222#page=1) applies even with unlimited retries. Exact known weights remove it.

Even the independent target q cannot be guaranteed with a fixed finite coin budget for every p. Padding to that budget makes every event probability a polynomial in p. This q is a rational function with a pole. A hard limit therefore needs a failure outcome, additional information, or an explicit approximation.
