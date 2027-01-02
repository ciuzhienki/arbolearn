# Which Parts of Search Respect a Change of Baseline?

The [potential transformation](../../../../../../docs/design/equivalence.md#change-the-baseline) preserves a trajectory's return up to an offset. A planner also chooses trajectories. To preserve decisions under the same draws, we need the selection probabilities and all history updates to agree under the transformation.

## Paths and Boundaries

Fix a scalar reward perspective, a prior and action menu at each state, the transition model, and all random draws. Use exact arithmetic. The potential `Φ` must be fixed for each state or consistently labeled history. Write `d` for the edge discount including any time preference. Let `D(t)` multiply all discounts strictly before step t, with `D(0) = 1`. For an edge from s to x set

```text
r′ = r + d Φ(x) − Φ(s)
V′(x) = V(x) − Φ(x)
q′(s,a) = r′ + d V′(x) = q(s,a) − Φ(s)
```

The intermediate terms cancel after multiplying each edge by its incoming `D(t)`. A prefix of length t followed by the adjusted prediction has return `G′(t) = G(t) − Φ(start)`. This holds separately at each length. Copying a parent requires its actual reward prefix and cumulative discount. A surviving label alone does not identify those quantities.

- On a true end, set terminal potential to zero. If the last discount is zero the continuation term vanishes anyway. Preserve the terminal payoff.
- A continuing path stopped by a time limit needs the final observation and an adjusted prediction. Omitting this adjustment leaves an extra `D(t) Φ(end)`. With zero immediate rewards, discount 1/2, predictions 1 and 0, and end potentials 0 and 2, this error reverses the preferred action.
- An infinite continuation needs a boundary condition. Bounded potentials and `D(t)` tending to zero suffice.

The critic can be inaccurate. Keep its error fixed across representations. An extra prediction error `ε(x)` in the second representation leaves `D(t) ε(end)` in the prefix comparison. Retraining, clipping, and independently redrawing the critic require separate analysis.

## Particle Monte Carlo Tree Search

Consider [version 4 of the particle search paper](https://arxiv.org/pdf/2605.08982v4#page=5) and the [deterministic reference](../paths/pmcts.py). Induct on batches. Start with the same root and a shifted prediction. Assume identical action histories, weights, and node masses, with the value at each node shifted by its own potential.

1. **Complete action values.** Each visited action has `q′ = q − Φ(s)` by the edge identity. With no visits the default is the shifted prediction. Otherwise [Equation 46](https://arxiv.org/pdf/2605.08982v4#page=29) mixes one vote from that prediction with a prior average of visited action values weighted by total child mass. Both terms move by the same offset. Each unseen action therefore moves by it too.
2. **Select from a frozen tree.** The inverse temperature depends only on child masses. Adding one constant to every action score cancels in the normalized policy. The tempered proposal and every factor in the product of likelihood ratios agree. With the same draws the same paths reach the same frontier.
3. **Expand and correct.** Every new prediction shifts at its own successor. Reapply the first two arguments at each expanded parent before any history update. The replacement last numerator in Equation 10 agrees. A known terminal gets no replacement.
4. **Merge and update.** Identical path classes keep the same total weights. Normalizing within each node preserves the effective size. Every return contributing to that node has its own starting offset, common within the node. The weighted mean and its convex update with the old estimate keep that offset. Simple particle search uses the draw count and satisfies the same induction.

The final policy, its restriction to visited actions, and the chosen action agree. Add the root potential back to recover the reported value. The argument requires fixed ties and support. An absolute threshold on value, a scale computed across unrelated states, or a representation-dependent stopping rule can break it.

## When Ancestors Compete Across States

Write `p` for the prior and `q` for an observed action value. With a prior proposal and fixed β, the [normalized increment](https://raw.githubusercontent.com/mlresearch/v306/main/assets/oren26a/oren26a.pdf#page=4) is

```text
β q(s,a) − log Z(s),    Z(s) = Σ_b p(b|s) exp(β q(s,b)).
```

The change to `log Z` is exactly `−β Φ(s)`, so every increment agrees. The same argument holds for a fixed alternative proposal if we include the common log prior to proposal ratio and the proposal covers the target.

The raw increment `β q` changes by `−β Φ(s)`. Two parents at different states can therefore change relative weight. The centered increment `β (q − V(s))` is invariant because both terms shift together. This also follows by setting the potential to the critic itself. The transformed reward is the temporal difference error and the new critic is zero.

For either invariant rule, unchanged weights imply identical parent draws. The prefix identity preserves the running averages up to the starting offset even when a family dies and its estimate stops changing. The inner improved value shifts by the potential at the inner root. The outer reward cancels that shift. Halving and the final policy see one common root offset. This reasoning uses [the reference's update order](../twice/README.md) and applies to the centered rule with its own target.

## What One Score Cannot Recover

Among increments `F(q,v)` using only the selected value and current critic, require identical increments after every common shift. Then `F(q,v) = F(q−v,0)`. Also require within-state log odds `F(q,v) − F(z,v) = β(q−z)` for every pair. These two requirements force `F(q,v) = β(q−v) + F(0,0)`. This narrow result allows neither a state feature nor a separate estimate of the normalizer.

Centering leaves a difference of `log Z(s) − β V(s)` from the normalized rule. Exact equality requires the corresponding soft value. A common accumulated difference also cancels within a normalization group. In general no single observed score and ordinary critic suffice. With equal priors, a selected score of zero, and critic zero, a sibling with exponential weight 1 or 3 gives a normalized ratio of 1 or 1/2. Centering gives 1 in both cases.

These identities concern the given scores. A random estimate of `Z` can introduce other biases. The [finite checks](README.md) use deterministic transitions, distinct action histories, and finite precision. The representation tests cannot establish numerical agreement for arbitrary scales.
