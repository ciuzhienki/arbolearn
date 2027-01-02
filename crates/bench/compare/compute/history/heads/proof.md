# What a Delayed Output Layer Can Preserve

## A Change of Coordinates

Let the online scores be g φ(x) + b and the saved output layer be G, B. Replacing a frozen network with the saved layer on live features changes its score vector by

```text
G (φ_now(x) − φ_old(x)).
```

For a fixed selector, the error in a discounted continuation is bounded by the absolute discount times the largest absolute entry of that vector on the legal menu. The same bound applies to a maximum. If this largest change is less than half the old score gap between the two highest scoring legal actions, a strict winner remains the winner. The winning value can still move. An unchanged online function gives no such bound.

Use one hidden unit φ(x) = max(0,x), with action values (φ(x), 1/2). Scale the input weight by 1/4 and the online output weight by four. All online scores stay fixed at every input. At x = 1 the saved network still scores (1,1/2). The old head on new features scores (1/4,1/2). With discount one and no immediate reward the old continuation is 1 for either max or Double. Sharing reduces it to 1/2 for max and 1/4 for Double. Either changes the root decision against a known payment of 3/4.

For pure positive scaling one could divide the old outgoing weights by the change in each incoming weight norm, including the hidden bias. This needs one extra norm per unit and nonzero norms. A permutation defeats it. With hidden units max(0,x) and max(0,−x) and output weights (1,−1), swapping both units and output weights preserves the online function x. Keeping the old output weights gives −x despite equal unit norms. No prevalence estimate follows from these constructed examples.

## Local Feedback Under a Fixed Copy Period

A single legal action alternates deterministically between states x = ±1 with no reward and discount 4/5. Fit both states in every update. The ReLU inputs are 1 + vx/2 and 1 − vx/2, the output weights are (a,−a), and the output bias is zero. When |v| < 2 the value is a v x. Start with a = 1 and v = v₀ close to zero. Copy every two **successful** steps. Use the mean unit Huber loss with detached labels and plain gradient descent at rate η = 3/4.

For each step let u = v₀ for a fully frozen target and u = v for a saved head on current features. The residual is ex, with e = av + 4u/5. For |e| < 1 the gradients of the two hidden biases and output bias vanish by symmetry. Independently updating every weight gives

```text
v' = v − 2ηae
a' = a − ηve/2.
```

For small v₀, a = 1 + O(v₀²) through both updates. The first step gives v₁ = −1.7v₀. With a fully frozen target the second gives v₂ = −0.5v₁ − 1.2v₀ + O(v₀³). With the live representation it gives v₂ = −1.7v₁ + O(v₀³). The resulting directional factors over the two steps are **−0.35 and +2.89**. The [tests](test_heads.py) also differentiate each parameter directly at both states with exact rational arithmetic for v₀ = ±1/1,024. The learning rate matters. Write q = 1 − 2η. The first-order factor for two frozen steps is 1.8q² − 0.8. The factor for a shared encoder is (1 − 3.6η)². At η = 1/4 the two factors are −0.35 and +0.01, so sharing contracts this direction faster. These local calculations make no claim about long-run divergence, Adam, or task frequencies.

## First Arrival of a Delayed Reward

Consider exact synchronous fitted updates on a deterministic chain, with all states and the single continuing action present in each batch. The only reward is one on the last of L transitions. Discount is one and all predictions start at zero. A fixed alternative paying 1/2 at the root makes first arrival matter. The model represents every table exactly and the features never change.

For K trained tables, each update assigns table k the Bellman image of the previous value of table k − 1, for k = 1,...,K. Table zero is held. After each multiple of T updates, simultaneously copy k + 1 to k for k = 0,...,K − 1 and retain K. Before the shift at update t, table k ≥ 1 represents the operator applied to zero

```text
min(t, k + floor((t−1)/T))
```

times. For the first window, table zero contributes depth zero. Each application adds one to its predecessor's depth. At the shift, the table in slot zero advances by one and the uppermost table is duplicated. These two recurrences prove the formula by induction. The highest table therefore reaches the root at

```text
max(L, (L−K)T + 1).
```

For L = 5, T = 14 and K = 1, 3, and 5 the arrival steps are 57, 29, and 5. At step 29 with K = 3 only one online head favors continuing. A uniformly sampled head succeeds one third of the time there. Immediate single-head updates reach the root at step 5. At equal sweeps the learner with K trained heads fits K times as many scalar labels. For K = L = 5, five immediate updates can reuse the same complete batch and reach the root in one batch of data. This uses the same number of scalar regressions per batch as K parallel heads but can require more encoder passes. With complete trajectories a five-step return can also reach the root in one update. A direct backward solution of this known chain needs only L edge evaluations. Advancing faster than a delayed single table alone gives no reason to train a larger model.

These are exact fitted iterations. A neural optimizer taking one gradient step per batch need not realize even one such iteration.

## Can All Heads Represent Their Targets?

Keep the fixed chain at discount one with L ≥ K + 1. Take the first K Bellman iterates of the continuing action, starting from zero. At distance d from the reward the value in column j is one if d ≤ j and zero otherwise. Each column alone is a single binary feature. Together the first K rows form an upper triangular matrix U with ones on and above the diagonal. The last row is zero.

Even an arbitrary nonlinear encoder with W shared coordinates followed by affine output layers produces a matrix of rank at most W **after subtracting the last row**. Subtraction removes the biases. Consequently W < K rules out exact simultaneous fitting. There is also a lower bound on the largest absolute score error ε before subtraction. Let E be the error on the first K rows after subtraction. Each entry has magnitude at most 2ε. The inverse of U subtracts adjacent rows and keeps the last row. Every absolute row sum of U⁻¹E is at most 4Kε. If this were less than one, U + E would be invertible. Indeed a vector in its null space would equal −U⁻¹E times itself and would have maximum absolute coordinate strictly smaller than itself unless it were zero. Thus **ε ≥ 1/(4K)** when W < K.

The rank obstruction need not hurt decisions. One shared feature d and the affine score j + 1 − d for head j put every continuing action on the correct side of a payment of 1/2. This decision witness compares scores on fixed targets. Its scores do not satisfy the Bellman equations. A study of many heads needs both value error and realized return.
