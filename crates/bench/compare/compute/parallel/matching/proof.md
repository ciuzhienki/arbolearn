# Can Two Actions Share Distinct Outcomes?

**Question.** A planner can sample a costly continuation once and score the first transition under either action. Can it reduce the upward bias of a recursive value by forgetting which action produced each sample? The two actions can lead to continuous states that never coincide. The price of sharing is access to the sampling densities and a restriction on how the planner grows its tree.

## Scope and Assumptions

The numerical examples use finite probability spaces. Check them independently without fitting a parameter. Use exact fractions and bound each square root between consecutive multiples of 2⁻³². Stop after these examples. There is no empirical claim, blind sample, or change of defaults.

- Use a finite tree with two actions at each decision. Independently draw m outcomes per action under the model. Each outcome must give enough public information to generate a fresh continuation by the same rule under either source. Fix the budgets, action support, prior, value scale, and nonnegative discounts before seeing the draws. Allow the fixed choices below a node to depend on its public state.
- **Direct** keeps the sources. **Pair** forgets the sources within each pair of draws of the same index. **All** forgets the sources across all 2m draws at the node. Compute the expected contribution of each record under the remaining evidence before improving the policy. Check All against independent enumeration of every assignment of records to slots. Include repeated records, structural zeros, signed payoffs, and invalid inputs.
- Try to refute the order of the expected values, from the exact model through All and Pair to Direct. Test hard maximization and the raw expectation under the policy that pays a fixed reverse KL penalty. Check a fixed policy separately. A smaller upward bias may still make the wrong action more likely.
- Let actions A and B produce a unit reward with probabilities 3/5 and 2/5. A incurs a fixed cost. Choose B on ties. At m = 2 and cost 17/100 expect All to beat Direct and Pair in probability of a correct choice. At m = 1 and cost 3/10 expect All to lose to Direct. Include unnormalized and row-normalized balance weights and the known midpoint 1/2 as a control. The last control should recover the true difference exactly. Compare common uniform draws across actions separately. Using those draws in the independence formula should bias the answer.
- For a second decision let the root produce a public bit with those same probabilities, no cost or reward, and one draw per action. At bit one use the first case with m = 2. At bit zero exchange the two success probabilities while keeping the cost on A. Use independent draws at both children, unit discounts, and equal priors. Check the value order for a hard maximum and for penalty 1/2 at both decisions. Count all 1,024 ordered trees with their model probabilities. No method may inspect the hidden sources that it claims to forget.
- Stop at the mathematical result even if All wins both comparisons on value. For a future planner, require a gain in executed return or decision cost against the strongest affordable method, including a fixed control with the same density access. Check a wrong density, rare failures, and nearly disjoint supports before making a recommendation.

## What the Planner Knows

Consider one public state s. Draw m independent records from each action using the planning model. Let `Kₐ(z)` be the model mass or density of a record z relative to a common measure. At a minimum a record determines a sufficient public child state. Any remaining randomness in reward or discount must also enter the record with its correct joint law. The return if action a produced record k is

```text
Gₐₖ = rₐ(zₖ) + dₐ(zₖ) Vₖ,    dₐ(zₖ) ≥ 0.
```

The action can have a known cost or change the discount. Define its reward and discount only where its density is positive. An impossible source contributes zero. Use a zero placeholder for its return in the reference. For every possible source of a record the child state and the conditional law of the entire subtree below it must agree. Given the records, draw those subtrees independently with fresh randomness. A state can be a public belief if it has this property. A recurrent memory that carries the source label must also be in the state. If retaining it identifies the action, sharing yields no gain. A continuous outcome need not coincide with any other.

Allow bounded rewards, discounts, and terminal values, a fixed finite horizon, and a bounded positive integer quota m at every internal node. Fix the terminal function under the model. Time and public state determine each node's quota, prior, and update. Treat a variable duration or early end as part of the outcome. The model must support scoring both sources without consulting the environment that will judge decisions. An implicit simulator that only generates samples does not supply those scores.

## Conditional Action Values

Tag the records at each node independently with continuous random marks. Use these marks for indexing after erasing labels. Each child remains attached to its record. All retains an unordered collection with the marks. Pair also retains the partition into pairs formed before seeing the outcomes. Direct retains the full assignment. Forget original array order, random stream identifiers, and any other clue to the erased labels. The events visible to these three methods form nested information sets.

For All let S contain the m indices from A. Each S represents the same number `(m!)²` of ordered assignments. Conditional on the unordered data, its probability is proportional to

```text
L(S) = ∏ₖ∈S K_A(zₖ)  ∏ₖ∉S K_B(zₖ).
```

Indeed, the full generation density factors into a local assignment likelihood at each node, the common tag densities, and terms independent of the assignments. After the tags fix records and subtrees, changing a local assignment cannot change any factor below that node. Each node's allowed assignments depend only on its own retained labels. Thus the conditional distribution factors over nodes, including when both a parent and its children forget labels. This argument applies to densities almost everywhere and to repeated discrete outcomes with the tags kept. For Pair restrict S to one element from each pair. On a pair u, v the probability of assigning u to A is

```text
K_A(u) K_B(v) / [K_A(u) K_B(v) + K_A(v) K_B(u)].
```

Let `Iₐₖ` indicate the actual source and `wₐₖ = E[Iₐₖ | retained evidence]`. Each column sums to one and each action's row sums to m. Compute `Qₐ = Σₖ wₐₖ Gₐₖ / m`. Each G uses the recursively computed value for the same evidence rule. This is a conditional average of the assignment at this node. In general the nonlinear value computed from Q differs from an average over the policies of the original trees.

All and Pair agree locally with one draw per action. If the two densities agree everywhere, both rules give every record weight 1/2 for each action. Equal return functions then force a tie. Disjoint supports identify every source. In artificial inputs the full counts can be feasible even when a specified pair is impossible. With four records possible only under A, B, A, B respectively, the reference pairs the first with the third and the second with the fourth. Both pairs violate the one per action constraint.

### Count Recursion

The coefficient of `tᵐ` in `∏ₖ (K_B(zₖ) + t K_A(zₖ))` is the normalizer. Carry the total likelihood C and two likelihood weighted sums X and Y indexed by the count j assigned to A. Initialize `C[0] = 1` and all other entries to zero. For a record with likelihoods a, b and possible returns u, v use

```text
C′[j] = b C[j] + a C[j−1]
X′[j] = b X[j] + a (X[j−1] + u C[j−1])
Y′[j] = b (Y[j] + v C[j]) + a Y[j−1].
```

Index −1 contributes zero. The two terms correspond to assigning the new record to B or A. Descend through the counts so the old entries remain available. Return `(X[m], Y[m]) / (m C[m])`. The [reference](theory.py) rejects a zero normalizer and checks this calculation against a separate factorial enumeration. Each step uses only addition and multiplication before the final division. All costs `O(m²)` arithmetic and `O(m)` auxiliary scalar storage per node. Pair costs `O(m)` arithmetic. These counts exclude the bit lengths of the reference fractions and the storage of the sampled tree.

## Bounds on Recursive Values

At a node let the update R be a fixed convex function of action values, increasing weakly in each coordinate. This includes a maximum, a fixed policy expectation, and the following raw value at positive fixed prior p and penalty λ. If π maximizes `π·Q − λ KL(p || π)`, the [variational formula](../duality/reference.md) gives

```text
R(Q) = π·Q = max_μ [μ·Q − λ(1 − (Σₐ √(pₐ μₐ))²)].
```

The maximum of these affine functions with nonnegative slopes has both properties. The propagated value excludes the penalty. A fixed convex combination of R and a state prediction also has both properties if applied in every comparison, including the exact one.

To verify the formula, normalize `πₐ = λpₐ/(ν − Qₐ)` with ν above the largest score. Then `π·Q = ν − λ`. For every probability vector μ the Cauchy inequality gives

```text
(Σₐ √(pₐ μₐ))² ≤ (Σₐ pₐ/(ν − Qₐ)) (Σₐ μₐ(ν − Qₐ)) = (ν − μ·Q)/λ.
```

Equality holds for μ proportional to `π²/p`. These maximizing weights generally differ from the executed policy π. The proof allows any fixed positive prior. The binary numerical checks use equal priors.

Write V★ for the recursion with exact integration under the planning model, the same terminal function, and the same updates. For any given starting state,

```text
V★ ≤ E[V_All] ≤ E[V_Pair] ≤ E[V_Direct].
```

**Lower bound.** Given the retained evidence, the computed child returns are measurable. Replacing each w by I inside the unconditional expectation therefore preserves the mean of Q. Under the actual assignment, each child has the prescribed model law. By induction its expected estimate is at least its exact value. Nonnegative discounts give `E[Q] ≥ Q★` coordinate by coordinate. Jensen's inequality and monotonicity give `E[R(Q)] ≥ R(E[Q]) ≥ R(Q★)`. At the leaves equality starts the induction.

**Upper comparisons.** Take neighboring methods with coarser evidence C and finer evidence F. We show `V_C ≤ E[V_F | C]`. Assume this holds at every child. Conditional on C the local assignment and the additional child labels revealed by F are independent by the factorization above. Other coarse records add no information about a child's assignment given its own coarse subtree. Thus for every action and record,

```text
E[w_F G_F | C] = E[I G_F | C]
               = w_C E[G_F | C]
               ≥ w_C G_C.
```

The first equality uses that `G_F` is known under F. The inequality uses the child induction and a nonnegative discount. Sum, divide by m, apply monotonicity, and use conditional Jensen to finish the induction. For fixed linear policies every step is equality. A fixed linear contrast of root scores then loses exactly the expected conditional variance when passing to the coarser evidence.

The conditional bound orders expectations of every increasing convex function of the values by another application of Jensen's inequality. A strict local Jensen gap requires variation across a region where R is nonlinear. For a maximum, changing scores while keeping a common maximizing action gives equality in that step. Strict differences can also come from a child if the update transmits them.

**Limits.** The inequality bounds upward bias. It gives no general ordering of variance, mean squared error, policy returns, or optimal action hits. Give both actions independent binary rewards with success probability 0.9 and one draw each. Direct takes the maximum, with mean 0.99, variance 0.0099, and mean squared error 0.018 around the exact value 0.9. All and Pair take the sample average. Their bias vanishes but their mean squared error rises to 0.045. A fixed parent policy with zero reward and discount −1 reverses the child bound, giving Direct expectation −0.99 below the exact −0.9.

The raw value with forward KL penalty one, equal priors, and scores (x, 0) is `x/(1 + exp(−x))`. It falls as x rises from −2 to −1 and has a negative second derivative at four. Both monotonicity and convexity can fail. A penalty or scale chosen from the same score row also needs a separate proof. Shared random numbers, copying a child, adaptive pruning, or changing a quota in response to its own draws can alter the assignment law. A graph with reused draws requires conditioning on its actual dependence structure.

## Decision Reversals at One Step

Let h be the binary payoff before cost. Use the balance weight `bₐₖ = Kₐ(zₖ)/(K_A(zₖ)+K_B(zₖ))`. The unnormalized estimate with a known constant c is `c + Σₖ bₐₖ(hₖ−c)/m`. Balance uses zero and Midpoint uses 1/2. Row uses zero and divides by `Σₖ bₐₖ` instead of m. Always deduct the known cost after estimating the success probability. Common uses the same independent uniform number for the two thresholds at each index and keeps the actual assignments.

The table gives exact probabilities of choosing the better action. The true margins have opposite signs. The first is 3/100 and the second is −1/10. Multiply the error probability by the absolute margin for expected regret.

| Method | Two Draws per Action, Cost 0.17 | One Draw per Action, Cost 0.30 |
|---|---:|---:|
| Direct | 0.4752 | 0.64 |
| Pair | 0.7696 | 0.48 |
| All | 0.8848 | 0.48 |
| Balance | 0.6928 | 0.76 |
| Row | 0.3856 | 1 |
| Midpoint | 1 | 1 |
| Common | 0.36 | 0.80 |

**Two draws.** With k successes in four rolls, the conditional weight for j successes assigned to A is proportional to `choose(k,j) choose(4−k,2−j) (9/4)ʲ`. The estimated advantage before cost averages `(2j−k)/2`. It is zero at k = 0 or 4, 5/26 at k = 1 or 3, and 65/241 at k = 2. Thus All chooses correctly unless every roll agrees, with probability of error `2(6/25)²`. Pair errs when both pairs separately agree, with probability `(12/25)²`. Row yields only 5/33 at k = 1 or 3, so it needs exactly two successes.

**One draw.** The mixed outcomes have probability 13/25. Given that event A gets the success with probability 9/13, hence an advantage of 5/13. It exceeds the cost even though the true advantage is 1/5. For the raw samples Direct makes that mistake only in the original success and failure order, with probability 9/25. The expected regrets are 0.052 and 0.036 respectively.

**A stronger control.** In both cases `(b_A−b_B)(h−1/2) = 1/10` on every record. Midpoint obtains the advantage 1/5 exactly. The result is a consequence of symmetry and the known reward range. Even the exact probabilities are easy to integrate in this toy model. These tests do not establish a practical advantage over a model that can enumerate outcomes or use a strong control variate.

Balance and Midpoint take linear time. With a fixed center, summing expectations under the two sources cancels the mixture denominator and recovers each action's mean payoff at this step. Choosing the center on the same records or normalizing by a random mass can introduce bias. For example, at m = 1 the sample mean center gives a difference of 1/5 only on mixed pairs and zero otherwise. Its expectation falls to 13/125. Even without centering, Balance has lower variance than All for the estimated difference at m = 1 (0.0192 versus 0.0369) and higher variance at m = 2 (0.0096 versus 0.0065).

**Dependence.** With Common the probability of a mixed pair falls to 1/5 and the only possible order gives A the success. Applying the independent formula would estimate a mean difference of `(1/5)(5/13) = 1/13`. At m = 2 the incorrect All formula gives mean difference 497/3133 and correct choice probability 17/25 at cost 0.17. The target difference remains 1/5. A deterministic partition of the interval of random inputs also changes the sampling law. Different strata would have to enter the likelihood.

## Two Levels of Improvement

Each ordered sample tree costs two transitions at the root and eight terminal draws. The same samples support all estimates. The public bit determines the next pair of kernels. For hard maximization the two exact child values at zero and one are 0.6 and 0.43, so the root chooses B at value 0.532. For equal priors and scores x, y the [binary reverse KL rule](../duality/reference.md) has raw value

```text
(x + y + √(λ² + (x−y)²) − λ) / 2.
```

The [tests](test_theory.py) form lower and upper bounds at the children. They apply the monotone update twice at the root, once with all lower endpoints and once with all upper endpoints, then sum using exact probabilities. The displayed digits truncate the resulting expectations. The fixed policy gives each action equal probability. The final three columns add controls after review. Each uses the same rule at both levels, with the child's known cost deducted after estimating success.

| Update | Exact | All | Pair | Direct | Midpoint | Balance | Row |
|---|---:|---:|---:|---:|---:|---:|---:|
| Maximum | 0.53200000 | 0.55614893 | 0.56554279 | 0.80486640 | 0.54646973 | 0.59720981 | 0.52172000 |
| Reverse KL | 0.44580134 | 0.45283681 | 0.45721130 | 0.57956721 | 0.44827857 | 0.45937615 | 0.44151660 |
| Fixed policy | 0.41500000 | 0.41500000 | 0.41500000 | 0.41500000 | 0.41500000 | 0.41500000 | 0.41500000 |

Midpoint gives a smaller upward bias than All for both nonlinear updates. It uses center 1/2 even at the root. With k child successes, its hard maximum is `k/4 − 0.07` at bit one and `k/4 + 0.10` at bit zero. These child values have the correct means. The remaining upward bias comes from maximizing noisy root scores. Row falls below the exact value in both cases. The order proved above only compares the three assignment rules.

All and Pair differ here entirely because of the children. The root has m = 1. A separate check fixes a tagged tree with two draws per action at each of three decisions. Bit zero ends the tree with child value zero. For child value v the root returns are `1/8 + v/2` for A and v for B. The check reveals the root partition first, then both child partitions, then all sources. It tests the conditional inequalities separately for the three root partitions and the 27 joint partitions. Revealing the root partition alone strictly increases the conditional mean in this example.

Run `python3 -BS crates/bench/compare/compute/parallel/matching/test_theory.py` from the repository root with Python 3.11 or later. The checks need only the standard library. The table concerns estimates at the root. Evaluating the policy in a fresh episode would measure a different quantity.

## Costs and Numerical Checks for a Later Trial

A plausible use is two public decisions separated by a long rollout under a fixed controller. An expensive terminal predictor can be shared even when the first transition has a continuous density. Use a planning model that already produces both conditional distributions cheaply. If the model is wrong, the theorem still concerns its own samples and value. Scoring a different sampler can violate the bound. For example, draw one binary outcome per action at probabilities 0.6 and 0.4 with zero cost. Scoring the two densities as equal gives All an expected maximum of 0.5 below the exact 0.6.

To obtain continuous outcomes in the example, add a fresh independent uniform draw on [0, 1) to every bit and use the integer part as before. Almost surely no two records coincide. All likelihoods and calculations remain the same. Overlap still matters. For two uniform densities on unit intervals with overlap length ε, alternative source assignments require at least one draw from each action in the overlap. This has probability `[1 − (1 − ε)ᵐ]² ≤ m² ε²`. Outside that event All reproduces Direct at this node for identical child estimates, while paying for both densities and the count recursion.

- Charge 2m generated records and suffixes, 2m scores under the generating action and 2m under the other action, both possible local rewards and discounts, the count calculation, and storage. A model may already return the generating scores. Count any extra passes and synchronization. No gradient or new training is required. Full branching at every decision still costs exponentially many records with depth. For larger action sets, disjoint action pairs chosen before sampling retain the identity of each record's pair. They preserve more information than conditioning jointly on the full counts alone, so the bound on upward bias is weaker.
- Use log densities for a floating point implementation. At each count keep a log mass and two conditional sums. Combine the two predecessor log masses including the new log densities with `logaddexp`. Average the two updated sums with their normalized probabilities. Skip unreachable counts. An impossible final count or a nonfinite log normalizer calls for diagnosis. Track support zeros separately from rounding to zero. Direct products can underflow even when both assignments matter.
- Compare small blocks against the permutation oracle. Test invariance to record order within a retained group, scaling the two likelihoods of any record by the same positive factor, and shifting one action's returns by a constant. Check both row and column totals, dispersion of assignment probabilities, and sensitivity near a decision tie. These weights describe dependence between slots. Treating them as independent samples would understate some errors.
- If gradients are later needed, at fixed densities and outcomes the derivative of an action estimate with respect to its return k is `wₐₖ/m`. The derivative of the raw value with respect to Q is [proportional to π²/p](../duality/reference.md). A parameter that also changes the sampling law or the assignment probabilities needs additional terms.

## Relation to Prior Work

[Conditional Monte Carlo](https://arxiv.org/abs/1210.5277) and [particle filtering with analytic integration](https://arxiv.org/abs/1301.3853) supply the variance argument. Here the integrated variable is the source assignment. [Infinite swapping with independent samples](https://arxiv.org/pdf/1811.01406#page=3) uses likelihoods of permutations. The quota calculation is conditional Bernoulli inference, as in [Chen and Liu, equation 9](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A7n44.pdf#page=4). [Cardinality models](https://proceedings.mlr.press/r10/tarlow12a.html) allow faster convolution algorithms for large counts. We claim no new general sampling or counting algorithm.

[Stochastic meshes](https://www.columbia.edu/~mnb2/broadie/Assets/mesh_working_paper.pdf) also reuse continuation values through transition densities. The [balance heuristic](https://graphics.stanford.edu/courses/cs348b-03/papers/veach-chapter9.pdf#page=9) and [mixture control variates](https://arxiv.org/abs/1411.3954) motivate the strong controls. The [earlier pooling argument](../relink/identity.md) uses uniform permutations when paths meet at the same public key. Here the outcome states can differ and the assignment law generally depends on both action densities.

[PaRIS](https://arxiv.org/abs/1412.7550) and [backward smoothing](https://arxiv.org/abs/2207.00976) use backward kernels for hidden state inference. Those kernels can draw replacement ancestors, as in the [particle smoother implementation](https://github.com/nchopin/particles/blob/master/particles/smoothing.py#L338-L350). The fixed counts here couple the assignments across all records. [Twisted policy improvement](https://proceedings.mlr.press/v267/de-vries25a.html) and [twice sequential Monte Carlo](https://proceedings.mlr.press/v306/oren26a.html) also change how a planner generates samples. We keep the generator fixed. The question here is how conditioning on the counts interacts with [recursive posterior improvement](https://proceedings.mlr.press/v306/howard26a.html). The ordering uses a fixed penalty and a model with explicit random outcomes. It does not apply automatically to those algorithms.
