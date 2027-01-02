# What Can Learning Hidden Frequencies Buy?

**Keep the defaults.** On a published airline example, even exact customer shares can add only 0.118% to the revenue of a planner that starts with equal shares. Five observations lowered expected revenue for all five estimators below. Inventory leaves more room, but sales, rewards, and demand can reveal different information.

We chose these calculations after seeing the [online control results](../eligibility/README.md) and exploring the observations behind them. These are mathematical examples with known laws. They provide no independent test of a learning rule. The [summary](../../../../measurements/samples.md) (`returns.tsv`) requires no training histories.

## Limits on Sharing Observations

Suppose each step brings an independent draw from the same three types. Choose a signal before the draw. A tells us whether type one occurred. B tells us whether type three occurred. The two hit probabilities together determine the frequency of type two by subtraction.

- With A alone, distributions (0.20, 0.30, 0.50) and (0.20, 0.05, 0.75) look identical. At deployment choose a payment of 0.25 or one unit only for type two. Taking the second option with probability x gives regrets 0.05(1 − x) and 0.20x. Even the best random choice, x = 0.2, loses 0.04 in the worse case.
- Observe A first. After a hit switch to B, otherwise repeat A. The expected fraction of A observations that hit is 0.20 + 0.80 × 0.20 / 2 = 0.28. Each decision precedes the next draw, yet the number of A observations depends on earlier results.

For a known deterministic observation map, one signal can recover another on every draw exactly when each set of types producing the same source signal gives a single target signal. Check this before sampling. Keeping just the outcomes that happen to reveal a type can favor that type. The [feedback graph formulation](https://proceedings.neurips.cc/paper/2020/file/c41dd99a69df04044aa4e33ece9c9249-Paper.pdf) allows related observations from one transition. Learning a shared disturbance law also needs [structure connecting states and actions](https://arxiv.org/abs/2409.14557).

## Inventory with Censored Demand

Use the public [Inventory equations](../eligibility/law.py). Start with six units. Stock after ordering, u, cannot exceed 12. The order a cannot exceed four. Demand D takes values zero through four with probabilities (2, 5, 7, 4, 2) / 20. Sales are y = min(u, D). The next stock is u − y. Only the evaluator and the optimal reference use these probabilities.

The original reward reveals D even when demand exceeds stock. To hide demand, expose only sales and the following payoff.

```text
1.30 y − 0.55 a − 0.15 (u − y) − 0.20 × indicator(a > 0)
```

The original reward subtracts another 0.30 D. With constant discount 0.99, no terminal date, and independent demand, the change adds 0.30 × 1.95 / 0.01 = 58.5 to every fixed policy's expected return. This preserves their ordering. It can change what a learner observes. Action-dependent demand or termination can invalidate the argument.

Sales at u determine sales at any lower stock. At u ≥ 4 the whole draw is known. The uniform demand planner earns **46.384525** under the original law. The optimum is **48.940220**, leaving at most **2.555695** per deployment. With unrestricted access to enough complete draws the population distribution is already identifiable. The bound does not predict how quickly a particular collection policy learns it.

## A Network of Three Flights

We use Figure 1 and Table 1 of [On the Choice-Based Linear Programming Model for Network Revenue Management (2008)](https://business.columbia.edu/sites/default/files-efs/pubfiles/3883/vanryzin_choice.pdf#page=4). This is a published business model. We have no airline transaction data. Our observation design and estimators are separate from the paper.

Start with 10, five, and five seats on legs AB, AC, and BC. In each of 30 periods the seller chooses a feasible subset of six fares before one potential customer arrives. A sale uses one seat on each leg of its route. Three customer groups choose from disjoint product pairs. The planner knows the routes, fares, and conditional preference weights, including a positive weight for buying nothing. The unknown quantities are the group shares. These assumptions require more information than the identities of possible outcomes alone.

Within each group divide each offered product's weight by the total offered weight plus the outside weight. A purchase identifies the group. A missed sale leaves it hidden. We solve by backward induction over 396 capacity states. For each group maximize expected fare less the opportunity cost of the seats. Disjoint pairs allow three independent comparisons of four offers each. Break ties within 1e−9 in the order neither, first, second, both. Use the conditional maximizer even for zero estimated share. Evaluate the resulting policy with true shares (0.2, 0.3, 0.5).

Known shares give **10,810.449497** against **10,797.692721** for equal shares. The difference, **12.756776**, bounds the expected gain of any learner with the same deployment information. When all fares are available, the sale probabilities conditional on group are q = (13/15, 3/4, 3/5). In the population, group shares among sales are proportional to true shares times q. Even planning with these biased proportions leaves only **2.032080** below optimal.

## Five Observations Before a New Flight Schedule

Offer all fares at the first five arrivals of an earlier schedule. Supply cannot run out before the fifth offer. Use only the counts n of sales per group and the number m of missed sales. Freeze each estimate before starting a fresh schedule at full capacity. We enumerate all 56 count vectors and weight them by their multinomial probabilities. Each loss compares **expected** revenue for that vector against the equal-share planner. A drop must exceed 1e−7.

| Estimate | Mean Revenue | Loss Probability | Worst Change |
| --- | ---: | ---: | ---: |
| Sales proportions | 10,587.30 | 93.36% | −524.75 |
| Sales divided by q | 10,598.80 | 93.36% | −524.75 |
| Add one sale per group | 10,731.85 | 76.90% | −368.20 |
| Maximum likelihood | 10,603.39 | 89.95% | −524.75 |
| Posterior mean | 10,737.59 | 76.90% | −368.20 |

Normalize counts after adjustment. With no sales, the first two estimators use equal shares. Dividing by q recovers the true proportions in the population. A finite sample can have large errors.

For candidate shares p and miss probabilities r = 1 − q, likelihood is proportional to the product of pᵢ raised to nᵢ times (r · p) raised to m. The maximum satisfies pᵢ = nᵢ / (5(1 − z rᵢ)) for positive counts, with z = m / (5 r · p). Solve for unit total by bisection up to 1 / max(r). Assign any remaining mass there to the group with the largest miss probability. With a uniform Dirichlet prior, the posterior mean averages the shares (1 + nᵢ + kᵢ) / 8 over allocations k of the m hidden groups. Weights are proportional to the product of binomial(nᵢ + kᵢ, kᵢ) × rᵢ raised to kᵢ.

## Reproduce the Bounds

From the repository root use Python 3.11 or later and its standard library. The [calculator](review.py) checks the summary to six decimals. Count probabilities use rational arithmetic. Planning uses double precision. The [tests](test_review.py) enumerate joint offers under true and equal shares, check all 1,024 ordered observation sequences, verify likelihood derivatives, and expand each hidden group assignment.

```sh
f=crates/bench/compare/compute/history/information
python3 -BS "$f/test_review.py"
python3 -BS "$f/review.py"
```
