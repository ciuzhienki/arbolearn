# Shared Discoveries for Independent Scored Draws

Let nonnegative integer counts `p_i` have positive sum `P`. Write `U` for the positive support and `N = |U|`. Fix integers `0 < L ≤ H`, `K ≥ 1`, and deterministic replies `m_i ∈ [L,H]` independent of which other labels are queried. The target is the product of `K` laws with probabilities `π_i = p_i m_i / ∑ p_j m_j`.

## Reveal the Terminals First

Start with independent raw lists. Each ticket draws label `i` with probability `p_i/P` and an independent integer uniformly in `[0,H)`. Stop the list at the first integer below `L`. Its winner is the first label whose integer falls below its reply. The terminal ticket always qualifies. Each ticket has success mass `p_i m_i/(PH)` for label `i`. Summing over earlier failures gives the target law, independently across lists.

Equivalently, each ticket stops with probability `L/H`. A continuing ticket of label `i` qualifies with probability `(m_i−L)/(H−L)`. The terminal labels are independent prior draws. They are independent of both the list lengths and the continuing labels. Draw all terminals `T₁,…,T_K` first and initialize the shared set `C` with them.

Given the terminals, hide continuing tickets with labels already in `C`. Write `p(C) = ∑_{i∈C} p_i`. The next visible event has the following integer masses.

```text
end the current list       LP
discover i outside C       p_i(H−L)
total G                    LP + (P−p(C))(H−L).
```

Indeed, the hidden mass per raw ticket is `p(C)(H−L)` out of `PH`. Repeating until visibility normalizes the remaining masses by `G`. Add each discovery immediately and keep the enlarged set at the next list. Plan every list to its terminal before querying the final union `Q*` once. No reply influences this plan.

If the terminals cover `t` labels and `d = |Q*|`, the record contains `d−t` discoveries and `K` list ends. Storing the terminal label on its end marker also encodes the boundaries. Even with a separate copy of the initial set this takes `d+K` entries. This counts records only. Working memory and the cost of weighted draws depend on the implementation.

## The Joint Law Given the Record

Fix the entire terminal vector, ordered discoveries, and end markers. They determine every prefix set. In a gap before a visible event, the conditional probability of the hidden word `i₁,…,i_r` is

```text
[G/(PH)] ∏_{j=1..r} [p_{i_j}(H−L)/(PH)],    i_j ∈ C.
```

To see this, multiply the raw probabilities of the hidden tickets and the next visible event. Divide by the planned probability of that event. The same division works for each gap, since the visible record fixes all changes to `C`. The conditional joint law therefore factors over gaps. The success marks on continuing tickets remain independent given their labels.

While the current list has no winner, let `S_i = p_i(m_i−L)` on `C`. A hidden failure has total mass `F = ∑_{i∈C} p_i(H−m_i)`. Summing the geometric series in `F/(PH)` gives the conditional alternatives

```text
first hidden success i      S_i / (G + ∑_C S_j)
no hidden success           G   / (G + ∑_C S_j).
```

Here `G + ∑_C S_j = PH−F`. On reaching a visible discovery, try its original continuing success probability. At a list end reached without success, use its terminal. After a win, skip further success tests in this list but still add every discovery to the shared set. Those later discoveries affect future gaps.

Let `r_l(i)` denote the resulting categorical probabilities in list `l` for this fixed record. Its conditional joint winner probability at `(i₁,…,i_K)` is `∏ r_l(i_l)` because all relevant gap words and marks factor. Independent replay draws implement that product. Averaging over the record recovers `∏ π_{i_l}` by equality to the original independent lists. The conditional probabilities need not equal `π`. Omitting gaps breaks even the unconditional result. With equal counts, `K=2`, `L=1`, `H=2`, and replies `(1,2)`, the probability of two high winners becomes `1/4` instead of `4/9`.

All integer masses above fit if `PH` fits. Zero counts never appear. When `H=L`, every list is a single terminal. No continuing acceptance ratio is evaluated. Distributional equality assumes independent uniform draws and makes no promise about matching random streams.

## Minimum Group Costs

Consider one batch `Q` chosen before any replies. Require each returned label to have been queried for its score. Assume the endpoint replies can be specified independently. For every group `A ⊆ U`, define

```text
h(A) = 1 − [(P−p(A))L / ((P−p(A))L + p(A)H)]^K.
```

Give labels in `A` reply `H` and all others reply `L`. At least one winner belongs to `A` with probability `h(A)`. Hence `Pr(Q intersects A) ≥ h(A)` for every input, since the batch law precedes replies. In a raw list the first ticket from `A` competes with a terminal outside it. Their masses are `p(A)H` and `(P−p(A))L`. The plan retains exactly the raw union, so `Q*` attains every bound simultaneously.

Thus any fixed sum of nonnegative charges for groups touched at least once is minimized in expectation, even with overlapping groups. The [single-label result](../../endpoints/README.md) uses singleton groups. Equality for **every** group determines the batch law on the support. The probabilities `Pr(Q ⊆ B) = 1−h(U ∖ B)` determine the probabilities of exact sets by subtraction over proper subsets. Ignore any queries outside the support in this identity.

## A Necessary Chance of Full Coverage

Suppose `H > L`. For nonempty `D ⊆ U`, consider all worlds with high replies on `A ⊆ D` and low replies elsewhere. In each world observe whether any scored winner has reply `H`. Its probability is `h(A)`. Inclusion and exclusion give

```text
∑_{A ⊆ D} (−1)^(|A|+1) h(A) = Pr(D ⊆ Q*).
```

For each realized batch missing an element of `D`, the corresponding conditional sum is zero. Toggling that missing element leaves every observed reply unchanged. On batches containing `D`, the sum is at most the number of odd subsets, `2^(|D|−1)`. If `D=U` and `N` is even, the full high world contributes a mandatory minus one. Consequently

```text
Pr(D ⊆ Q) ≥ Pr(D ⊆ Q*) / [2^(|D|−1) − 1[D=U and N even]].
```

The full support has positive probability under the plan since a finite sequence of continuing tickets can visit every label. Thus no exact batch can promise fewer than `N` queries in the worst case.

There is also a direct argument using only the first scored winner. Fix `i ∈ U` and take the same alternating sum over `U` for the event that this winner is `i` with reply `H`. Only sets containing `i` contribute. Using `1/z = ∫₀^∞ exp(−zt) dt` for each normalizer gives

```text
p_i H ∫₀^∞ exp(−[p_i H + (P−p_i)L]t)
          ∏_{j∈U, j≠i} [1−exp(−p_j(H−L)t)] dt > 0.
```

Any batch always missing a label would give zero. Both arguments require access to the returned score. For `H=L` only the group cost result under the required query contract applies. A known constant reply alone need not require a query.

## Group Bounds Do Not Order All Costs

Take three uniform labels and `[L,H]=[1,2]`. For one draw, let a different batch choose each particular singleton, pair, or full set with probabilities `7/40`, `6/40`, or `1/40`, respectively. On equal observed replies choose uniformly. On seeing exactly one high reply choose it. On seeing two high replies and one low choose the low one.

With one high label its inclusion probability is `1/2`, the required winner probability. With two high labels the low one wins with probability `7/40 + 1/40 = 1/5`. Symmetry handles all remaining probabilities. For `K` draws plan independent copies, query their union once and replay each on its own subset.

The two designs have identical singleton inclusion rates. Yet the probability of querying all three is `1−3(1/2)^K + 3c^K` with `c=7/40` here and `c=1/5` in the shared plan. For one draw the alternative attains the full coverage lower bound of `1/40`. Hence the plan minimizes every group hit probability without minimizing every increasing batch cost.

Run `python3 -BS crates/bench/compare/compute/parallel/discoveries/oracle/check.py` for [exact checks](check.py). A separate raw ticket chain removes only transitions that leave both the winner and the record unchanged. It checks joint probabilities of terminals, visible events, and winners on finite menus.
