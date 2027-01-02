# When Does One Pair Determine an Action?

Using the same random inputs and their negatives for every action exactly recovers **expected action differences** in a linear system with quadratic returns. This holds for a fixed rollout policy and horizon. Individual action values can still be wrong. In this small [exact comparison](protocol.md), shared pairs were the only design to pass the screen for further research. Keep them experimental. There are simple counterexamples and no hardware measurements here.

## What Cancels

Let u be the initial action. Let z collect all policy and model disturbances in a trajectory, one fixed set of coordinates per depth. Use a common horizon and fixed discounts, affine transitions and feedback with additive disturbances, and quadratic rewards and terminal prediction. The coefficients must stay fixed across root actions. Use a distribution of z with zero mean and finite second moments.

By substitution every state and control is affine in u and z. The return has the form

`Y(u,z) = f(u) + b(u)ᵀz + zᵀCz`.

The same C applies to every action. Subtracting two returns using the same z cancels the quadratic term. The difference D is affine in z. Averaging `D(z)` with `D(−z)` cancels the remaining linear term exactly. Separate sign pairs per action can leave different quadratic terms. The identity works for an entire finite menu, including the resulting fixed-temperature policy over that menu.

For both trajectories to sample the intended law, the joint distribution must be invariant under sign reversal. The algebra also explains why the zero-disturbance model gives exact differences here. If only policy noise is present, executing the mean action in a deterministic model suffices under the same assumptions. The model may give no way to request zero process noise.

The result concerns the chosen continuation. With one step, no terminal prediction, and the [linear plant](protocol.md), immediate effort favors action 0. With two steps and the stated terminal prediction, action 1 has an expected advantage of `489/2048`. Exact evaluation leaves horizon and model error intact.

## Cost and Regret

[Variance reduction in tree search](https://proceedings.neurips.cc/paper/2011/hash/d736bb10d83a904aefc1d6ce93dc54b8-Abstract.html) includes both shared and opposite draws. Another approach, [`XDD`](https://arxiv.org/pdf/2605.04732#page=5), shares transitions when policies agree after a fixed depth and their paths meet. Its guarantee depends on the coupling. Sharing inputs across different states can produce negative covariance between returns. In Reverse this doubles variance relative to independent sampling.

We compared four trajectories per action at two and three steps. Each decision takes 16 or 24 transitions and one more prediction than transitions. The [mean regrets](../../../../measurements/samples.md) (`gates.tsv`) below give equal weight to Linear, Scale, and Clip. The optima compare fixed continuations. Each column is a different target.

| Design | Two Steps | Three Steps |
| --- | ---: | ---: |
| Independent | 0.058178 | 0.059097 |
| `XDD` | 0.058006 | 0.059109 |
| Shared | 0.077042 | 0.073011 |
| Separate pairs | 0.003767 | 0.007649 |
| Shared pairs | 0 | 0 |
| Pilot | 0.065535 | 0.058191 |
| Projection | 0.024564 | 0.032876 |

The [full results](../../../../measurements/samples.md) (`scores.tsv`) distinguish variance, ties, and decision errors. In Scale the two paths never meet before the horizon, so `XDD` gives the independent law. In Scale and Clip the shared pairs have positive variance. On both Clip cases the zero-disturbance calculation always picks the wrong action.

One additional deduction follows from finite support. Both tie conventions gave zero error with two independent shared pairs in these six cells. Any single pair that tied or reversed a strict preference could occur twice with positive probability. So one shared pair per action also suffices in these cells, costing 8 or 12 transitions. On Clip at three steps the smallest absolute single-pair gap is only `12471/4194304`. The sign can be fragile.

## Limits of the Control Variate

For a symmetric disturbance law write `D = A + O` with `A = (D(z) + D(−z))/2` and `O = (D(z) − D(−z))/2`. Then O has mean zero and is orthogonal to A. Thus `Var(D − cO) = Var(A) + (1−c)² Var(O)`. This is the [classical control interpretation](https://web.stanford.edu/~glynn/papers/2002/GSzechtman02.pdf#page=14) with the difference divided by two. A unit coefficient is optimal. The paired estimate beats the variance of two independent draws of D precisely when `Var(O) > Var(A)`.

Even has purely even noise. Action 1 pays 1 or −3 with equal probability. The true gap is −1. With ties favoring action 0, independent sampling errs with probability 1/16 and shared pairs with probability 1/4. Favoring action 1 on ties reverses the order to 5/16 and 1/4. Under fair ties the rates are 3/16 and 1/4.

Symmetry matters even for centered disturbances. Let z be −1 with probability 2/3 and 2 otherwise. For `D(z) = z³ − 1` the true gap is 1. Direct reflection leaves the support and the pair average always gives −1. Reflecting a uniform input before the inverse distribution preserves the law but need not cancel the error.

## Reusing the Pilot Difference

Projection estimates `g = O(z) z/H` from one shared sign pair. It subtracts `gᵀv` and `gᵀw` from the differences on two independent later sign vectors. This needs visible signs. Conditional on the pilot each correction has zero mean.

For independent fair signs let `b = E[D(z)z]`. Then `E[g] = b/H` and `E[‖g‖²] = Var(O)/H`. The two fresh differences each have weight 1/4. Conditioning on the pilot and expanding the variance gives

`Var(Projection) − Var(Pilot) = (Var(O) − 2‖b‖²)/(8H)`.

The [linear energy](../../../../measurements/samples.md) (`parts.tsv`) is `‖b‖²`. If the odd component comes entirely from a product of three fair signs of unit amplitude, Projection adds 1/24 to the variance. In the three-step Clip model, variance fell from 0.06724 to 0.04492 while the chance of a wrong decision rose from 25/64 to 27/64. Stop pursuing this projection as a general correction. Test shared pairs next on models with a wider range of action gaps and disturbance laws.

## Offline Checks

Run these commands at the repository root with standard-library Python 3.11 or later.

```sh
d=crates/bench/compare/compute/parallel/antithetic
python3 -BS "$d/test_antithetic.py"
python3 -BS "$d/report.py" --check
python3 -BS "$d/check.py"
```

The [source inventory](source.sha256) binds the [evaluator](law.py) and frozen protocol. The [reader](report.py) computes distributions by convolution with integer multiplicities. The [independent calculation](check.py) uses exact binary fractions, integer sums, and ordered comparisons. It cancels the suffix at a meeting. Both paths check the same 64 rows. There are no sampled records to download.
