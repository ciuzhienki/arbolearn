# Forget the Order as Well

Starting with the [one-list experiment](../one.md), let S be the **set** of all purchased labels. Keep the observed scores, discarding order, multiplicity, acceptance coins, and length. The estimator below is the conditional mean given S. It is unbiased, has mass one, and does not increase expected squared error versus [integration over discovery order](one_order.md). These claims use conditional expectation for each fixed teacher separately. Implementability requires the additional argument that no missing score enters the answer.

## A Subset Transform

Fix a subset T of S and sum only over T in the following definitions.

```text
v = 1−s               B = Σ p_i               G = 1−vB
D_m = 1−Σ v p_i(1−m_i)       D_x = 1−Σ p_i(1−x_i)
```

The probability that all proposals lie in T is `s B/G`. For i and j in T the joint probability of this event and a successful ordered pair (i,j) is

```text
[v p_i m_i / D_m] · [s p_j (1−B+B x_j) / (G D_x)].
```

The first factor sums all rejected proxy proposals in T. After that success the teacher can reject any number of times in T, giving the factor `1/D_x`. A last proposal j contributes `s p_j`. A continuing acceptance contributes `p_j (x_j−s)` times the probability `s B/G` of staying in T for the rest of the list. This accounts for the entire list, including proposals unused by either draw.

Write `a_ij=(x_i m_j−x_j m_i)/(x_i m_j+x_j m_i)`. Sum the two orientations of each edge, using `i<j` and `b_ij=p_i p_j a_ij(e_i−e_j)`. The unnormalized correction on this event is

```text
H = Σ b_ij (m_i+m_j)                K = Σ b_ij (m_i x_j + m_j x_i)
C(T) = v s [(1−B)H + B K] / [q D_m G D_x].
```

Apply inclusion-exclusion to both `s B/G` and C with signs `(−1)^(|S|−|T|)`. This gives the exact probability of S and the expected increment **times** that probability. Divide the latter by the former and add u. Only scores in S were used. For two actions the estimator is u on singletons and coincides with the [sharp binary solution](../one.md#attaining-the-bound-on-two-actions) on the complete set by unbiasedness. This does not prove optimality in larger dimensions.

[set_label.py](../set_label.py) flips one membership at a time in Gray code order. Updating both vectors and accumulating the sums costs O(d 2^d) arithmetic operations and O(d) extra state for d observed labels. Use fractions for this reference. Alternating sums can lose all significant digits when a set has low probability.

### A Second Algorithm for Numerical Search

Multiply monomials indexed by subsets using union, so repeated variables are idempotent. Evaluation at the indicator of T sums the coefficients of all subsets of T. The coefficient at S therefore implements inclusion-exclusion. For division by `1−Σ a_i z_i`, the coefficients L of the dividend and R of the quotient satisfy

```text
R[S] = (L[S] + Σ_{i in S} a_i R[S without i]) / (1−Σ_{i in S} a_i).
```

This follows by collecting the two ways the factor `z_i` can produce S. All three denominators above have this form with a positive margin. Use `(1−B)H + B K = G H + B(K−sH)`. The multiplier `m_i(x_j−s)+m_j(x_i−s)` in the residual is nonnegative. For each edge the two terms now have the same direction. [set_search.py](../checks/set_search.py) uses this recurrence for all subsets together. It centers the corrections before squaring and evaluates the KL integrand near one by series. These improvements reduce cancellation. Floating point alone cannot certify a counterexample.

### Check the Result

Follow the [plan](set_plan.md) from this directory. The first two commands use only the standard library. The optional search additionally needs NumPy and SciPy. Supply a new file for the candidates.

```sh
python3 -BS ../checks/test_one.py
python3 -BS ../set_check.py
OPENBLAS_NUM_THREADS=1 python3 -B ../checks/test_set_search.py
records=$(mktemp)
OPENBLAS_NUM_THREADS=1 python3 -B ../checks/set_search.py >"$records"
python3 -BS ../set_limits.py "$records"
```

[Direct absorption](../set_check.py) verifies every subset probability and all output coordinates exactly on 8,100 cases. Among 7,620 nonzero risks, 7,618 fell strictly. The median ratio to order integration was 0.976 and the largest was one. The smallest was 0.0204. The four rare binary cases retain the sharp bound. This is a small-menu reference, with exponential time.

In an initial search, subtraction of nearly equal moments produced six apparent violations of the binary constant. [Exact rational replay and bounded logarithms](../set_limits.py) rejected all six. After the numerical repair all twelve searches on three or four actions ended below the bound. A separate [test](../checks/test_set_search.py) then exposed a search cutoff discarding strictly positive KL values below 1e−21. Removing the cutoff and repeating all searches raised the largest certified ratio from 0.9999999906 to between 0.99999999946 and 0.99999999947. All twelve final candidates passed exact replay. They were selected to approach the limit, so these checks cannot establish a uniform constant. The search can miss a violation. The general guarantee is still the [one-list bound](../one.md#a-bound-for-every-finite-menu).
