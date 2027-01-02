# Can Repeated Inputs Share a Backward Pass?

**Only the last matrix product needs to change.** The operation saves arithmetic on repeated dense inputs. It preserves the mathematical gradient. Four legal rows suffice to reverse both greedy decisions after one Adam step in a scalar floating-point example. This rules out unconditional numerical equivalence. No training panel or timing study has run.

## What Can Be Shared?

The [indexed learner](../../system/cache.rs) restores the original rows after computing predictions. The [CPU backward pass](../../../../../burn/bench/q_control/plan/cpu.rs) computes the output gradients, the hidden bias gradient, and one hidden derivative vector per row. Its final matrix product uses all B rows. This question remains even if the [frozen scores](../heads/README.md) are already available at no additional projection cost.

Write xᵢ for the actual input to an affine layer and gᵢ for the derivative of the complete scalar loss with respect to that row's output **before activation**. For the weights of this layer alone, distributivity gives

```text
dW = sum_i outer(x_i, g_i)
   = sum_x outer(x, sum_{i with x_i = x} g_i).
```

Group by the entire input vector, using identical bits for the finite inputs in the CPU plan. A state ID alone may hide a different time, history, or augmentation. Copy the first derivative in each group and add subsequent derivatives. Keep the original row order for the output weights and both biases. Keep one optimizer step, clock increment, and target decision per original batch. Nothing in this identity permits carrying a partial sum across parameter updates.

For a chosen slot aᵢ with column vₐ and a rectified hidden vector hᵢ, use gᵢ = (∂L/∂qᵢ) vₐᵢ multiplied coordinate by coordinate by the gate hᵢ > 0. The [decision losses](../../../../../burn/bench/q_control/plan/cpu/decision.rs) finish every pair term, centering correction, and division by B before this point. Preserve individual successor masks, discounts, target values, and action indices. The decision plan still rejects a repeated slot on the same observed features. The algebra also works for weighted objectives if every row contributes its full derivative including the original normalization.

- Two scalar slopes of ½ and −½ sum to zero. With action columns 1 and −1 the hidden derivative sums to one.
- For errors 0 and 4 with weights 1 and 3, the weighted mean Huber slope is ¾. Clipping the weighted mean error gives one.
- Per-row dropout requires the actual masks in the forward and backward passes. Dropout before the affine layer can also change its input key. Batch normalization requires the original population, statistics, and coupled backward terms. Centering the first of the rows 1, 1, 4 after a scalar projection gives derivative −1. Using just 1 and 4 gives −1.5.
- Per-example clipping, regularization, or other transforms outside the row derivatives still need their original semantics. Grouping works at a point where the remaining weight contribution really is the sum of outer products.

The [tests](test_contraction.py) compute independent exact central differences of a weighted loss with a pair penalty in a single quadratic region. They compare both products under all 24 row orders with fixed dropout masks. These masks and weights test the identity beyond the current CPU implementation.

## Strict Reversal in Single Precision

Use one input, one active hidden unit with weight zero and bias one, and two outputs with weights 4 and −4 and biases −4 and 4. Both initial scores are zero. Use mean unit Huber loss and terminal labels. The four state and action pairs are distinct.

| Input | Action | Label | Hidden Derivative | Product |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | −1 | 1 | 1 |
| 2 | 0 | −2⁻²⁵ | 2⁻²⁵ | 2⁻²⁴ |
| 1 | 1 | −1 | −1 | −1 |
| 2 | 1 | −2⁻²⁶ | −2⁻²⁶ | −2⁻²⁵ |

The exact weight derivative is 2⁻²⁵. Under binary32 addition with ties to even, the running sum of the first two products rounds to one. The next product cancels it, leaving **−2⁻²⁵**. Grouping by input first leaves **+2⁻²⁵**. Both paths keep the row sum for the hidden bias, which rounds to −2⁻²⁶, and all four output gradients round to ¼.

The [scalar check](contraction.py) uses [the CPU Adam coefficients](../../../../../burn/src/_adam.rs) at step one with zero moments, rate 0.001 and no decay. It rounds each operation to single precision through Python floats. The same two inputs give the following action gaps after this update.

| Input | Score 0 Minus Score 1 in Row Order | Score 0 Minus Score 1 After Grouping |
| ---: | ---: | ---: |
| 1 | +0.00003529 | −0.00001240 |
| 2 | +0.00005913 | −0.00003624 |

Neither final choice is tied. To break the initial tie as well, add k × 2⁻²¹ to the bias of action one and to both its labels. All eight nonzero integers k from −4 to 4 preserve the reversal and leave absolute final gaps above 10⁻⁵. The example specifies a scalar order. The [matrix backend](../../../../../burn/src/_matrix.rs) can use other reduction trees on different shapes and CPUs. These signs establish no incidence rate or expected return effect on that backend.

There is one narrow exception. With exact one-hot inputs, finite derivatives, and scalar sums in occurrence order, each nonzero contribution to a matrix entry is multiplied by one. Omitting intervening zeros preserves the numerical value. The [three reference problems](../../../../../burn/bench/q_control/problem.rs) use random dense off-diagonal features, so this exception does not apply.

## Costs and Next Decision

Let U denote the distinct **current** inputs. For input dimension I and width W, the last product shrinks from BIW to UIW. It requires (B − U)W bucket additions if the first row initializes each bucket. A separate single-precision scratch matrix costs 4UW bytes. The [indexed counts](../heads/costs.md#a-separate-opportunity-in-the-backward-pass) below include the common forward and backward products for W = 127. The same U inputs also cover every live successor in these profiles.

| Profile | B | U | Row Products | Grouped Products | Bucket Additions | Scratch Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cliff | 148 | 37 | 1,184,148 | 507,492 | 14,097 | 18,796 |
| Lake | 44 | 11 | 128,524 | 61,468 | 4,191 | 5,588 |
| Inventory | 55 | 13 | 134,493 | 65,151 | 5,334 | 6,604 |

These are product counts, excluding target refresh, optimizer work, lookup, memory traffic, and setup. Bucket additions are a separate charge. The shorter matrix product also performs fewer additions internally. Reusing the derivative buffer can avoid the extra matrix if it no longer holds live data. A fresh index still needs input storage and row identifiers. With U = B no products are saved.

Keep the row product for exact comparisons. A cheaper candidate with unchanged summation order would read each indexed hidden vector directly in the per-row loop, saving the copy back to a dense activation buffer. At four bytes per entry this avoids copying 75,184, 22,352, and 27,940 bytes per update respectively. The source vectors still need to be read. Any future grouped comparison should also face that control. First compare each gradient on identical saved inputs and models against a higher precision sum. Then distinguish first-step differences from their propagation through Adam, later action selection, target copies, and restored runs. A faster product alone cannot establish a usable learning improvement.

Run the synthetic checks with Python 3.11 or newer. They require no archives, compiler, model fitting, or third-party modules.

```sh
d=crates/bench/compare/compute/history/accumulation
python3 -BS "$d/test_contraction.py"
python3 -BS "$d/contraction.py"
```
