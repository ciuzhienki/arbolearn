# Can a Solver Bound the Return of Its Own Policy?

A post hoc question from [the residual comparison](../brackets/README.md) concerns the gap between a reported value and the return from following the reported probabilities. A serial audit with the true solution answers it for a recorded model. Seek an online bound with no access to that solution. This mathematical study changes no prior qualification.

## Before the Checks

The conjecture, a derivation, and candidate limiting examples precede this record. No statistical claims are planned. Use a finite layered model with known rewards, nonnegative transition rows of unit mass, a common payoff coordinate, and fixed terminal values. Use exact expectations. Sampled estimates and model bias require their own error terms.

1. Compare the actual payoff with the exact recursion under the same improvement rule. Ask whether the sum of within-layer score error ranges suffices. Compare it with twice the sum of maximum absolute errors. Check both signs. Require a counterexample or proof, with an independent limiting example for the coefficient.
2. Establish the assumptions on an improvement operator. In particular, separate propagation of its policy's raw payoff from propagation of its regularized objective. Include an explicit failure for an operator that lacks an assumption. Test whether replacing all states by a separate band at each state is valid.
3. Test whether a potential and a signed affine recursion improve the bound in two-state models. Require a weak improvement for every model in scope, a strict improvement somewhere, and an exact control using dynamic programming over the error rewards. Include unequal transition widths and negative slopes.
4. Compare a tighter check that charges additional evaluations. Include a constructive case with no useful reduction. Separate work, propagation depth, arithmetic precision, and data needed at execution.

Use small deterministic calculations, exact fractions for range calculations, and an independent high precision policy evaluation. A valid test improves the information available to a solver. It cannot establish that an approximate planner beats a serial solution in accuracy or speed. A new runtime study needs a separate registration and new inputs.
