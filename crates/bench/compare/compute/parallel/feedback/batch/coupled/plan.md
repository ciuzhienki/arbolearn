# Two draws in one request and one update per sign

Study a sparse interface with two separate costs. Only the D paid slots may participate in either forward pass. A more expensive backward pass may use even fewer slots. Study a fixed bounded menu and teacher first. The object is the derivative for unrounded log scores. Quantized inputs define the target in the integer experiments. No claim about the derivative of a quantizer is intended.

## Hypotheses

1. Under the [actual posterior encoding](../gradient.md) one can generate the joint pair of first accepted slots for each list using only paid scores. It must reproduce the **joint** law, including the dependency on a common acceptance threshold and independence across lists after averaging over the plan. The reply phase including all K pairs should take expected O(D+K) time and O(D+K) space.
2. Write W for the absolute [pair contrast](../../sharp.md). For two independent lists with the [coupled rejection law](../../features.md#the-joint-law-available-from-tickets), is `E[(W(i,l)+W(k,j))²/4] ≤ KL(π ‖ u)`? This would let a [balanced graph](../../graph.md) use only two signed endpoints per edge and retain the sharp constants. Check even K first. The hypothesis concerns the particular joint law from shared uniforms. A different coupling is a boundary case.
3. A sparse update can use one endpoint of each sign, without acquiring extra teacher or student scores. Compare raw, conditional and compressed estimators. Measure the error introduced by each reduction separately. A low worst-case risk does not establish that sparse updates improve training.

### Budget and decisions

The first cycle is a proof search. Use independent derivations and deterministic exact cases. For exploration, use up to one million floating point menus with 2–16 labels and local perturbations, deterministic seed 71931. Test possible scale breakpoints as well as free scales. Look for violations of the scalar inequality and its small-deviation limit. Check any suspected failure at higher precision. A verified counterexample rules out only that inequality. A finite search cannot certify an upper bound. If the first proof fails, analyze the lost variance and allow one corrected construction or bound. Stop the screen once it no longer distinguishes mechanisms.

Use a separate preregistration for exact joint enumeration and integer execution after selecting the representation. Freeze any timing and learning comparisons before data collection. The proofs and deterministic probes choose mechanisms. They are not held-out results. Keep this work outside the public API.
