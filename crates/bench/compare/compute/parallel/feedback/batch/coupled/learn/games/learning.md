# Learning under a backward budget

Use the [position splits](panels.md), [precision checks](../precision.md) and [named controls](../comparators.md). Freeze these choices before a learning run. Develop on HW4. Reserve HW1 for independent CPU checks. Single-device neural network service is a separate stage. Do not interpret numerical agreement between CPUs as new data.

### Objective and models

Use natural-log forward KL to the exact integer teacher `π ∝ p round(2²⁴ exp(β Q))` for β=1 and 2, where Q is the scaled successor margin of the root player. Take four posterior lists with the tight integer bounds for Q in [−1,1]. Train for one shuffled pass, one update per eight positions with weight 1/8 for each nonempty gradient. No score is reused after changing the student on that root.

The MLP reads [24 root and action features](features.py), with a constant last input. Use 32 rectified hidden units, independent first-layer entries uniform in ±1/√24 and initially zero output weights. Use no output bias. Map the output z to `log m = β tanh(z)` up to an additive constant. Supply its rounded integer score using the same scale and bounds as the teacher. Backpropagate the unrounded derivative `β(1−tanh²(z))`. This is a surrogate for the discrete model. Accumulate in binary64, with Adam (β₁=0.9, β₂=0.999, ε=1e−8, bias correction on update count), no regularization, clipping or averaging. Check derivatives by finite differences for the unrounded loss. Compare one step and the resulting probabilities against an independent implementation. Failure of arithmetic, plan restoration, finite outputs or cost reconciliation blocks collection until corrected.

### Development budget

Settings for each neural method are 0.0001, 0.0003, 0.001, 0.003, 0.01 and 0.03. For each ridge type use 1e−8, 1e−5, 0.001, 0.1, 1 and 10. The prior power control has 60 derivative bisections on [0,2] using the full validation targets, as in the [earlier learner](../../../../../gradients/student/protocol.md). Report its additional information. No held-out choices.

Select the best two rates per method and β by mean validation KL over the first four development fits. For each finalist choose one rate by mean KL on the two opened selection groups using eight new fits. Both stages train on 192 historical roots. Break ties by smaller rate then lexicographic method. Allow one shared development revision for a diagnosed implementation or training defect before reading selection outcomes. Document any such change and repeat all affected comparisons. Stop tuning after selection. Refit all selected methods with eight new initialization, shuffle and request streams on the 1,104 roots of the pooled training split. Use the [committed keys](../precision-plan.md) for dev, select and time respectively. The seed is the big-endian first eight bytes of SHA-256 on the 32 raw bytes followed by ASCII `student/{index}`, starting at zero. A separate smoke stream is excluded. Keep the same base seeds across methods, rates and temperatures. Freeze serialized weights and source hashes before either new test panel. Cap fitting and evaluation at four CPU hours per machine with separate compilation and verification.

### Selection of primary comparisons

For each β, choose by the same selection criterion one sparse paired method among Match, Cross4, Cross3, Mean4 and Mean3. Lock two comparators, first the best among Direct4, Hajek4, Jack4, Log4, Top4, Plain4, Prior and Power, then the best among all charged competitors including unlimited backward rows, ridge and alternative acquisitions. The latter excludes the paired family, Mean, Ordered and all four extra-information references. Also select the best four-row control among Direct4, Hajek4 and Log4 to isolate signal choice with the same forward queries.

Evaluate these six contrasts per task and panel, always paired within a game. Let L indicate mean KL over its three positions and eight fits. Each positive comparison favors the first model in the statement.

* Mean4 over Mean for noninferiority. Use `1.01 L(Mean) + 1e−7 − L(Mean4)`.
* The selected paired method over each locked comparator. Require the comparator loss minus the selected loss to exceed the larger of 2% of comparator loss and 1e−6.
* Mean4 over Plain4 and Mean4 over Prior with that same 2% and absolute margin.

Use the median and the 47th and 82nd ordered values out of 128 per panel. Twice the binomial lower tail through 46 times 24 is below 0.045. The simultaneous median intervals cover both temperatures and both panels for independent games conditional on fits. Require a positive lower endpoint on **both** panels to support that endpoint at that β. Also report means, severe increases above both 10% and 1e−5, worst losses, changes in mode, score regret, the mass-weighted mover value and variation across training seeds. Separate systematic bias from noise using fixed-root diagnostics. A gain in KL cannot alone justify a move recommendation.

A benefit over the same-information comparison warrants continuing research. To recommend at a four-row cap require the four-row comparison, no more than 10% severe losses per panel and independent evidence of practical cost savings. A broader training recommendation also needs the unrestricted comparison and independent applications. Treat extra-information and nonprimary results descriptively. No change to planner defaults follows. Use a separate protocol before comparing clocks or expanding tasks.
