# Remove a scale restriction

## Question before testing

For any finite menu, real scores in [s,1], K≥2 and b=⌊K/2⌋+1, does an estimator using only the same K lists attain the [local lower bound](bounds/support.md) near **every** proportional pair of score vectors? Allow nonzero total after compression. Preserve unbiasedness for finite contrast. Require an unconditioned extension. A method needing the normalizing constants or unobserved scores fails the information test.

Condition on the unordered two accepted labels within each list. Infer the two possible orientations from the observed scores. Compare all ordered crossed edges without this conditioning, the complete conditional average and a randomized single-slot shortcut. Charge all labels even if discarded during the backward pass. Check exact conditional probabilities, mean vector, second moments after optimal b-slot compression, strict variance improvement on at least one finite case and one tie. Test whether the shortcut ever costs strictly more. Include equal, proportional, partially tied and opposing scores. Include K from 2 to 5. Require local inequalities at unequal scales too. Recheck the all-equal limit with a nontrivial atomic class. Do not infer a global bound from local tests.

Use independent integer and fraction calculations and the previously checked joint law. Allow 20 CPU minutes for proof checks on HW4, one implementation correction, no device or training data. Ask another reviewer to look for a counterexample to the algebra, especially when one score equals its opposite role. Do not change any of the already fixed learning methods or choices. Continue if the proof closes and the finite arithmetic agrees. Defer product use until a cost and training study.
