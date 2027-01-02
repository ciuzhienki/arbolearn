# Estimator measurements on the historical positions

Use the [locked arithmetic and cost plan](numeric.md). Rational examples use `accuracy/index/width/K/attempt` and a Python Random instance. The [generator](input.py) advances the attempt only to avoid identical cases. Index starts at zero. For the 112 games, order the seven groups as in the learner, then phase, then game. The zero-based position index is i. The request for one-based β and zero-based repetition r uses the committed error stream and tags `plan/i/β/r`, `roles/i/β/r` and `thin/i/β/r`. Use the clock stream with the same tags and the forward/reverse pair number as r for timing, reversing position and method order on the second measurement. Shuffle the five methods in each pair using `order/r`. Warm once per temperature. Record acquisition separately from derivative and compression. Count paid positions, labels, the byte cost of the fields retained for a derivative and the measured process peak. All cases already have recorded scores, with no device work charged to a table lookup.

Use names Mean, Order, Linear, Cross and Roles. The last two have the same coupled pairs and Roles averages over the conditional assignment. A zero update and the exact dense derivative are references. For each vector g record

* squared Euclidean distance to the dense derivative,
* that distance plus the minimum conditional extra squared cost with b=3 shared slots,
* realized squared error of a [rounded three-slot output](../coupled/learn/precision.md), its actual support and a bound on the rounding increment,
* the change in KL under one unit step in unbounded independent logits, both before and after compression. For current probabilities u, target π and logit derivative g this is `log(1+Σ u_i expm1(−g_i)) + Σ π_i g_i`. No neural fit or score rounding is part of this diagnostic.

The realized output uses stochastic rounding whose conditional bias is zero for the computed binary64 inputs. The common light level λ is at least the smallest observed nonzero magnitude among light entries. With r light hits and largest adjacent representable spacing Δ the increment is at most `r Δ²/4`. Use a conservative upper bound on Δ over possible light levels. Do not infer a variance reduction from a single realization of the compression. Record exact model and movement choices separately in the [game study](../coupled/learn/games/learning.md).

For time report single-position derivative, new plan plus paid lookups plus derivative, and that total with compression. Include cold startup, input preparation and verification in separate accounts. The usual plan and the same paid-slice construction are common charges. Compare them separately from the difference in derivative cost. No speed gate from scoring or aggregation time.
