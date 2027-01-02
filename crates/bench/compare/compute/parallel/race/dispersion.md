# Error of a Single Training Target

This is an analytic follow-up after reading the results and the external reviews. It leaves the [original criteria](protocol.md) intact. Freeze this calculation before generating its table. Use every case, rate, and budget of the first calculation.

## Question and Controls

Averaging policy targets over hypothetical packets can hide large errors in each packet. For example, a split with one observation per action on Tied at rate 8 puts probability near 0.018 or 0.982 on the second action. The target is 0.5 and the mean error is zero, but the expected absolute error exceeds 0.48.

Compare the squared error of the second-action mass to the analytic target. Report both the absolute bias of the mean and the root mean square error. For two actions the absolute error equals total variation. Use two forms of the residual term. A supplied prior can be used directly when training with a loss linear in the label. With only a sampler, replace the prior term with a fresh one-hot label. Give the latter its own variance charge.

Use Split with the complete action set, Single with all B exponential scores in a packet, Batch with products of returns, and Short with a single accepted label or a fallback. For Single and Batch, integrate out the acceptance tickets conditional on the returns. Short uses the tickets to choose the schedule. It outputs one label. This difference is part of the comparison. Include a no-search target from the prior. Report predictions, consultations through the first success or exhaustion, surplus predictions, proposal draws, and length draws separately. Count the proposal for a fallback when drawing one action.

## Recurrence

At the start of a packet let X be the weight on the second action, I indicate that the next proposal is that action, and W its conditional success probability. For an attempt that fits,

```text
X = I W + (1 − W) X′.
```

The independent remainder X′ has the law at capacity B − K. At K = 0 it drops out. On overrun X equals the prior mass p. For k rows of one action, the first two moments of W are qᵏ and E[R²]ᵏ. For one exponential score they follow by using rates λ and 2λ. Thus

```text
E[X² | K=k] = E[I W²] + 2 E[I W (1−W)] E[X′] + E[(1−W)²] E[X′²].
```

Weight by the length law and include the overrun. Accumulate the second moment of the residual coefficient by multiplying by E[(1−W)²] on each fitting branch. A sampled prior adds this second moment times p(1−p) to the squared error. Check the new mean against the original recurrence and compare both moments to independent enumerations. No fit, blind gate or threshold change follows from these diagnostics.
