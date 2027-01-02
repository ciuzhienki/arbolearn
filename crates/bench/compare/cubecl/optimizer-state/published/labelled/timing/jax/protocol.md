# A16 Comparison Rules

The [registered design](protocol.txt) and its [SHA-256](protocol.sha256) fix the workloads, sample order rule, and numerical checks. The text file preserves the original bytes, including punctuation. The [driver](../run.py) and the [review](agreement.py) verify that digest.

The unit of numerical agreement is one **complete pair**. For every f32 comparison the condition is

```text
abs(Burn - JAX) <= 0.000005 + 0.00005 * abs(JAX)
```

The [reference](../../../../../../training/control_metrics.py) sets both constants. Loss index zero is the value **before** update one. Checkpoint 33 contains the parameters **after** update 33. A parameter mismatch first seen there could have begun earlier. Each failure propagates to all later cumulative counts.

The [results](README.md) report accuracy and mean absolute error separately. Averaging over the 512 held-out rows can hide individual score differences. A seed can have identical accuracy and still fail the numerical comparison. Keep the failure when a later [arithmetic check](arithmetic/protocol.md) matches the two states more closely.
