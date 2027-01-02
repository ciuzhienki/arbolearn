# Exact Ties in the Stability Window

This diagnostic follows a numerical discrepancy in a synthetic check, after the [main protocol](protocol.md) was fixed. Its comparisons are descriptive. They cannot replace the primary results.

If three successive probes reverse 23, 13, and 21 of 66 pairs, reversing 19 at the next probe exactly equals their average. Dividing each count by 66 before adding gives an earlier mean of 0.28787878787878785. The new fraction rounds to 0.2878787878787879. Strict floating-point comparison restarts the window.

In a private copy of the worker, recover the previous total number of reversals by rounding the sum of the fractions times the fixed count of legal pairs. Reject any discrepancy from an integer above 1e-9. Compare the current reversal count times the number of earlier comparisons with that total by integer arithmetic. The Python audit accumulates integers directly. Check that only exact ties changed the predicate.

In both blind panels, identify every pair of fits for which the change affects a final window. Include all budgets, losses, and tasks. Replay each such pair once on the same architecture with the same training data and frozen coefficient tables. Require bitwise agreement of all other readouts. For stability and its exchanged control, compare the entire trace of incoming and retained mass. When the final window length agrees, require unchanged projections and Q values too.

A stable window always gives equal weights to its retained suffix. For suffixes of two, three, five, seven, or nine checkpoints use the matching archived average as an independent check. For a single checkpoint use the final model. Also reuse an existing matching window if available. Retain only otherwise unavailable Q values, quality checks, and parameter projections as additional observations. Bind each record to its panel, pair, side, task, objective, horizon, and readout. Recompute returns and projections offline. Count policy changes, wins, losses, and worst changes against the original implementation. Leave the primary worker and thresholds unchanged.
