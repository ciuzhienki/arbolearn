# Can a Clean Exit Break Repeated Falls?

The [local guard](../protocol.md) still had 371 severe reset outcomes at 96 calls on the two noisiest laws. In each case two primitives had 14 clean probes apiece. One never left the state safely. An exploratory replay identified 353 cases with just one other primitive that showed both a clean departure and zero falls. Use new histories to test this observation.

## Freeze the Rule

Keep Guard, including its decisions to spend on Adaptive. A primitive has a clean exit when a calibration draw or a separate probe leaves the current state without falling. Count a fall from any calibration draw, separate probe, or completed search visit during its first command. For each state, use the following decision after the original search.

1. Keep the original choice on Whole, on skills, and on primitives with an observed clean exit.
2. Otherwise, if exactly one primitive has a clean exit and zero observed falls, choose it.
3. Keep the original choice in every other case.

Call this rule Escape. It uses equality of observations, action identity, and fall flags. It receives no coordinates, intended motion probabilities, or additional calls. As a negative control, compute the same evidence and disable the substitution. Require the original action in every state with substitution disabled. Retain unchanged policies in all comparisons.

## Independent Panels

Use histories 1200 through 1295 and 1400 through 1495. Keep every [source condition, law, menu, search seed formula, and score](../../../protocol.md), with 12 offsets for each history. Each rule pays for eight calibration draws per primitive and state plus the same 96 or 768 calls per state. Pair each decision with Guard using the same history and random streams. Reuse identical libraries.

The primary check counts expected reset returns below −1,000 at 96 calls, pooling 70% intended motion and one third with equal weight. Require a lower count than Guard in both panels. Count unique history and offset pairs as well. Report cases that cross the threshold in each direction.

For the full grid and the two noisiest laws separately, report differences in mean return, completion, and probability of at least one fall over 64 steps. Report the uniform mean over all 37 starts and the reset at state 36. Include the five less noisy laws together and show individual laws, caps, and menus. Keep the previous tolerance of 1e-8 and average within each history before computing paired standard errors. A change in mean return or completion is a separate outcome from the severe count.
