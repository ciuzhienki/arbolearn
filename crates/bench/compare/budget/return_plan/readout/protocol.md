# Does Halving Protect a Learned Backup?

The [previous cross](../cross/protocol.md) changed both the maximum visit requirement and the role of the prior in one step. This follow-up freezes both trees again. Inspect all original seeds and the two prior replications for diagnosis. Reserve 31,845,000 and 31,846,000 as the starts of two new 256-fit panels across Lake, Cliff, and Contracts. Keep the observation budget, 128 visits per nontrivial decision, calibration, prior, and scoring horizon unchanged. The new panels test a mechanism, not a tuned replacement.

## Four Ways to Read an Identical Search

For each ordinary and mixed tree require full root action coverage. Cross a restriction to actions tied at the largest root visit count with a change from Q to the standardized score used for final play. The score uses the stored prior and the scale of that very search. Roots here draw no Gumbel noise and have no proof bounds. Greedy Q tolerates a gap of 1e−9 and breaks ties by action ID, as before.

- Q uses all visited actions and greedy Q.
- V uses the visit leaders and greedy Q.
- R uses all actions and the mode of the improved policy.
- P plays the actual move. Check that it has the largest visit count and maximizes the standardized score among visit leaders. Check R against that score over all actions.

The Q-to-score change includes the prior, its scale, and tie handling. It does not change the priors used to allocate visits. A visit leader can have an equal-count rival. With complete policy returns, define the visit contribution as half of (V − Q) + (P − R), and the score contribution as half of (R − Q) + (P − V). They sum to P − Q. Subtract the ordinary contribution from the mixed one to split the previous play term.

## Report Every Policy

Save the full action strings and reset returns. Check all overlapping policies against the previous cross. Report paired means, standard errors and loss counts at a threshold of 1e−9. Also report the mean absolute contribution and the largest losses from removing either part of play. Identify which of the recorded failures a simpler rule would prevent and what new losses it would introduce. For the diagnostic Cliff seeds 31835145, 31843253, 31844052 and 31844001 retain visits, Q and prior at each root action, plus the readout scale and all choices.

A replacement would have to preserve mean return within two paired standard errors and avoid increasing either loss frequency or mean downside relative to ordinary P in **every** new task and panel. These are descriptive screens. Episodes sharing a fitted model do not count as independent fits.
