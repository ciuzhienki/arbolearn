# Does Averaging Beat a Tuned Checkpoint?

Use the [earlier checkpoint comparison](../../../../../../../measurements/samples.md) (`../summary.tsv`) for development only. A final checkpoint may be a weak reference. Compare one network obtained by averaging parameters and a policy that averages nine Q predictions to the strongest fixed checkpoint on the earlier data. Also test whether nine predictions improve on three. Keep every candidate on the same training trajectory.

## Fixed References

Within each task and loss, take the period-28 row with the highest mean return on the combined development panels among steps 512 through 1,536 at intervals of 128. Break exact ties in the displayed means in favor of the later step. Apply that step to every new seed. The choice uses exact evaluation on the previous 256 seeds. No validation samples or returns from the new panels enter any choice.

| Task | Huber | Ranking |
|---|---:|---:|
| CliffWalking | 1,152 | 1,408 |
| FrozenLake | 1,408 | 1,536 |
| Inventory | 512 | 512 |

## New Fits

Freeze this plan, the analysis, the local seed commitment, and the worker digest before collecting either panel. Draw four distinct bases from 10 trillion inclusive to 90 trillion exclusive on a grid of 10,000. Each panel uses a replay base and an initialization base with offsets 1 through 128. Keep the seed file separate and check only status and throughput until both panels finish. There is no external custodian.

Repeat the [single-network protocol](../single/protocol.md) on these two panels. Use Double DQN, width 127, Adam at 0.004, discount 0.95, a copy every 28 updates, and 1,536 shuffled sweeps. The Huber and ranking fits share initialization and replay. Record the same outputs. Evaluate only the spacing of 128 and the following readouts.

- `fixed` and `final` use the tuned step and step 1,536 respectively.
- `weights` uses one model with the mean parameters of the nine snapshots, rounded once to single precision.
- `two`, `three`, `five`, and `nine` use equally spaced snapshots including both endpoints 512 and 1,536. For example, `three` uses steps 512, 1,024, and 1,536.
- `late_three` uses steps 1,280, 1,408, and 1,536.

Average legal scores in double precision before selecting the first maximum in the recorded order. Use one evaluation per model on an uncached state. The number of forward passes describes the readout. The collection and offline scoring costs are separate. All fits run to the same endpoint even if a policy uses an earlier step. An application that stops at the fixed step could also save training work.

## Primary Comparisons

Use the exact 256-step discounted return averaged over all live starts. For Huber on each task compare `weights` to `fixed`, `nine` to `fixed`, and `nine` to `three`. Pool the 256 paired differences. Use two-sided normal intervals with a Bonferroni correction over the nine comparisons at family error 5%. Count an improvement only when the lower bound and both panel means are positive. A comparison whose interval contains zero provides no evidence of equivalence.

Count changes within 1e-10 of zero as ties. Report all wins and losses, changes of action relative to the nine-snapshot readout, and the decision metrics of the previous study. All other comparisons are descriptive, including the ranking objective and the three most recent snapshots. These panels test new replay and initialization seeds on the same tasks. They do not hold out states.
