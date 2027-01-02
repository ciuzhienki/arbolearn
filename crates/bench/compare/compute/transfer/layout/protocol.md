# Does Guard Assignment Reverse the Policy Ranking?

In the [preceding study](../matched/README.md#why-the-pilot-results-matter), Evidence gained on AE and lost on BE under different guard and slip laws. Test one explanation. Does Evidence beat Quarter when the rewarding routes occupy different zones and lose when both occupy one zone? There is one guard per stage. It protects one of two public zones.

## Paired Intervention

Keep the [anonymous source and target graphs](../protocol.md#histories-and-correspondence). Use the [frozen 48-stage policies](../../../../measurements/samples.md) (`../matched/development.tsv`) without fitting or selection. Both remember the last four revealed guard outcomes. Quarter gives the source estimate 25% weight with no exploration bonus. Evidence revises that weight and uses bonus 0.25. Keep the [scoring and update rules](../trust/protocol.md#decisions) and ties by ascending local route index. The only change is the public route to zone assignment used for scoring, interception, and learning guard behavior.

| Partition | First Zone | Second Zone | AE | BE |
|---|---|---|---|---|
| Original | AC and CD | BC and DE | Split | Together |
| Swapped | AC and DE | BC and CD | Together | Split |
| Control | AC and BC | CD and DE | Split | Split |

Each two-letter gate names its possible destinations. The primary swap exchanges CD and DE. The separate control exchanges CD and BC relative to the original. Keep the original local zone numbers, including the random root reversal. Each zone contains four routes. The guard assignment stays constant through a last-action slip. Only the environment knows the physical labels. Policies see a zone for every local route. They receive no reward map, guard probability, slip rate, or physical terminal identities in advance. Probe estimates, graph matches, source priors, and decision order stay fixed across partitions.

Both maps have two paying destinations with one route each. A and B pay during source training. AE and BE each retain one of them and add E. Within a history share the source attempts, source and target labels, probes, and eight tapes of 48 stages across both policies and all six conditions. Reset play counts and guard memory on every tape. Draw a fair public cue, guard roll, and slip roll per stage. The guard protects the cued zone with probability 0.78. The last action flips with probability 0.09. A miss pays −2, an intercepted delivery pays −1, and a free delivery pays 2.

## Costs and Commitments

There is no new tuning, practice, or development sample. Each history costs 72 source steps, 98 source probes, and 98 target probes shared across conditions. A prior fit saves 170 steps. The public zone is an input with no environmental step. Count three live steps and eight route scores per decision. Evidence also updates likelihoods. Report every setup and live call. There is no claim of equal arithmetic cost.

Use two independent 32-byte local draws. Each panel starts at the first six bytes read as a big-endian integer times 65536 and contains 384 consecutive seeds. Even seeds have the higher quality instructor. Require 192 histories per quality within each panel and no overlap with either panel or the three preceding studies. Stop and recommit upon collision.

- A uses `36049290e8c710f2efa7b279073aa922143e1b6ca9b20c5e3458320cf7fd9f03`.
- B uses `53e14719b6280d0f64f0c6475b1eea3b72f46902455f88ed07539552a197b942`.

Only the seeds are hidden, without an external custodian. Freeze this protocol, collector, and analysis before either panel. Use all 768 histories without early stopping, exclusion, or replacement. Until both panels finish inspect only status and elapsed time. An interrupted panel may restart unchanged. Treat subsequent changes as exploratory. Independently reconstruct all histories, zones, choices, rewards, and costs.

## Decisions

Let D be Evidence minus Quarter in return per stage, averaged across eight paired tapes within each history. Define the layout effect for each map as D for split routes minus D for routes together. Define the full interaction as the AE difference between original and swapped partitions minus the BE difference in that same order. This equals the sum of the two layout effects. Its half is their equal-weight average.

- Require the interaction and both layout effects to be positive to support a layout effect across maps. Require these three tests plus positive D on both split conditions and negative D on both together conditions to establish a reversal. Keep both primary decisions separate from the additional control. Require positive D on both control maps for the control check.
- Use simultaneous two-sided normal intervals for the nine means at error `0.025 / 9` each. Weight instructor qualities equally. The standard error is the square root of the sum of their sample variances divided by 1536. Require positive standard error, the entire interval, and each panel mean on the stated side of zero. Shared tapes stay paired in every contrast. Coverage assumes independent histories and adequate normal approximation.
- In each cell and instructor quality report a one-sided Clopper-Pearson upper bound at error `0.025 / 12` for the probability that Evidence loses more than 12 cumulative points averaged over eight tapes. The two Bonferroni families share a 5% error budget. Report severe tapes, worst losses, wins, ties, and losses descriptively. A history bound gives no single-game guarantee.

This tests the complete policy pair and this particular reassignment of both gates. It cannot separate trust from exploration or isolate the contribution of either exchanged gate. All policies remain experimental.

## Scope of the Comparison

The two primary partitions keep A and B apart. In both primary partitions, whenever the paying routes split, E also shares a zone with the old route that no longer pays. The control separates E from both old routes. A positive D on both control maps would show that sharing a zone with the obsolete route is unnecessary for gains in this setting. This control also groups the old routes together and changes two gates. It cannot identify a unique mechanism or prove that separating rewards suffices under other assignments. The assignment changes the opportunities to avoid interception. For example, a player choosing the opposite zone from the cue could avoid the guard with probability 0.78 given one sure delivery route in each zone. A player always delivering in the same zone would avoid it half the time on average. Report differences in delivery and free delivery rates to distinguish these payoffs. Only deliveries reveal guard outcomes, so two players facing identical cues and rolls can observe different histories. The interaction follows algebraically from the two layout effects and adds no independent sample.

## Protocol Review

The first implementation manifest had digest `b786b0573eda19250f06c07310b2d3a5798b89bfe6aed185fd8f7b3eac3877a1`. Before opening either panel, review added the control partition, extended the correction from seven to nine mean intervals and from eight to twelve rate bounds, and added delivery differences, update counts, and tests. The two draws stayed fixed.
