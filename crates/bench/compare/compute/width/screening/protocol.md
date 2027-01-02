# Local bounds for synchronous value iteration

### Decision before measurement

Check whether a delayed bound on the score of each challenger can remove substantial work in a complete solve, including a large periodic model where the [previous implementation](../rivals/README.md) failed. Test an explicit method, `Mdp::screened_value_iteration`. Leave `Mdp::value_iteration` available as the fixed reference. This study changes no search or training objective.

Compare five arms. A and E call the unchanged dense rule on the same model as B, the proposed method. C forces a complete scan even when B could skip. D uses the global maximum change even when a local one is available. Both controls keep setup, the rounding margin and the winning interval. They add a branch through `black_box`, so those contrasts also include code layout and branching. Count B separately. Match every branch and compare every output bit with A and an independent synchronous loop using public action scores. The [development tests](../sweeps/differential.rs) also cover invalid inputs and errors. Earlier topological methods use different stopping semantics. Only methods returning the same synchronous continuation, action order, residual, sweep count and errors qualify here.

The first development attempt paid too much for narrow rows. The second still lost time on short dispatch problems. Fix the third before collecting new groups. Skip inspection unless more than two competitors per state remain on average. Let nine full checks precede inspection, with room for a further check. This caps the extra law inspection at 10% of dense outcome reads, with no comparable promise for time. Development used small fixed seeds and constructed boundary cases. No more tuning on these panels.

### Independent groups

Use [HW1 and HW4](../../../../measurements/hardware.md), each with one pinned logical CPU, the same two panels and 40 new seed groups per panel. A seed came from two local commitments to the ASCII lowercase hex encodings of 32 random bytes. There is no external custodian. Hash `screening:v1:<panel>:<salt>:<index>` with SHA-256, then read the first eight bytes as an unsigned little-endian integer. Use decimal indices 0 through 39. Reject collisions. Commitments for a and b are respectively `dbd202d0ea6ab8c5de7f1d536d1871856ffaa5978e763cbcacf2b9e07908ef9d` and `b21e2455c3b4f27b58fbb84a796bcbbf504d3a632502be2628326f17de7ed4e5`. The source inventory digest from [the builder](build.py) is `76dcc758881be8ddc7865fe46541d10a434cd2a1589685f3cfd84e026a2eecea`.

Keep the [nine prior workloads](../rivals/protocol.md#controls-and-inputs), including early convergence after one accepted update, the dominant ties and the extreme dominated order. Use the following deliberate challenges. The first three share dynamics within a group. Only the first physical model family is new here. These are simulations, with no field calibration.

| Case | Input | Limit |
|---|---|---:|
| storage | 24 periods and 17 charge levels. Target at most four levels away, 90% efficiency in each direction, stochastic leakage, higher evening price and a small empty reserve penalty | 96 |
| shuffled | Same task after permuting state indices, disrupting local successor intervals | 96 |
| variable | Same task with half continuation on reaching empty | 96 |
| thin | 32 independent deterministic self loops. Only one has alternatives | 1,024 |
| cutoff | 16 actions, one pays one and the rest zero, on each loop | 10 |
| late | 16 identical actions paying one. Tolerance 0.4 gives nine accepted sweeps and inspection without a shortcut | 1,024 |
| offset | As in cutoff with an extra 2⁴⁸ on the final loop. This defeats a global magnitude bound | 1,024 |

Use discount 0.9 and tolerance 1e−12 unless specified. Shuffle cases using the group seed. Warm every distinct solver once per case. Rotate the orders `abecd`, `bcade`, `cdbea`, `decab` and `eadbc` by index, offset by one on panel b. Append the reverse. Each timed interval includes solver validation, allocation, setup, all updates, the final check and release. Include 8 solves per interval for dispatch and thin, 16 for loose, two, late and cutoff, one otherwise. Exclude compilation, model construction, fitting, calibration, warmup, controls for correctness and replay. Keep these costs in whole-process accounting and retain fitting counts. Preserve all samples. A failed run requires a disclosed explanation. A mismatch in a deterministic field blocks acceptance. No performance-based extension or exclusion.

### Gates

Use a group as one observation. Sum both intervals per arm. Divide B by the mean of A and E, by C, and by D. Also divide E by A. For each ratio report medians and ranks 9 and 32 out of 40. Over 256 comparisons the two-sided binomial union bound is below 0.047 under independent stable groups. The machines and panels give separate checks. Timing correlations may weaken coverage. Report successive medians over ten groups, the worst ratio and counts at or above 1.10. A reversal in a block or a repeat interval excluding one weakens any speed claim for that cell.

Require upper endpoints below 0.90 against both A/E and C for fitted inventory, the lake and the periodic inventory on both panels and machines for a recommendation on these workloads. Require the same for an independent extension to storage. Test locality with B/D below 0.90 on the periodic task. A general default additionally requires upper endpoints against A/E at most 1.10 everywhere. Crossing a threshold is inconclusive. Report individual conditions even if the broader gate fails. For an explicit option require complete equality, a credible numerical bound, fallback on unavailable storage, and a replicated saving on at least one applicable workload. Include adverse results and the 48 bytes per state on the measured targets.
