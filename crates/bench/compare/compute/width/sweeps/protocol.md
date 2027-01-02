# Charging a Single Synchronous Bellman Update

## Decision and Scope

Can the public greedy solution be accelerated without changing a single output bit? The candidate compares the previous losing actions' upper bound with recomputed winners in each state. It must return the exact same continuation, first action in legal order, accepted sweep count, and final residual as the production method. Even one mismatch, including a `NonFinite` error or signed zero, stops consideration. A stable action choice alone cannot stop a value update. The argument only covers scalar `Mdp::value_iteration` under IEEE binary64 with round-to-nearest, gradual underflow, a correctly rounded fused multiply-add, and the existing production score reduction. It excludes fast math, new score kernels, asynchronous updates, and mixed decisions.

The original private pilot used one winner on one world per task to identify the opportunity. This study retains all tied winners as an interval and uses entirely new random draws. It tests an exact implementation change and has no trained controller. The proposed patch and all inputs are locked before collection, including a SHA-256 commitment (ASCII hex salt without a newline) to two local salts. Start from `ae478d1` and require exact dependency fingerprints even when the rest of the tree changes. There is no external timestamp or independent salt custodian. No pilot times enter the test.

## Methods

Use identical optimization flags and tasks for the production and patched libraries. The original first sweep stays intact. When a first sweep has been accepted, a later capture and check both fit the limit, gamma is positive, and a state has at least two actions, inspect legal laws once. Under numerical headroom, allocate a bound and one extra legal index per state. A capture computes a full row. On a following update recompute the saved interval. Omit outside scores only on strict inequality with the outward-rounded ceiling. Include zero increments for task discounts below one. Preserve signed drift with a common discount and no terminal. If headroom is exhausted, evaluate every remaining score. A separate derivation bounds actual floating errors and explains the fallbacks.

Charge the original and candidate from the public method call through dropping the result, including validation, allocation, all sweeps, the final residual and recommendations, and memory release. Model construction, empirical fitting, program startup, output, and independent checks are outside both clocks. The model is supplied and shared logically. Rebuilding the model or collecting samples per deployment would dilute a speedup. Charge every call to `Mdp::score` and every passed outcome separately using an instrumented copy after timing. Count the extra inspection by legal laws and outcomes. These are input counts, including any use of the exact accumulator. Internal retries are included in time and excluded from input counts. The original method evaluates each legal law on every sweep. Memory growth is two binary64-sized words per state on 64-bit targets including terminal states, plus a vector header, a few scalars, and allocator bookkeeping.

## Locked Cases

For each of two panels use 32 independent seed groups. Derive one 64-bit little-endian seed from the first eight bytes of SHA-256 of the ASCII string `sweep:v1:<panel>:<salt>:<index>`. The salt is 32 random bytes written as 64 lowercase hex digits. Panel is a or b. Index is decimal 0 through 31. Reject duplicate group seeds before running. Cases within a group share random inputs by construction. The earlier pilot used a different seed. Run every predefined case, without a stopping choice based on observed times.

Use the existing width generators. The 8 by 8 slippery lake is one fixed physical model. Inventory has 24 states and 24 actions, and dispatch has eight starts, three subsequent layers of 48 destinations, and one terminal. For each, test the physical model and a fitted model with 16 independent draws per legal action. Repeating a fixed lake changes timing and the fit, not the physical task. Default parameters are gamma 0.9, tolerance 1e-12, and limit 1024. Use two solves per timed interval unless listed otherwise.

| Cases | Model and Modification | Solves per Interval |
|---|---|---:|
| lake, lake16 | Physical and fitted lake | 2 |
| stock, stock16 | Physical and fitted inventory | 1 |
| dispatch, dispatch16 | Physical and fitted dispatch | 8 |
| one, two, three | Same fitted inventory, limits 1, 2, and 3 | 16 |
| zero | Same fitted inventory, gamma 0 | 16 |
| unit | Same fitted inventory, gamma 1, tolerance 0, limit 32 | 4 |
| variable | Same physical inventory, task discounts cycling through 0, 0.5, and 1 by state and action | 2 |
| all2, all32 | Ring with constant return 1 for every action at widths 2 and 32 | 4, 1 |
| pair, split | Ring with two equal maxima adjacent or at opposite ends of width 32 | 1 |
| offset | Ring of width 32 with a common 2^48 offset and small score differences | 1 |
| aa | Two uses of the same original solver on fitted inventory | 1 |

Ring tasks have 32 states, one deterministic cyclic successor per state, and returns 0 on other actions before the offset. For offset only the first action gets a unit bonus. The all2, all32, and split rows intentionally leave few opportunities for the interval. The fourth residual evaluation is the last possible one at limit 3. These cases are predeclared downside probes. A description of the task generator, including each modification, is frozen with the code.

Dispatch also has a deployment reference. Time the original topological iteration with deterministic maximizing backups and the same tolerance and limit, including one greedy all-state readout at the resulting continuation. Assert equal actions and continuation bits on these acyclic inputs. The schedule, update counts, and convergence contract differ. This supplementary comparison cannot substitute for the main synchronous reference. No optimality among alternative numerical methods is claimed.

## Collection

Use one isolated CPU on [HW1](../../../../measurements/hardware.md) and record CPU, OS, binary hashes, compiler, affinity, simultaneous tasks, and load. Warm each method with one solve outside the clock on the same model. The A/A case times the original twice, keeping trial outputs for integrity only. Use one ABBA or BAAB block per group and case. Balance initial order by index parity, reversing between panels. Shuffle case order deterministically from the group seed. Retain all four elapsed times. Measure the deployment reference separately after the synchronous clocks. Process ordinary, candidate, and counted outputs plus an independent synchronous replay using legal enumeration and `action_value`. Preserve the dense order, residual check before accepting, all action IDs, and all binary64 representations. A disagreement aborts the study. Confirm the same non-clock fields in an independently compiled x86-64 run. That replay does not measure cross-host speed.

No post-hoc timing exclusions or substitutions. Preserve partial output and error context on failure, and do not interpret a failed panel as passing. A repeat requires a documented infrastructure or integrity explanation, both records retained, and an explicit scope note. Archive raw records separately with the build and collection environment.

## Gates and Interpretation

Use a paired cost ratio, candidate elapsed divided by original elapsed in the same block. Each method contributes its two intervals. Report median, ratio of total times, worst paired ratio, input counts with and without inspection, and mass of slowing groups. In each of the 18 cases per panel, use the seventh through twenty-sixth sorted ratios of 32 as a simultaneous median interval. Under independent draws of groups from a stable timing distribution the two-sided tail for one interval is bounded by 2 times the binomial probability of at most six successes out of 32 fair trials. A union bound across 36 intervals is below 0.05. Equal values are conservative. Repeated timings on one host may be dependent and identical physical tasks do not add environmental evidence. Show the medians of four successive eight-group blocks and both starting orders as sensitivity checks. A timing conclusion is uncertain if any block reverses the direction of a claimed speedup or if an A/A interval excludes one. Treat host-wide and nonparametric interpretations accordingly.

First require exact equivalence on all inputs and targeted differential tests. Support for the long cyclic cases requires the upper ratio below 0.90 in both panels for each of lake, lake16, stock, and stock16. State any passing tasks separately. A generally favorable timing screen additionally requires the upper ratio at most 1.10 in all remaining non-A/A cases on both panels. Quantify raw slowdowns even inside this tolerance. Excess above 1.10 with the lower endpoint above 1.10 is evidence of a material tradeoff. An interval merely crossing a threshold is inconclusive. Report short, tied, high-offset, dispatch, variable-discount, and gamma-one limitations regardless of the long cases. This is a pre-integration screen, not permission to change production or a claim about all hardware.
