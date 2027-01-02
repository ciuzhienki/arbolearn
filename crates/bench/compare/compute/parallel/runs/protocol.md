# Sharing Repeated Roots on Large Tables

## Question

Can one CPU thread reuse deterministic roots when the table has more than half as many states as requests? Compare the original library A with one candidate B chosen on separate synthetic inputs. Freeze B, both link orders, all input commitments, the solve count rule, and this protocol before confirmation. Keep the existing small-table shortcut and search settings fixed.

This engineering screen addresses the paired CPU builds and these workloads. It estimates sensitivity to trajectories and execution order on one teaching model and two individual machines. It provides no confidence level or result for concurrent callers, accelerators, or general recurrent models.

## Teacher and Application Control

Use the local teacher from the [distillation example](../../../../../burn/examples/distill.rs). Build the default slippery lake model, compute values at discount 0.97 and tolerance 1e-11 with at most 4,000 sweeps, and call `Table::from_mdp`. The 16 map states and 44 chance successors form a 60-state table. Use 32 visits, maximum depth one, and the remaining defaults. The teacher makes deterministic decisions in a random environment.

Use eight native task runners with consecutive seeds. Run `collect_batch` for 128 waves, preserving resets and the 100-step limit. Keep the first full report for each observed state in lane order. Search once for all missing live states. The resulting 11 labels supply the policy and value targets. Exclude feature encoding, target conversion, remote workers, training, and evaluation.

For the application control, `lookup`, search all 11 live states once at the start of every collection. Borrow full reports by state through the same batch interface. This requires a fixed model, search configuration, legal actions, and deterministic policy. Compare both teachers with this control. Report 352 visits and 1,024 action lookups per collection, plus any references needed to fill missing labels.

Record all roots in lane order. Count adjacent runs, distinct states, and solved roots separately per call, including the supplement. Compute work from the frozen source conditions. A solves every request. A copied output retains its visit counts, so those counts alone cannot measure B's work. Charge 32 visits per solved lake root. Even perfect sharing within calls would require at least 128 solves for the teacher. Expect the 11-solve lookup to win. A cache retained across collections could also remove those 11 solves on later uses.

## Additional Calls

Generate two 256-state tables per library with the same generator and two players. Every action has a positive prior and a deterministic successor. Reuse each table across layouts. Use a common shuffled state list throughout. Time `Table::search` including output construction. Use 32 actions except in the two narrow controls with four actions.

| Case | Rows | Visits | State Pattern |
| --- | ---: | ---: | --- |
| `one` | 64 | 32 | First ID repeated |
| `pairs` | 64 | 32 | 32 adjacent pairs |
| `cycle` | 64 | 32 | First 32 IDs repeated in order |
| `unique` | 64 | 32 and 2 | First 64 distinct IDs |
| `mask` | 64 | 32 | As in `one`, exclude slot zero only in the last row |
| `late` | 64 | 2 | First 32 IDs, then the first 31 again, then the 33rd |
| `rare` | 64 | 2 | Only the final pair repeats |
| `tiny` | 8 | 2 | Eight distinct IDs |
| `narrow8` | 8 | 2 | Eight distinct IDs |
| `narrow64` | 64 | 2 | 64 distinct IDs |

The last row of `late` first exceeds the half-batch threshold. Compare `pairs` with `cycle` to identify dependence on adjacency. The narrow controls test overhead with little other work.

## Checks and Scheduling

Run both binaries with `--check` on fixed synthetic inputs first. Compare nested reports, dense columns, and actions under ordinary, noisy, and individual budgets. Check repeated decisions against single roots through chance layers in both precisions at depths 1, 2, 5, and unrestricted. Vary seed and rollout seed bits. Finite rewards and terminal values force overflow in the second player's coordinate. Require original rows 18 and 36 on separate trials across eight-row blocks, and a bad root at row 63 to take precedence. Combine a fifth-visit overflow at row zero with a first-visit overflow at row eight. Require the smaller caller index even when both requests join the same block. Run these checks in both precisions.

Use eight paired panels. The first uses the example seeds 37 through 44. Derive other first seeds and all timing patterns as unsigned big-endian integers from the first eight bytes of SHA-256 of the raw panel key followed by ASCII `/batch-repeat/seeds` or `/batch-repeat/timing`. Reject overflow and overlapping seed intervals. Run `--panel FIRST_SEED PATTERN` once per panel and link order, with four panels starting each way. On Linux pin CPU 5 locally on x86-64 and CPU 2 on the AArch64 host. Use nice level 15 locally and 0 remotely. Use monotonic clocks in nanoseconds and record the system clock resolution. Record priority, loader, toolchain, and overall process costs. Keep every clock. Never retry timed panels.

Follow the [paired clock design](../menus/protocol.md#correctness-and-clocks). X is the first linked library and Y the second. Reverse the roles of A and B in the other build. For each case use X then Y once, followed by complementary pairs of 18-call blocks. Use one pair for 32 visits. At two visits use eight pairs for eight rows and two pairs for 64 rows to stabilize short controls. A set bit swaps X with Y in the first block in each pair. Start at bit zero for both lake cases and at bits 1 through 11 for the shuffled synthetic cases. Advance one bit per pair. Each role pays for one first use per case and 18 calls per pair, including eight main comparisons, eight controls, and two transition calls. This totals 571 calls per role per process and 9,136 per role per architecture.

Require agreement on every move, recommendation, visit count, probability, value, policy value, action value, environment transition, and final runner state. Compare real fields by bits within a host. Require both teachers to match lookup. Check fingerprints across processes and independently replay all trajectories from the 11 labels, seeds, and movement law. Stop interpretation on any discrepancy within a host. Across hosts require identical actions on the 11 live states, trajectories, supplements, synthetic roots, work, and report sizes. Report any difference in complete report fingerprints separately. Different floating point libraries can change real fields.

## Clocks

The original screen uses elapsed time through construction of the output. For the lake sum three consecutive intervals covering configuration, any initial searches, and runner setup, then collection including environment steps, then label completion including missing searches. Start every call with fresh runners and labels. Stop before verification and releasing the returned data. Separately time release of runners, lanes, labels, supplements, planner or lookup storage, and synthetic results after inspecting them. Verification can perturb this release time. Exclude audit data and disposal of shared model and table storage.

First use is the first call for that case in the process. Synthetic cases can share warmed tables. Warm comparisons sum the eight outside-quartet calls per role and pair on an existing table. Divide absolute savings by the measured number of main calls. For cold lake costs add model creation, value iteration, and that library's pack time to its first use. Charge the common model clocks once to each alternative. Exclude enumeration of live IDs. Both lake methods use fresh packs. The teacher runs first and lookup later in the same process. Cold estimates include initialization of the search workload. Process launch and independent machine startup lie outside them. Link reversal cannot remove effects of this fixed workload order.

## Decisions

Run the same eight panels independently on both machines. Report both sets of gates, including every failed control. Require each machine to pass a gate for a shared recommendation at that level. Keep a one-machine result local to the measured conditions. These are descriptive checks for a particular execution path, with no change to the default search rule. A failure on tiny controls alone warrants inspecting the cost of detecting a repeated state.

1. Apply the [original control, safety, and gain rules](../menus/protocol.md#descriptive-screening-rules) to all 13 cases before release. Require fewer solved roots on every panel for any gain. Require all controls, both safety checks in every case, and gains for the teacher and `one` to pass the warm screen. Report local gains and unresolved controls even on failure. Report first ratios in both orders, the median paired product, summed ratio, and absolute savings. A product can cancel a common multiplicative first-position penalty. Additive delays can remain.
2. For callers without their own cache, also require the full cold teacher B/A median at most 0.90 in each order and B faster in both orders on at least seven panels.
3. To recommend B over application caching, additionally require teacher B divided by lookup B below one by median in each order and below one in both orders on at least seven panels. Require this separately for cold and warm calls. Without both wins, restrict any benefit claim to callers without a cache.

Steps 2 and 3 include measured per-call release. Show those ratios with and without release, plus warm B/A on both bases. Compute decisions with exact ratios. Show the example seed interval separately.
