# Scheduling a Learned Value Function

## Question and Scope

Can we save model launches or evaluations by completing a tree before predicting its state values? Use the [trained scalar network](training.md) on [Stations](../waves/world.md#stations) with fixed integer policy weights. Only those weights affect generation. A node's initial value first appears in the reverse pass. Thus all neural requests can share one batch even when ancestors and descendants are included. This would generally fail if the model also supplied the next prior, a transition, or an adaptive pruning decision.

Measure this special case on a CUDA device with 32 lanes per warp. No GPU training occurs. Keep the training bill, input construction, cache setup, and resident timing separate. The [independent decision study](../forecast/protocol.md) can evaluate improvement under new forecasts on many maps. This experiment measures hardware with fixed rules and reports decision quality descriptively.

## Paired Cells

Use two independently committed 256-bit panel keys. For each key derive one unseen map from the low 24 random bits of a hash in the reserved `0x72` prefix. Exclude all training maps, both feature tests, and the pilot maps 817 and 1974. Draw 1,024 distinct starts without replacement. Use their prefixes of 1, 64, and 1,024 at both 32 and 128 transitions per root with identical root keys. Capture both panels before reading scores or clocks.

For the [recursive rule](../segments/README.md), fix `C = 0.25` throughout. Generation uses one block per root. Each model request uses one warp with four hidden units per lane. A second search kernel propagates the values and selects an action. Count the actual live rows, each model launch, and each host read.

| Method | Prediction Schedule | Network Rows per Decision Batch |
| --- | --- | --- |
| Credit | One launch per slot across all roots | All nodes |
| Depth | One masked launch per bounded depth including zero | All nodes |
| Tree | One launch for all slots | All nodes |
| Unique | One launch, atomic claims by state | Distinct reached states |
| Table | Refresh before every batch | 8,192 |
| Cached | Read the unchanged cache | 0 after refresh |

Depth visits all slots on every launch and evaluates only those in the current layer. It does not measure packing nonempty rows. Table includes an extra sink slot that never calls the network. No tested recursive tree can reach the sink. Unique uses a fresh unsigned epoch and rejects overflow. Only the first warp to claim a state writes its value. A later kernel reads completed writes. The two caches use disjoint storage.

Compare a full single-step Bellman decision, `argmax_a [r + V(child)]` with discount one and first action breaking ties. It always pays 32 transitions. One predicts 32 rows per root in the selection kernel. Successors predicts each distinct successor once. Refill predicts the entire table before lookup, and Lookup reuses the frozen table. Validate every score. One, Successors, and Refill include all prediction work after public inputs are ready.

Report T16 and T4 with Tracking and the standardized transform, plus both flat controls from [the table study](../waves/protocol.md). These use resident host-generated values uploaded before timing. Keep them with Cached and Lookup. Include the initial direct prior, recursive play with local forecasts, and integer DP as decision references. The CPU runs one worker. Its online Bellman measurement includes inference. Its isolated model projections use lists of requested states from a completed CPU tree. They exclude search and follow a fixed order. They do not estimate complete online latency.

## Primary Tests

Time through the synchronous action transfer on each call. Synchronize the two independent refresh operations explicitly and include each in the randomized order. Use one warm pair and 16 measured forward and reverse pairs per panel. Form the ratio of opposing time sums within each pair. Compare Tree with Credit, Tree with Depth, Unique with Tree, and Successors with One. The first two keep the number of prediction rows fixed. The others change that count while preserving the deterministic mathematical answer.

One and Successors ignore the nominal transition budget. The two budget labels repeat each of three loads at different positions with separate order streams. For one root both pay for all 32 successors. Keep both rows in the correction. Repeated rows and prefixes cannot enlarge the independent sample of maps.

For each of six shapes and four comparisons, take the 7th and 26th ordered ratios among 32 groups. Require the upper bound below 0.90, each panel median below 1, and no action changes among both GPU methods and the CPU reference. Under independent continuous sign observations the simultaneous error bound is below 0.013 as in [the timing protocol](../waves/protocol.md). Shared maps, clocks, and temperatures limit that interpretation. No inference about other GPUs or other games follows from these thresholds.

## Accuracy and Cost

Before timing, clear results and initialize all required predictions independently. Check every reached slot, the complete cache for full refreshes, and the claim set for each deduplicated run. The CPU accumulates the final dot product in binary64 order by hidden unit. Warp reduction changes its order, so agreement after binary32 rounding is empirical. Require maximum absolute errors at most 1e−6 for neural values and first-step scores, 1e−5 for propagated nodes, and 1e−4 for root outputs. Compare integer schedules exactly. Retain all changes in action even if both true returns match. Check repeatability on every call.

Clock reading and decoding the weights once per process. Report this clock once even though it is repeated in each cell. Measure the recursive and Bellman workspace constructors with fences, including any context setup. In addition, after those calls, separately time allocating, staging, transferring, and fencing a fresh pair of weight and feature arrays. This last probe excludes packing on the host and overlaps in scope with the constructors. Do not add it a second time. The fixed tree and flat controls use values prepared in the CPU table. They pay for that preparation when assessing a fresh map.

Measure median wall time, roots per second, transitions per second, active model batch, named bytes, transfer size, refresh cost, and measured alternatives to repeated cache use. Compare integrated full refresh with reuse after paying once at 1, 10, and 100 batches. Keep preparation and the cost of a cold map explicit. Compute optimal hit rates, exact regret, severe losses of at least four ticks, and worst changes against T4 and T16. All use true optimal continuation after the chosen action.

Profile the ten recursive and Bellman methods separately on panel A with 128 transitions at 1 and 1,024 roots. Run each in a fresh process for at least 2.6 seconds after warmup. Count lookup setup separately. Poll `nvidia-smi` every 100 ms and exclude the first second for power and utilization. Keep all samples in the measured interval for peak memory and report the prelaunch reading. Keep a peak as a lower bound. Neither utilization nor energy readings can isolate this process from other users of the card.

Do not promote a search rule on these workloads. For the Bellman methods compare all 32 action scores and the selected index. For each recursive method independently verify that the device action is the first maximum of its device posterior. Test the separate refresh after clearing all caches. Test each deduplicating method with an invalid full table and verify that the full table remains invalid.

A successful schedule may advance as an experiment for a value-only network with an independently available policy and a fixed model during planning.
