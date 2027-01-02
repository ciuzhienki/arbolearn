# Do Last Packet Effects Transfer to a Learned Transition Model?

The [deterministic experiment](../../auxiliary/packets/ceiling/protocol.md) narrowed a packet when the tree ran low on free nodes. It helped some schedules and had little effect on others. Does the same rule change recommendations and improve return when an empirical model supplies probabilities and leaf values?

## Freeze the Comparison

Use the 32-cluster branch of the [model error study](../budget-protocol.md). Keep CartPole and discrete Pendulum with position, short history and full observations. For each of two new panels use eight independent blocks per task. Use base seeds 48,000,000 and 49,000,000 with the same task and block offsets. Each block collects 4,096 training transitions. Fit the standardized representation and empirical transition model only on these data. Retain the same three warm sweeps, discount 0.97, observed legal actions, and zero root noise for all searches. Compute the converged policy only for diagnostics.

At each of the 32 roots request 128 visits under sequential halving and root spill. Compare widths one, two and four within a tree, with no physical batch limit. Use either a ceiling of 33 nodes including the root or no ceiling. Compare two builds differing only in the scheduling of a fresh, drained model planner. In the candidate, limit a parallel request to the free node count with a minimum of one. Leave serial scheduling, checkpointing, and the shared drivers unchanged. A full tree can still use existing nodes.

Retain the serial and uncapped controls from both builds. Require byte-identical rows for these controls, and for the same implementation under repeated execution when checked. Track visits and inference work separately. A known transition, a cached terminal outcome, and a chance node need not cost the same number of predictions.

## Endpoints

The primary comparison is candidate minus original real return under the ceiling, by task, view, and width. Deploy each frozen table on all 32 paired environment starts per block. Keep all failures, changes to individual returns and worst losses. Compute the mean and standard error across the eight paired block means. Report whether both panels show a change of the same sign beyond twice their standard errors. This descriptive screen makes no correction for multiple comparisons.

Compare recommendations to serial planning and to the converged values under the learned model. Report disagreement, ties in the highest visit counts, work and action gaps. Use the same roots for both versions. These diagnostics distinguish divergence in planning from errors in the transition model. A smaller gap within the model need not improve deployment.

The result can motivate a change for the affected class of planners. Require separate evidence on cached searches, cancelled requests and partially observed tasks. Avoid changing the shared packet limit on the strength of any one task. Do not infer time savings from software work counts.
