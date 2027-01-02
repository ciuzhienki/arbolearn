# Multiple Predictions from a Shared Tree

## Question

Does issuing two requests from one tree preserve decisions better than paying for two independently shuffled trees? Wider packets can reduce the number of sequential model calls. They also let search select a second path before seeing the first result. The [previous experiment](../forest/README.md) found opposite effects of splitting when charging for visits and when limiting new transitions.

This experiment uses [the existing allocator](../../../../../../docs/design/allocation.md#packet-semantics). A packet holds the current value estimates fixed. Pending requests still constrain the next selection. A blocked request returns to the root. Each completed visit updates the same tree. No second search, virtual reward, or copied prefix enters the shared arms.

## Arms

Use the [same simulator, path permutations, and tie priorities](../forest/protocol.md). Keep the zero tail, horizon 16, discount 0.97, and visit readout throughout. Use the following settings at 128 announced visits. Repeat with a ceiling of 32 new model transitions. Divide both limits equally for a split search and count each initial evaluation separately.

| Name | Trees | Visits per Packet | Input Rows per Call |
| --- | ---: | ---: | --- |
| Serial | 1 | 1 | All available |
| Pair | 1 | 2 | All available |
| Wide | 1 | 8 | All available |
| Limited | 1 | 8 | At most 32 |
| Split | 2 | 1 | All available |

Split uses Fresh from the preceding experiment. Its two trees run in sequence as in that experiment. Compare its prediction counts and returns directly. Its call count describes this implementation. It does not give a lower bound for an implementation that batches across independent trees.

Limited is a negative control on grouping model evaluations. A call limit must preserve the observed rewards, episode lengths, counts of visits and transitions, and all per-action evidence on common roots. It can change how many calls evaluation needs.

## Evaluation

Use two panels with base seeds 44,000,000 and 45,000,000. Follow the previous design of eight blocks per task, 32 starts per block, offsets of 100 per block and 10,000 for Pendulum, and one extra unit for evaluation. Run 32 simultaneous episode lanes. Keep the same starts across all arms. Use the first 128 of 512 random-policy observations from the block seed plus two. Draw the independent decision keys for these fixed observations from the seed plus three.

The primary comparison is Pair minus Serial in full-budget play on each task. Also measure Pair minus Split, Wide minus Serial, and the capped results. Record the fraction of starts with a worse return and the worst loss. Report paired means and standard errors across eight block means in each panel. A change exceeding two standard errors in the same direction in both panels warrants investigation. This threshold is descriptive. Small or inconsistent changes cannot establish statistical equivalence.

On each fixed observation log the action chosen, the native recommendation of the first tree, the two root readouts, the physical visits, and the pooled Q. Check the exact evidence for the grouping control. Report changes relative to Serial at the same ceiling. Compare completed visits, recurrent rows and calls, requests per call, and returns. With a ceiling, a difference can include an interruption before search finishes its announced schedule. Count stops explicitly. These are software work counts. Never infer hardware latency or throughput from them.

The outcomes cannot promote a new default. Retain all failures. Require evidence on a real learned model before using these results to choose an execution policy.
