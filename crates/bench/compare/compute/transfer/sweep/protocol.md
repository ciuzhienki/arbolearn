# Skipping Unchanged Bellman Backups

This is a small engineering screen before considering a library change. The candidate must keep synchronous iteration exactly, including the continuation, the stopping sweep, the residual check after reaching the limit, the first maximizing action, and any error. We expect large savings on sparse waves of change. A nearly stationary graph can still have all its values changing. The extra graph and bookkeeping may lose on those models.

## Candidate

Use an isolated source copy. Start from zero and keep the original validation, row backup, and dense sweep. After each accepted dense sweep compare old and new values by their binary64 bits. Defer the reverse graph if all live states changed or only the final residual check remains. Otherwise use the existing predecessor lists, which follow all legal actions and skip zero effective discounts and terminal successors.

If the changed states have at least as many incoming pairs as there are live states, run a dense sweep again. Otherwise mark the union of their parents, remove duplicates, and visit in ascending state order. Use the same frozen continuation through the whole sweep. Only after the ordinary stopping check, commit the changed coordinates. Retain actions for skipped rows. No graph persists between solves. No tolerance other than the solver's original stop is used for invalidation.

Check every measured case against native `Mdp::value_iteration`. Also check small models with signed zeros, delayed reactivation, tied choices, multiple links to a single child, a zero effective discount, a terminal, and an overflow during the final check. Compare bit patterns even for signed zeros. Test several non-greedy rules against `Mdp::iterate`. Abort on a difference. Measure graph construction, storage, and temporary working memory. Report an independent compact representation using 64-bit offsets and parent indices.

## Fixed Inputs

Use the chains and mixing laws of the [schedule example](../../../../../bench/examples/priorities.rs). Test terminal-reward chains of 128 and 512 states at discount one, the 128-state retry chain with 15% self-loops and discount 0.98, and mixing on 32 states with 8 or 32 outcomes at discount 0.65. Include both standard [slippery lakes](../../../../../envs/src/grid.rs) at discount 0.95. Add two synthetic controls of 256 live states plus a terminal at discount 0.99. One live state can earn 0.01 on a self-loop. Each other state can cash out for one. In Islands the states are disconnected. In Ring every live state can also take a dominated edge paying −5 to the next state around the ring. The extra links force one strongly connected component while preserving a small region of changing values.

Use sweep limits 1, 4, and 4,096 and tolerance 1e−10. The third control is `Mdp::topological_iteration` with the same numeric limit per cyclic component and a greedy rule. It returns a continuation without computing a full table of final actions. Its order, depth, and stopping semantics differ. Treat this timing as a reference only.

## Timing

Build once with rustc. Use one local CPU and include each solver's initialization, index, final check, and result destruction. Exclude model construction, result verification, and detailed cost counters. Warm every cell once. Run each of the six method orders twice. For a cell with n live states, effective fanout f, and limit h, time `max(1, 32768 / (n f h))` whole calls per sample, rounding down. Count f as the number of outcomes per action in the mixing or retry case, three for lake, and one elsewhere.

Report paired native to candidate time ratios, the median in each six-order block, and the range over the twelve paired samples. This is a deterministic timing screen on a shared host. The order blocks reuse one process. They are not independent training seeds or a basis for population confidence claims. Do not tune or switch algorithms across cases. Advance to a second architecture only for a repeatable gain above 20% at full depth on a cyclic control. Report every regression, especially short budgets, lakes, and dense mixing. A chain-only win does not justify any default change.
