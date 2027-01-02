# Ask a Simulator Only When the Search Changes Its Mind

Fix this protocol before running either new block. The [depth experiment](tail.md) found cases where both capped and unrestricted search abandoned a better early move. The primary question is whether fresh simulator draws can protect the original recommendation while retaining useful switches. Keep the search, proposer and fit sizes fixed. No result changes a default.

## One Search and an Optional Two-Action Root

1. Use the [menu and prior fits](README.md) with risk 0.1. A singleton supplies all four actions directly, with no tree or simulator work.
2. Otherwise begin a 128-visit halving search with the whole menu. Record the action after eight visits, then finish the same tree. Call these actions prefix and full. The prefix is part of the 128 visits.
3. On the completed tree also record the visited action maximizing `row.greedy`, preferring the smaller original action slot on a tie. This [replay](../../../../src/search/_outcome/_explain.rs) takes the best visited continuation at decisions, averages covered chance outcomes and retains the leaf predictions. The audit helper constructs a fitted-model reference for decomposition. Neither its reference values nor true returns enter this ranking. The greedy action can differ from both earlier actions.
4. If prefix equals full, keep that action without simulation, even when greedy differs. Otherwise create one depth-one [sampled search](../../../../src/sampled/_tree.rs) with two fixed slots, prefix first. Force 16 complete rounds in slot order, with fresh outcomes and separate per-slot seeds. Read the empirical means at 1, 2, 4, 8 and 16 visits **per slot**, all on the same tree. The primary decision takes the winner at 16. With equal visits the larger reported mean wins, and an exact tie keeps the prefix.
5. Only after committing the actions, report each one's regret against the true optimal continuation and its value under the separately fitted verifier. The online rule never reads these labels. Run all four actions through the same scoring functions.

Use the [existing simulator](../../../../examples/budget/adaptation/rollouts.rs). A grid draw takes one fresh environment step and applies the frozen critic at the successor using the actual reward and discount. A Contracts draw takes the commitment step and the following payment step, then samples a Bernoulli outcome at the observed payment rate. A success is worth `gamma / (1 - gamma)`, with task discount 0.9. Repeating this draw evaluates a fixed contract in expectation. The grid draws still share critic error. Both settings require simulator access, which can be unavailable in deployment.

Charge the model one initial prediction per non-singleton and record actual recurrent rows separately at 8 and 128 visits. On a disagreement the extra work is 32 independent sampled visits, hence 32 simulator steps on either grid or 64 steps and 32 Bernoulli draws on Contracts. The simulator, model and verifier have different costs. The verifier is already fitted for analysis on all roots and never supplies a simulator draw. Record its use for the diagnostic alternative separately. Fitting, replay, logging and CPU time are outside the row and simulator counts. The five nested reads cost no additional draws.

## Frozen Splits and Comparisons

Use discovery block 0 and replication block 1. Number FrozenLake, CliffWalking and Contracts from 0 through 2. For each block and task fit streams 0 through 31. Set the base to `0x636f_6e66_0000_0000 + block * 10000000 + task * 1000000 + stream * 4096`. Fit trust at offsets 0–63 and the menu at 256–382. Use each test offset 0–127 at `eval_seed = base + 1024 + offset`. Set bit 63 of the evaluation seed for the separate sampled tree, even when the draw seed will go unused. Use the same rules in both blocks without selecting a sample count from the first block.

Report the 16-draw decision's paired mean regret difference against full and against prefix and its worst positive loss against each. Include every root. Average within a fit before computing the mean and one standard error over its 32 fit differences per task and block. Count wins, ties and losses at tolerance `1e-9`. Count draws and model work unconditionally and on disagreements. Keep the largest failures even when the mean improves. Report both blocks separately. Treat an improvement as repeatable only when the upper end of the two-standard-error range is negative in both blocks for the same task and contrast. These are descriptive checks with multiple tasks and contrasts.

As secondary comparisons, accept the switch only if greedy supports full, or only if the independent verifier strictly prefers full. Otherwise keep the prefix. Report the shorter sampled prefixes as sensitivity checks. Compare with random switching at the same frequency within each fit. If there are `D` disagreements and the rule chooses full on `K`, the expected change from prefix is `K/D` times the sum of full minus prefix regret on disagreements, divided by all 128 roots. With no disagreements the change is zero. The sampled tree updates its means incrementally. On Contracts, separately check how often equal success counts have slightly different floating-point means and would change a tie decision. Do not use this diagnostic to select actions.

## Output and Replay

The [experiment](../../../../examples/budget/adaptation/confirm.rs) emits both headers once. In block, task, stream and offset order, each of 24,576 roots emits one root record. Only disagreements between prefix and full emit five subsequent pair records. The four action fields are original action slots. Visits, recurrent rows and depth without a prefix refer to the complete model search. Draw counts are per arm. Simulator steps and Bernoulli draws include both arms.

```text
confirm_root,block,task,stream,offset,fit_seed,eval_seed,draw_seed,width,prefix_visits,prefix_rows,prefix_depth,visits,rows,depth,prefix,full,greedy,winner,prefix_regret,full_regret,greedy_regret,winner_regret,prefix_verifier,full_verifier,greedy_verifier,winner_verifier,prefix_draws,full_draws,sim_steps,bernoulli
confirm_pair,block,task,stream,offset,n,prefix_mean,full_mean,winner
```

Keep every disagreement across the four action slots, including tied returns. The index stores the block, task, stream, offset, four actions, full minus prefix regret and winner minus full regret. Replay refits each represented stream and regenerates the same simulator seeds.

```sh
cargo test --locked --release --example budget confirm_ -- --test-threads=1
cargo test --locked --release --example budget confirm_draw_panel -- --ignored --nocapture --test-threads=1 > target/confirm.log
cargo test --locked --release --example budget replay_confirm_disagreements -- --ignored --test-threads=1
```
