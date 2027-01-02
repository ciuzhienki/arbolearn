# Do Better Choices Survive a Change in Training Length?

The [first blind experiment](../protocol.md) evaluated a single endpoint at update 1,024. Use two more concealed panels to check whether the ranking effect persists, and whether decision quality on a small validation set helps choose a checkpoint. Freeze the three primary contrasts and evaluation rules before collecting.

## Resource Accounting

Use the same sampled Double DQN, three tasks, complete shuffled sweeps, legal action order, width 127, Adam rate 0.004, and discount 0.95. Compare Huber and the ranking auxiliary at fixed periods 14 and 28. Pair all arms on the same data and initialization. Save the online legal Q values at updates 512 through 1,536 every 128 steps, nine snapshots per fit. Save the unmodified Huber loss averaged over the preceding 112 updates including the current one. Train every fit to completion. There is no early stopping or tuning across arms.

Use two disjoint blocks of 128 seed triples. Generate six distinct bases on a grid of 10,000 from 10 billion inclusive to 90 billion exclusive. Add offsets 1 through 128. The first two streams control replay and model initialization. The third stream generates validation data. Commit the seeds locally by hash before training. Keep the seed file separate and inspect only diagnostics until both panels finish. This procedure has no external custodian. Use only offsets 1 through 4 from the previous development bases for local checks.

For each validation seed, sample eight independent transitions per legal state and action, 1,184 draws for CliffWalking, 352 for FrozenLake, and 440 for inventory. Reuse those draws for every candidate on that seed and task. Start a separate Python Random stream on the validation seed for each task. Draw in ascending physical state and action order, using the inverse cumulative distribution in model order. Estimate Q by 256 synchronous optimality backups from zeros using only these empirical transitions. Use those labels for selection. Training never sees the validation scores. All states occur in training, and only transition samples and seeds are held out. On the deterministic cliff eight draws convey the same information as one.

## Readouts

Compute all of the following within each fit. Share the same training and validation data and nine measurement points. Break selection ties by taking the latest checkpoint. Use the original legal order for action ties.

- **Final** takes the final snapshot. **Training** minimizes the late Huber loss.
- **Validation** minimizes unit Huber error between predicted and validation Q over all legal actions.
- **Regret** minimizes the average validation Q lost to choosing the greedy action instead of the best validation action. Weight live states equally.
- **Agreement** maximizes pairwise agreement with validation Q. Exclude validation differences within 1e-10. Give predicted ties half credit.
- **Average** takes a uniform arithmetic mean of each action's nine Q estimates before choosing. This is a table of predictions and can require nine evaluations per new state without caching. No network parameters are averaged.

Score each frozen policy by exact 256-step discounted return from a uniform live start, separately from the reset state. Use the true dynamics only for the final evaluation and the environment sampler. Keep every snapshot and failure. The time average is the arithmetic mean of the nine policy scores within a fit. It corresponds to a uniformly random checkpoint and differs from acting on averaged Q.

## Primary Contrasts

Test each of the following on all three tasks. Use paired changes in mean return within each seed and task. Treat differences within 1e-10 as ties. Report both panel means. Use two-sided normal intervals with a Bonferroni correction for nine tests. Require a positive pooled lower bound and positive changes in both panels to claim improvement. Other comparisons are descriptive.

1. Ranking versus Huber at period 28, averaging returns over the nine checkpoints.
2. Selection by validation regret versus validation Huber, within Huber at period 28.
3. Averaged Q versus the final policy, within Huber at period 28.

Check that increasing training length leaves earlier predictions intact. Compare update 1,024 with the first pair in the previous archive before generating new seeds. Record the feature-specific test binary and code checksums for reproducibility.
