# One Live Successor

This diagnostic follows the [one-row projection check](../single/README.md). Development runs on both processors exposed the example before this protocol was written. The final program adds checks for the same observations. Its first local run also preceded this description. There is no random sample, tuned choice, or independent blind panel. Do not estimate failure rates or make timing claims from these inputs.

## Construction

Use one CPU thread, binary32 and a 3 by 2 by 2 ReLU network. Set `e = 2^-23` and `H = 2^-51`. The special input is `[1, (1 + e) / 16, 0]`. Its first hidden unit computes `1/16 + ((1 + e) / 16) * (e - 1)`. The exact sum is twice H. Rounding the product first gives zero after addition. Both results survive ReLU. Action 0 always scores H. Action 1 reads the first hidden coordinate plus a bias.

Calibrate the first Adam displacement, c, on a zero input with action 1, zero bias, terminal reward 2, and rate 0.125. Train a fresh model for one step with the same row and initial bias equal to minus c. The Huber slope is unchanged. Check that only that bias moved and it reached zero. The frozen target still has the original negative bias. Copy targets every three steps. Use discount one and the first maximum in legal order.

## Contrasts

Use ordinary DQN and Double DQN with both the standard MLP and explicit reductions. Repeat the four combinations in a default CPU build and with `cpu-fast,mlp-plan`. Keep the model fixed during each comparison of six rows. Row 0 has the special successor, both legal actions, and no reward. Rows 1 and 2 are terminal with reward H. Rows 3 to 5 have a zero successor, only action 0 available, and no reward. Rows 2 and 3 have the same current features and action. Their mathematical targets are both H.

| Group | First Batch | Second Batch | Live Successors |
|---|---|---|---|
| A | 0, 1, 2 | 3, 4, 5 | 1, 3 |
| B | 0, 1, 3 | 2, 4, 5 | 2, 2 |

Restore the original row order. Each layout uses two target calls and four live evaluations per network. Only Double DQN needs both networks. Check all six targets. Separate rounding selects slot 0 for row 0. A fused result selects slot 1. With Double DQN this changes the frozen payoff from H to about minus c. Ordinary DQN selects slot 0 under either grouping. Require the backup to follow the observed selection. Accept either arithmetic result.

Train on each first batch separately from the same serialized checkpoint. Compare loss bits and count changed model parameters. A uses one live successor and B uses two. For the padded control, append row 0 when computing the targets of A, keep only the first three labels and use `update_returns` on the unchanged current rows. This adds one successor evaluation per network to A and a host read. Require the same loss, model, and target as B. The equal work comparison concerns only the six-row readout.

## Recovery

Repeat each fixed first batch for five updates. Compare a grouped fit to separate prepared updates and a third path that serializes, restores, and rebuilds replay before every update. Compare each report, the separate and restored networks after each step, and both final networks for the grouped path. Verify that the first separate update agrees with ordinary training. Compare the two grouping layouts only in the first step. Later gradients depend on earlier updates.

The optional CPU plan uses the same inputs, Huber loss and manual copies at updates 3 and 6. Compare six steps of a fresh fit, a cursor and a cursor resumed before each step. Reject duplicate state and action slots in the decision plan. Probe one input alone and alongside a copy. Keep errors, missing outputs and numerical mismatches visible. No retry is allowed to replace a completed observation.
