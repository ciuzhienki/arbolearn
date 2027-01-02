# Does the Gradient Help a Shared Student?

## Question

The [single-step comparison](../protocol.md) found that a signed correction gave a larger average local improvement than cheaper-looking errors would suggest. All its scores are now open. Use its two previous test panels as **training** data and its validation panel for selecting learning rates. Reserve two new independent groups of 16 games each. Freeze this protocol and the seed commitments first. Lock code, weight fingerprints, and selections before sampling either new group.

Measure the change from the unmodified prior in cross-entropy against the exact integer teacher. The primary question is whether the signed update improves held-out cross-entropy and beats **both** biased controls and a fitted scalar temperature. This is a more demanding use than a single update on independent logits. Keep every earlier decision.

## One Training Pass

Use all 192 training positions once in a seeded shuffle. Each root gets one new independent four-list packet per seed. Use eight seeds, with integer labels 0 through 7. Reuse a packet across methods and rates. Draw only from the training menus using the original ticket generator. Count all unique successors in the packet once per root. Dense scores stored for the experiment simulate the queries. Do not charge the physical reference collection as a new call for every replay.

Compare the seven teachers from [the first experiment](../protocol.md) with the prior. Winners, integrated tickets, imputation on the paid union, original order, and the signed update share the exact draws. The prefix has an independently randomized last action at the same expected budget. The complete teacher pays for every legal action. No teacher sees any outcomes from the new groups.

Use one shared Burn MLP with four inputs, eight rectified hidden units, and one residual logit per action. Start with a seeded first layer and a zero output layer. Each row contains log prior divided by eight, prior mass, root entropy divided by the log of the legal action count, and the mover's initial margin. Use only the initial network response at inference. Sum the residual and log prior before taking the softmax over legal actions. Every model starts at the prior.

Use the public mean squared error trainer and its Adam optimizer, with eight whole roots per step. For N legal actions across B roots, let g be the model probability minus the estimate for one action. Detach the current residual r and feed the temporary target `r − N g / (2B)`. Mean squared error differentiates to `g/B` at this exact forward pass. Recompute the target for every update. Check finite outputs and maximum gradient discrepancy below 0.000002 in binary32. Charge the extra forward pass. Do not interpret the temporary loss as the evaluation metric. A fresh gradient can be unbiased even though Adam updates are nonlinear.

Select a single learning rate per teacher by mean validation improvement over eight seeds, with ties to the smallest rate. Compare no update and rates 0.0003, 0.001, 0.003, 0.01, and 0.03. Validation uses all 48 fixed menus in full, equally for all methods. Also give the no-training control a strong fit. Minimize validation cross-entropy over prior exponents in [0, 2] by 60 bisections of the derivative. It needs no successor queries at inference.

## Held-Out Decision

Use new 19×19 histories and the [existing engine](../../boards/protocol.md), with exactly the same three turns per game. Query all legal scores for evaluation. Check legal histories and reject repeated training, validation, or test histories. These are new games from the same model and rules. Use all 32 games. Pair methods by game, averaging three turns and eight fits first. Treat fitted models as fixed in these intervals. Report sensitivity across the eight training seeds separately.

For signed improvement over the prior, fill, prefix, and fitted temperature, require each paired mean to exceed 2.5 standard errors. The four one-sided Student comparisons use a conservative Bonferroni threshold at family level 0.05. Report other contrasts descriptively. Include expected mover score, score regret of the most likely action, hits on a best score, regressions from the prior mode, losses over 0.1, and the worst drop. Score changes measure the same frozen evaluator. No game outcomes or new task families are available.

A pass supports a larger independent student check. A miss leaves the local result intact and blocks recommending this training recipe. Do not rerun with new seeds, more epochs, or new hyperparameters to reverse the outcome.
