# When More Search Hurts Control

In the [CartPole experiment](planning.md#continuous-state-control), increasing the budget from 8 to 32 visits cost 75.26 points on average. With a second set of training and evaluation seeds it cost 59.83 points. **Most of the loss is sensitive to five coefficients of the return predictor involving cart position.** Replacing only those coefficients raised the 32-visit score by 121.36 points on the second set. Replacing the fitted motion model with the equations of motion still left a loss of 49.27 points.

| Question | Where to Start |
|---|---|
| Can one more visit force a worse action? | [Separate the visit rule from observation noise](budget/settled/sweeps/partial/README.md) on repeated rollouts. |
| Can the tree skip visits without changing the action? | [Test a fixed visit winner in four tasks](budget/settled/results.md), including visits replayed from the cache. For fresh rollouts, [eliminate candidates using return bounds](budget/settled/sweeps/README.md). |
| Which part of search increased regret? | [Run paired interventions](#diagnose-a-reversal) or [decompose errors at a single root](budget/calibration.md). |
| Did prior or model error change the effect of more visits? | [Cross the search model with the prior](budget/prior-cross.md) and [compare both budget scores](budget/support.md). |
| Which model errors matter downstream? | [Fix policies and compare dynamics](returns/search-plan/dynamics/README.md), then [allocate new observations](budget/acquisition/README.md) |
| How do unequal path lengths affect a constant reward shift? | [Separate discounted length, leaf prediction, and final readout](../../crates/bench/compare/representation/auxiliary/horizon/README.md) using two simulators. CartPole gained from 8 to 32 visits and lost on all 256 starts from 32 to 128. |
| Does splitting a fixed visit budget help? | [Single and paired trees](../../crates/bench/compare/representation/auxiliary/forest/README.md) reverse their CartPole ranking under a prediction ceiling. On Pendulum, most changes at 120 visits required changing both the counts and the Q values supplied to the readout. |
| Does counting repeated visits explain the decline? | [Change the weights on the same evidence and test both menu orders](../../crates/bench/compare/representation/auxiliary/frontier/README.md). On 256 new CartPole starts, counting each prediction once at readout kept the entire loss. |
| Can reordering actions reverse a strict preference? | [Hold the observations fixed and reverse the two menus](../../crates/bench/compare/representation/auxiliary/order/README.md). On CartPole, reversing only the interior caused no strict reversal at 32 visits and 2,949 of 4,096 at 128. |
| Does the leaf estimate cause the decline? | [Change the critic on fixed paths, then let search allocate visits again](budget/leaf-cross/README.md). |
| Does correcting chance outcomes help at both budgets? | [Correct rewards on fixed visits, then reallocate](budget/chance-cross/README.md). Eight-visit play improved on both grids. The 128-visit policy then lost to it in 660 of 1,024 fits, up from 453. |
| How do independently estimated returns affect a learner? | [Compare GAE with paired reference trajectories in discrete and continuous control](budget/ppo/README.md). |
| How much can a batch schedule change at a fixed prediction budget? | [Cross visits and Q at each root](../../crates/bench/compare/representation/aggregation/packets/readout/README.md), then [swap the first decision and the later policy separately](../../crates/bench/compare/representation/aggregation/packets/readout/fork/README.md). |
| Can two learned models protect the short policy? | [Test pooled, paired, and robust action changes on the same observations](budget/paired-guard/README.md). |
| Would another way of selecting the root action fix the decline? | [Compare three ways to choose between the same two actions](budget/action-cross.md). |
| Do two representations of the same chance law produce the same choice? | [Split and merge equivalent branches with exact probability mass](budget/slot-cross.md). |
| Can a shared continuation improve a long search after costs? | [Compare a search choice with the prior until the first state change](budget/exit.md). |
| Can more simulations break a tie in the underlying observations? | [Reconstruct the evidence behind 105 disputed choices](budget/evidence.md). |
| What happens when the budget also changes the candidate set? | [Separate missed proposals from early elimination](budget/sampled-width.md). |
| Can a shorter search keep the same decision quality? | [Compare stopping prices and conditional risk](budget/pricing.md). |
| How can I check early decisions without optimal labels? | [Test action agreement and account for the validation cost](budget/agreement.md). |
| Can bounded verification stop early without changing a fixed sample result? | [Use return bounds and a hard simulation cap on three tasks](budget/paired-tail/README.md). |
| Does independent verification prevent a policy reversal? | [Replay the same policies from reset and count rejected improvements](budget/verification.md). |
| Why can independent episodes miss a better policy? | [Separate action reachability, reward differences, and return variance](budget/verification/visibility.md). |
| Should I choose a budget once or at each decision? | [Compare both choices on the same verifier and locate the losses](budget/switch.md#confirmation-results). |
| What if I sample the visit counts? | [Compare policy switching with direct planning from the same model](budget/policy-menu/README.md). |
| Should the tree try more actions? | [Test candidate coverage and calibrate exploration](budget/adaptation.md). |
| Did a change in prior, rollout, or readout cause a CartPole failure? | [Vary root and interior priors](budget/cartpole/priors.md), then [replay the first changed push](budget/cartpole/forks.md). |
| Does a deeper backup improve recovery? | [Check short survival paths](budget/cartpole/recovery.md), [vary the leaf cost](budget/cartpole/cost.md), then [reuse the tree at several horizons](budget/cartpole/horizon.md). |

## What the Literature Explains

[Nguyen and Ramanujan](https://arxiv.org/abs/2212.05208) studied **lookahead pathology** in UCT. In their generated win-loss games a favorable position can have just one move that preserves the win. A higher probability of turning other moves into losses made the pathology more pronounced. The experiment concerns finite search on those trees. It establishes a mechanism worth testing when a task contains narrow winning lines.

[Hamrick and colleagues](https://arxiv.org/abs/2011.04021) also observed adverse effects from large simulation budgets in MuZero experiments. In their Figure 4c the budget changes during **training**. The CartPole experiments here keep each fitted model frozen and change the work at decision time. A learned evaluator can systematically overrate states outside the training distribution. Extra visits can reinforce that error.

Two guarantees have narrower scope than the claim that more visits always help.

- [Gumbel planning](https://openreview.net/forum?id=bERaNdoegnO) gives an expected policy improvement under accurate action values and matched sampling assumptions. It does not order particular decisions at successive budgets with fitted Q.
- [Best arm identification in trees](https://arxiv.org/abs/1706.02986) controls decision error under a specified model of leaf samples. Repeated calls to a cached deterministic predictor provide no independent samples of its error.

[A controlled example](budget/critical.md) isolates this effect with exact minimax evaluations. UCT with `c = sqrt(2)` found the win in 1,000 of 1,000 trees at ten visits and in 854 at 1,000 visits. The same search with an alternative backup recovered all 1,000 wins. Adding evaluation noise broke the argument for that backup.

There are several ways to act on a reversal. [Limit the weight of repeated predictions](latent.md#limit-the-visit-factor), repair the [leaf model](#interventions), change [partial backups](budget/chance.md#preserve-predictions-in-a-partial-tree), or [compare controllers on fresh episodes](validation.md). The last option applies when the cause remains unclear.

## Diagnose a Reversal

More visits can change which actions the tree tries, the evidence it collects for each one, and how strongly it trusts that evidence. Separate those changes before tuning. These checks use [the same backup](../design/equivalence.md) across several tasks. The [three-task calibration study](budget/calibration.md) separates dynamics, critic, allocation and readout errors, tests stopping at correlated checkpoints, and preserves failed decisions for replay.

| What to Hold Fixed | What to Change | Diagnostic Result |
|---|---|---|
| Visited edges and their predictions | Preserve the initial contribution of unseen chance outcomes, incomplete decisions, or both | [Both corrections](budget/chance.md#preserve-predictions-in-a-partial-tree) recover the optimal policy with exact values. Biased predictions can reinforce a wrong choice. |
| Observations and the first two predictions | Quadruple visits at depth one. Then double the root logits. | On [hidden CartPole](latent.md#why-the-same-two-predictions-can-reverse-a-decision), all 512 reversals disappeared. The Q multiplier had doubled even with no new predictions. |
| Root candidates and leaf values | Change only the prior below the root | In the [32-action table](planners.md#where-the-wide-search-loses-quality) the optimal move rate at 64 visits rose from 26.56% to 91.02%. The first simulated move had depended on slot order. |
| Recorded data and the dynamics model | Replace only the five coefficients involving position | The [CartPole controls](#interventions) below recover 121.36 points at 32 visits. Check the range of states used in training against the leaves actually visited. |
| Exact one-step expectation and equal root visits | Center each chance outcome on the known mean | A [random payoff](budget/chance.md#an-exact-counterexample) of mean 2 lost to a sure 1 after four visits. The whole error came from incomplete coverage. Centering restored the ranking. |
| Complete policies from two budgets | Compare discounted state contributions, then revert one action for the whole episode | In a [cyclic model](budget/chance.md#trace-a-loss-back-to-a-decision), state 9 cost 0.42202 of a 0.35564 loss. Later exploration reversed the ranking. |
| Priors and root estimate | Override only the internal predictions for losing positions | On [Othello endgames](residual.md#why-32-visits-can-lose-to-eight), solving those positions recovered 54.13 correct moves per 128. Training on children reduced the bias without solving at inference. |
| Transition probabilities and evaluation horizon | Compute exact policy values and restore one missing label | On the [slippery lake](standard.md#distillation), the small drop remained under exact evaluation. Adding one label recovered it at all tested budgets. |
| Common candidate prefix, simulator, and future random draws | Score the same move with a controller or with the next search | On [Pendulum](budget/continuous.md#attribute-each-lost-point) changing the continuation turns a gain of 0.072 into a loss of 124.02 at a single step. Replaying the actual policies accounts for the entire episode difference. |
| Root visits and predictions on a finished tree | Separate the critic error from the loss of suboptimal moves below each job | In the [scheduler](budget/dispatch.md#attribute-the-budget-loss), 96.4% of the 16-visit loss after 20 rounds came from jobs already eliminated. At ten rounds the loss at 128 visits persisted with exact predictions. |
| Recorded actions, updates, and initial weights | Compare the teacher, its one-step targets, and a network fitted to those targets | On the [braking task](learning.md#offline-return-targets), full search drove better but supplied worse targets for this fit. |

On a new task, replay common roots with the same seeds first. Record visits per action, Q, priors, horizon, and the number of new model predictions. Use [`Measured` and `Guided`](../design/equivalence.md#control-the-prior-and-measure-the-work) to count predictions and vary the prior independently. Reconstruct paths when the Q estimates disagree. For a stochastic task, separate the expected policy value from variation due to random outcomes.

Then run complete episodes. A better first move can take the policy into unfamiliar states later. Evaluate the direct policy and one-step predictor alongside the searches. Choose settings on validation episodes, reserve separate starts for reporting, and count the cost of that selection. Compare paired changes across independent fits. None of the controls above establishes a universal ordering of budgets.

## Interventions

Each fit uses 8,192 real transitions from a uniform random policy. We evaluate every controller on the same 64 real starts, with one point per step up to 500. We do no controller selection. The results below average 32 fits from seeds 2000 through 2031 with evaluation seed 77531. The standard error of the paired change uses the sample standard deviation of **32 differences between fit means** divided by the square root of 32. It conditions on the test starts. The last two columns count episodes that cross the rail limit out of 2,048 episodes per budget. A joint failure counts once at the rail.

| Change from the Original | 8 Visits | 32 Visits | Paired Change | Standard Error | Rail at 8 | Rail at 32 |
|---|---:|---:|---:|---:|---:|---:|
| None | 431.98 | 372.15 | -59.83 | 26.38 | 176 | 869 |
| Equations of motion | 432.78 | 383.52 | -49.27 | 25.23 | 172 | 736 |
| Mean of action values | 453.18 | 429.20 | -23.99 | 20.21 | 223 | 638 |
| Translated trajectories | 486.50 | 491.19 | +4.69 | 9.59 | 168 | 90 |
| Only position coefficients from that fit | 482.21 | 493.51 | +11.30 | 9.07 | 183 | 55 |
| Only the other coefficients from that fit | 432.36 | 334.62 | -97.74 | 28.99 | 139 | 952 |
| Translated trajectories and mean | 498.55 | 499.99 | +1.44 | 1.38 | 17 | 1 |

The original 32-visit controller lost on 21 fits and won on 11. Failures by angle alone fell from 509 to 363. Cart drift accounts for the increase in failures. The equations use the same visible observations and round back to single precision at every predicted step. This control rules out the fitted dynamics as a necessary cause. It leaves room for errors from rounding and model interaction.

The [interventions](../../examples/cart_pole_model/budget.rs) change only the named factors.

1. Keep the clipped action estimates but replace the maximum by their uniform average. Monte Carlo targets describe a random continuation after the recorded push. The average uses the same policy at the leaf. The maximum assumes a greedy first push there.
2. Translate each recorded trajectory horizontally by 0, -2, -1, 1, and 2. The equations and reward are invariant to this shift up to the rail. Stop at the first new failure, recompute every return in the prefix, and drop trajectories whose translated continuation is unknown. Keep the ridge penalty per sample fixed. Fit motion once on the original data. This uses task knowledge and no extra real steps.
3. Exchange either the five terms `x²`, `x v`, `x angle`, `x angular_velocity`, and `x push` or their complement, including the intercept. The position exchange leaves every prediction at `x = 0` unchanged before clipping. At 32 visits its paired gain was 121.36 with standard error 20.78. Exchanging the complement lost 37.53 with standard error 9.22.

Replaying the older seeds 1000 through 1031 with start seed 81173 gives 432.65 and 357.38 for the original, 433.56 and 366.67 with equations of motion, 482.29 and 495.67 with translations, and 498.85 and 499.85 with translations and the mean.

## Check the Mechanism

The 99th percentile of absolute cart position in the training sets ranged from 0.220 to 0.559. The rail is at 2.4. The quadratic fit has positive curvature in position in 14 of 32 original fits and zero of 32 translated fits. A spurious preference for moving outwards can persist over many real decisions. The fraction of evaluations outside the original 99th percentile grew from 18.0% to 29.1% with the original model. The better model can also go outside this range. The error of the estimate there matters.

[Check the estimates](../../examples/cart_pole_model/diagnosis.rs) at 256 separate states from seed 97199. Hold velocity, angle, and angular velocity fixed and set position to zero, ±1.6, and ±2.2. Use the same 512 random action streams at the five locations of each state. Compare discounted returns up to failure or 500 steps. The translation effect is the change from the center, so a constant error cancels.

| Estimate | Absolute Error Away from Center | Absolute Error in Translation Effect |
|---|---:|---:|
| Original maximum | 36.53 | 36.54 |
| Original mean | 36.10 | 36.02 |
| Translated maximum | 2.67 | 0.24 |
| Translated mean | 2.06 | 0.24 |

The original experiment independently summed path returns at 40,960 roots per budget. We reproduced the same counts using [the shared tree traversal](../design/estimation.md#explain-a-finished-model-tree) and retained model states. Count each newly evaluated decision once and repeat a terminal path for every visit that ends there. Check equal root visits, one endpoint per visit and a reconstruction error of at most `1e-9` throughout each branch. Mean depth grew from 1.95 to 4.12, and the average weight on a continuation fell from 0.894 to 0.765. Backups include more rewards and evaluations along different paths. They still rely heavily on the leaf.

Replacing just the position terms on those frozen paths reversed 16,122 recommendations at 8 visits and 9,212 at 32. Of 12,091 actions that changed with the budget, only 388 returned to the earlier choice under the replacement at 32. This rules out a simple account in which the fix restores the shallow search action at every changed state. The intervention in the real episodes also changes allocation, future positions, and the next search. These tests identify a dominant source of the **aggregate** loss. They do not assign a unique cause to every action. For a related theoretical investigation of deeper search with approximate values, see [lookahead pathology](https://arxiv.org/abs/2212.05208).

## The Remaining Loss at 128 Visits

With translations and the mean, the 32-visit score was 499.99 and the 128-visit score was 498.70. The paired change was -1.30 with standard error 0.59. Rail failures increased from 1 to 14 and one pole fell. Repeating with training seeds 3000 through 3031 and evaluation seed 64873 gave 499.97 and 499.19, a change of -0.79 with standard error 0.40. In that repeat rail failures grew from 3 to 14.

- At 128 visits with exact equations the first set still gave 499.03. With fitted dynamics, limiting depth to 4, 8, 16, and 32 model transitions gave 465.47, 485.20, 499.38, and 498.56. The visit budget and the depth of each path matter separately.
- Moving the two outer translations to ±2.3 gave 499.10 and 499.98 at 128 visits across the two sets but lowered the 8-visit means from 498.55 and 499.31 to 474.83 and 483.69. Extra emphasis on boundary data has a cost.
- Keeping the fit fixed on the first set, changing only the interior to PUCT gave 499.33 and 498.78 at 32 and 128 visits. UCT gave 243.60 and 238.24, and regularized allocation gave 317.99 and 385.76. Changing only the value transform to Gumbel gave 113.38 and 112.13. The same two candidates at the root can lead to very different interior trees. These untuned settings compare sensitivity, not the best possible parameters of each rule.

Two more interventions change only the leaf. Subtracting `0.25 x²` gave 498.88 and 499.31 at 128 visits. Subtracting `x²` gave 499.03 and 499.53. Both sets had fewer rail failures with the stronger penalty, but the paired gains in score were only 0.33 and 0.35 with standard errors 0.27 and 0.31. The penalty also lowered both 32-visit means. Raising the mean estimate at the balanced state to 100, the infinite discounted survival return, and clipping the shifted predictions at 100 gave 496.66 and 499.54. This removes the gain from extending an exactly balanced trajectory by one step. It did not consistently correct the loss across fits.

### Separate Root Choice from Simulated Play

Vary only [the policy used to allocate simulations](budget/cartpole/priors.md#separate-root-choice-from-simulated-play), then only the policy used to read the root.

### Use Separate Temperatures at the Two Decisions

[Separate temperatures](budget/cartpole/priors.md#use-separate-temperatures-at-the-two-decisions) brought every episode to 500 steps at 32 and 128 visits in the first independent check.

### Double the Budget Across New Fits

The decline from 256 to 512 visits reappeared with [uniform priors](budget/cartpole/priors.md#double-the-budget-across-new-fits) on fresh fits.

### Replay the Same 512-Visit Tree

[Shortening the read](budget/cartpole/priors.md#replay-the-same-512-visit-tree) of the same tree rescued one fit and harmed another.

### Check the Depth Limit on Fresh Fits

[A depth limit chosen on a failure](budget/cartpole/priors.md#check-the-depth-limit-on-fresh-fits) improved none of the next fits.

### Voting at Five Budgets

Compare the last recommendation with [votes from five checkpoints](budget/cartpole/priors.md#voting-at-five-budgets) in a single tree.

### Check Whether One Changed Push Causes a Fall

On 32 small fits, [changing only later decisions](budget/cartpole/forks.md#check-whether-one-changed-push-causes-a-fall) explained most of the loss.

### Increase Visits at the Fork and Afterward

Compare 64 and 256 visits in the same search, then retest the [two losing fits](budget/cartpole/forks.md#increase-visits-at-the-fork-and-afterward) on fresh starts.

### Change One Search Component at a Time

[Replace the motion model, leaf, policy or depth](budget/cartpole/forks.md#change-one-search-component-at-a-time) individually on the same initial states.

### Test the Motion Fit on New Data

A depth cap rescued the two selected failures but cost about 101 steps on [the next 32 fits](budget/cartpole/forks.md#test-the-motion-fit-on-new-data).

### Use a Local Value and Prior

Derive a feedback policy and a stabilization cost from [the local displacement model](budget/cartpole/recovery.md#use-a-local-value-and-prior).

### Check for Forced Failure

Replay an apparently safe sequence in the simulator and compare its [predicted and actual time to failure](budget/cartpole/recovery.md#check-for-forced-failure).

### Spend Extra Calls Where Failure Is Plausible

Count [additional model evaluations](budget/cartpole/recovery.md#spend-extra-calls-where-failure-is-plausible) for unconditional checks and for checks triggered by the current search.

### Use the Fitted Cost to Trigger a Check

The [fitted stabilization cost](budget/cartpole/recovery.md#use-the-fitted-cost-to-trigger-a-check) also gives a trigger that works before a search reveals a terminal edge.

### Test the Remaining Witness

Committing to the [remaining path](budget/cartpole/recovery.md#test-the-remaining-witness) can leave little room to recover after the last planned push.

### Try One Continuation per Push

Compare a [single feedback rollout](budget/cartpole/recovery.md#try-one-continuation-per-push) per push with a full search for a surviving path.

### Change the Scale of the Leaf Cost

[Steepening the leaf estimate](budget/cartpole/cost.md#change-the-scale-of-the-leaf-cost) reduced successful recoveries on every fit at 16 visits.

### Separate the Final Choice from a Survival Check

Measure the gains from [action coverage, value readout, and an independent survival check](budget/cartpole/cost.md#separate-the-final-choice-from-a-survival-check).

### Which Extra Visits Change the Outcome?

Read [several trace decays](budget/cartpole/cost.md#which-extra-visits-change-the-outcome) on a fixed search to identify the visits that changed later behavior.

### Charge a Stabilization Cost on Each Simulated Step

[Charging the full cost](budget/cartpole/cost.md#charge-a-stabilization-cost-on-each-simulated-step) at each step can make another live step less valuable than termination.

### Stop the Backup on the Same Tree

Hold all 128 visits fixed and compare the [recommendation at depth six](budget/cartpole/horizon.md#stop-the-backup-on-the-same-tree) with the full backup.

### Check the Depth on 32 More Fits

Freeze the horizon and [replay every budget](budget/cartpole/horizon.md#check-the-depth-on-32-more-fits) on the same new starts.

### Separate Leaf Values from Allocation

Cross the leaf model with the visited tree and compare [relative scores at several horizons](budget/cartpole/horizon.md#separate-leaf-values-from-allocation).

### Re-Evaluate the Remaining Plan

Replay the first push against the [remaining recovery plan](budget/cartpole/horizon.md#re-evaluate-the-remaining-plan).

### Timing the Binary Tree

Measure [CPU cost per root](budget/cartpole/horizon.md#timing-the-binary-tree) and verify matching decision digests after each optimization.

## Score the Same Paths with an Independent Fit

Does search favor paths on which its own predictions are high? Train two value models A and B on separate sets of 8,192 transitions. Use the same dynamics from a third independent set in both directions. On each of 640 fixed roots, expand a tree with A. [Read the retained states](../../examples/cart_pole_model/diagnosis.rs) with B, keeping every transition, terminal value, and visit count fixed. Average the change in Q across the two root actions with equal weight. Repeat with A and B exchanged. The reported excess is

```text
½ × [(A − B) on paths selected by A + (B − A) on paths selected by B]
```

If both trees take the same paths, even a large disagreement cancels. A positive excess measures a preference for paths that the selecting model values more highly than its partner. It cannot detect a bias common to both estimates or establish the error relative to the true return.

Use [16 independent triples](../../examples/cart_pole_model/cross.rs) per set. Report the mean and standard error over triples, conditional on the roots. The 640 roots use 128 states with cart position replaced by 0, ±1.6 and ±2.2. Repeat with new training data, roots, and episode starts. In the translated fits, each model predicts the mean over actions at its own leaves.

| Data and Leaf | Set | Excess at 8 | Excess at 32 | Excess at 128 | Move Changes at 128 |
|---|---|---:|---:|---:|---:|
| Original, maximum | First | 0.069 ± 0.019 | 2.020 ± 0.411 | 10.102 ± 2.449 | 10.67% |
| Original, maximum | Repeat | 0.108 ± 0.026 | 2.224 ± 0.346 | 10.251 ± 2.178 | 12.24% |
| Translated, mean | First | 0.0005 ± 0.0002 | 0.0052 ± 0.0015 | −0.0047 ± 0.0035 | 2.89% |
| Translated, mean | Repeat | 0.0024 ± 0.0009 | 0.0132 ± 0.0053 | 0.0058 ± 0.0055 | 2.02% |

Next run full episodes with the selecting fit, its partner or the mean of their backed-up estimates deciding the root move. Use 16 starts in both directions for 512 episodes per cell. Later states can now differ. The mean of two fits uses twice the training data and extra leaf evaluations.

| Data and Leaf | Decision | 8 | 32 | 128 | Repeat 8 | Repeat 32 | Repeat 128 |
|---|---|---:|---:|---:|---:|---:|---:|
| Original, maximum | Selecting fit | 422.59 | 354.09 | 350.47 | 387.65 | 352.56 | 347.01 |
| Original, maximum | Partner | 408.78 | 355.50 | 329.51 | 382.44 | 363.75 | 349.94 |
| Original, maximum | Mean | 442.65 | 353.37 | 352.88 | 417.19 | 367.14 | 363.30 |
| Translated, mean | Selecting fit | 500.00 | 499.21 | 496.97 | 499.85 | 499.98 | 498.59 |
| Translated, mean | Partner | 500.00 | 500.00 | 498.68 | 499.58 | 498.80 | 499.67 |
| Translated, mean | Mean | 500.00 | 499.51 | 499.68 | 500.00 | 500.00 | 499.72 |

Replaying the original paths with a second fit still lost score as the budget grew. At 128 visits the partner changed the original score by −20.96 ± 13.49 and +2.93 ± 13.44 across the two sets. A large excess in both actions need not reverse their ranking. The selecting fit had 67 and 72 rail failures at eight visits. At 128 visits there were 249 and 277 failures. After translation and averaging over actions, these counts were 0 and 2 at eight visits and 9 and 5 at 128. Even with little measurable excess, failures remain possible.

## Vary the Weight on Deeper Returns

Keep all actions, estimates, and model transitions fixed. Use [lambda returns](../design/equivalence.md#use-lambda-returns-in-a-tree) on simulated paths. The original model and the translated model with a mean leaf use the same 32 fits and 64 starts as the first table. These are full searches, including at zero.

| Lambda | Original at 8 | Original at 32 | Change | Translated Mean at 8 | Translated Mean at 32 |
|---:|---:|---:|---:|---:|---:|
| 0 | 283.59 | 283.59 | 0.00 | 494.92 | 494.92 |
| 0.5 | 362.29 | 401.26 | +38.97 | 496.57 | 497.36 |
| 0.9 | 424.43 | 410.66 | -13.77 | 498.11 | 500.00 |
| 1 | 431.98 | 372.15 | -59.83 | 498.55 | 499.99 |

With deterministic transitions, zero noise, uniform priors, and two equally visited actions, the first return determines the choice at lambda zero. Extra visits cannot fix a poor first estimate. At 0.5, more visits help on average but the eight-visit score falls by almost 70 points. At 0.9 the original 32-visit score gains 38.51 with paired standard error 11.86 relative to lambda one. Rail failures fall from 869 to 611 and pole failures rise from 363 to 416. Changing the relative weight of deeper returns helps on this sample. Repairing how the leaf estimates position has a larger effect.

## Hidden Velocities

The [partially observed task](../../examples/cart_pole_model/hidden.rs) drops velocity and angular velocity before collection. Fit a linear prediction of the next displacement from each allowed history. Combine position and angle with that prediction and train the motion and return models on the encoded trajectories. Use only the observed prefix at each decision, including during fitting. All three variants use the same translated returns. The planner uses the mean at leaves. Direct control picks the larger Q.

| Available History | Relative Error | Direct | One Step | 8 Visits | 32 Visits |
|---|---:|---:|---:|---:|---:|
| Current frame | 79.96% | 42.58 | 26.31 | 26.45 | 26.63 |
| Two frames | 36.84% | 466.73 | 259.46 | 252.76 | 226.86 |
| Two frames and previous push | 1.04% | 498.19 | 497.74 | 499.87 | 499.52 |

Training seeds are 5000 through 5031. Each fit gets 64 real test starts from seed 62131. The error is the square root of total squared displacement error divided by total squared displacement on a separate 2,048-step stream from seed 81247. The two frames reveal the previous displacement. The previous push helps infer how velocity changed since then. With two frames alone, 32 visits lost 239.87 points against direct control with standard error 41.82. Adding the push gave a gain of 1.33 with standard error 1.69. One-step inference costs two simulated calls per move. The best direct control uses none.

## Reproduce

Each option runs a separate experiment. Use `--help` for the short description of each. Long studies run four fits concurrently.

```sh
cargo build --release --example cart_pole_model
for mode in budget-replay budget budget-position budget-trace budget-depth budget-lambda budget-rules \
            budget-boundary budget-check budget-scale budget-verify budget-guide guide-confirm \
            budget-cross cross-confirm split-priors budget-curve budget-tail budget-prefix budget-tail-confirm hidden hidden-confirm
do
    target/release/examples/cart_pole_model "--$mode"
done
```
