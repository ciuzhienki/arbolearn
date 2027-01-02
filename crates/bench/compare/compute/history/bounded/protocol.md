# Is a Binary Loss Worth a Change?

## Question and Limits

Should a small learner with known reward bounds use a binary log loss instead of the unit Huber objective? Check finite optimization, sensitivity to observations, and sensitivity to the stopping time. Start with terminal transitions. No search, replay selection, or target network can explain a difference here. A pass would motivate a separate test with bootstrapping. A failure ends this branch at the screen. Keep the current default in either case.

The motivation is [log loss for fitted Q iteration](https://proceedings.mlr.press/v235/ayoub24a.html). Its sample guarantees do not apply to our missing contexts. [Linear experiments](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_154.pdf) found gains on an inverted pendulum. [The reference implementation](https://github.com/google-deepmind/optax/blob/main/optax/losses/_classification.py#L44-L78) provides a stable binary loss. No external software or data enter this calculation.

## A Check without Feature Sharing

Compare 2.8 for certain with a payment of three at probability 0.9 and zero otherwise. The safer action pays more in expectation. Unit Huber on the individual risky payments has population optimum 3 − 1/9. It can give the reverse ranking. A single binary logit can represent the conditional mean on [0, 3].

Take 8 or 32 observations per action. Enumerate all possible success counts and their binomial weights. Use one intercept per action, a step size of two, and the objectives and two stop dates below. Verify that both binary log loss and squared error on the same predictions order the actions by empirical means. This is a negative control. Even exact mean estimation from the sample cannot detect every rare failure.

## Three Observed Contexts

Each action has its own intercept and slope. Observe both actions n times at each x in −1, 0, and 1. Use n of four and eight for budgets of 24 and 48 observations. The first action always pays 2.25. The second pays three on success and zero otherwise. Draws are independent conditional on the law.

For each positive starting odds b compare two laws with the same endpoint probabilities. One has success odds b times 4 raised to x + 1. The other interpolates the endpoint probabilities linearly in x. Each law gets equal weight. At x equal to −1, −1/2, 0, 1/2, and 1 the odds multipliers in the first law are 1, 2, 4, 8, and 16.

- **Development** uses b in 1/8, 3/4, and 3. Evaluate the three observed coordinates using their true expected payoffs. Use this information only to fix a global step size per objective and a global table choice.
- **Screening** uses b in 1/4, 1, and 4. Evaluate only x = −1/2 and 1/2. Neither position enters training or tuning. At these three levels the optimal decision on the two positions favors the safe action twice, splits, or favors the risky action twice, respectively.

For each budget, enumerate all (n + 1)³ count triples once. Reuse each model fit across laws. Weight it by the exact product of the three binomial masses for that law. Both stop dates share the same count triple. Consider the two budgets separately. This finite calculation has no sampled seeds, holdout archive, confidence interval, or claim about a wider distribution.

## Matched Optimization and Strong Controls

Let z be the intercept plus slope times x, t the payment divided by three, p the sigmoid of z, and q = 1/2 + z/4. Initialize all parameters at zero. At each update descend the mean loss for each action over its own observations. Weight contexts equally. Deploy the larger predicted payment. Choose the safe action on logit differences of at most 1e−12 in absolute value, using the same raw score scale for the affine head.

| Name | Normalized Prediction | Loss or Derivative with Respect to z |
| --- | --- | --- |
| Log | p | Binary cross entropy with derivative p − t |
| Link | p | Twice the squared error with derivative 4p(1 − p)(p − t) |
| Square | q | Twice the squared error with derivative q − t |
| Huber | q | 4/9 of unit Huber on 3(q − t), with derivative q − t limited to ±1/3 |

Apply Huber before averaging over outcomes. Every prediction starts at 1/2 with slope 1/4. The first three derivatives agree at initialization. Huber agrees for errors within the unit threshold in payment units. Keep each affine output unconstrained. The table references use the observed means for both actions.

For each loss allow step sizes 1/2, 1, 2, and 4. Compare updates four and 32. Choose the rate minimizing mean development regret across laws, budgets, and stop dates. Break ties within 1e−12 by list order. Also report Free, the Log trajectory with step size two, without tuning. The three direct alternatives pool across all contexts, interpolate between the nearest two observed means, or use ordinary least squares with an intercept and slope. Select Table by the same development criterion in this order. No control can route by law, history, budget, or planned stop.

## Practical Stop

Regret is the optimal expected payment minus the expected payment of the chosen action, averaged over evaluation positions and divided by three. Report the exact expectation across histories for each law up to numerical rounding. Report the average within-law standard deviation and the probability of regret at least 0.025. To measure sensitivity to training length, average the absolute change of regret between both stops on the same history. The average across laws weights each equally. Report both law families separately as well.

For each budget require Log to reduce mean regret averaged over stops by at least 0.001 against each of Link, Square, Huber, and Table. This corresponds to 0.003 payment units. Require no reversal against any of these controls at either stop. At each budget require average within-law standard deviation over both stops and mean absolute change across stops no higher than Link. Permit at most one percentage point more probability of regret at least 0.025 than Link, averaged over stops. The direct estimators have no optimizer and no stopping variability. They serve as return controls. Use the unrounded calculations with a tolerance of 1e−12 for comparisons. All conditions must pass. Keep every result and never tune against the screening grid.

Freeze this protocol by SHA-256 before evaluating any candidate. Use standard-library Python, one CPU thread, and double precision for the gradients. Verify binomial normalizers and repeat the comparisons by enumerating ordered observations on a small fixture. Report the actual work, including development and the cost of a direct table. Do not expand the experiment after a failed check.
