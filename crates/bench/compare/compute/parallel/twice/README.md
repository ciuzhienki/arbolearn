# Twice Sequential Monte Carlo on a CPU

[twice.py](twice.py) implements the discrete search in [Oren et al., Algorithms 1 through 3](https://proceedings.mlr.press/v306/oren26a.html). It uses scalar Python and the standard library. See the [paper and code review](../../../../../../docs/design/details/twice-search.md) for assumptions. This is planning with a fixed predictor. Training, continuous actions, and accelerators are outside its scope.

## Run the Checks

From the repository root, run `python3 -BS crates/bench/compare/compute/parallel/twice/test_twice.py` with Python 3.11 or later. The [offline tests](test_twice.py) enumerate all 256 proposal and parent choices for two particles in a binary model over two steps. They use rational branch probabilities to verify total probability one and reconstruct both policies.

## Use the Functional Adapter

Run this example from this directory. The toy model has six actions at every step, a uniform policy, and a zero critic.

```python
from random import Random

from twice import Model, rl_smc, smcts, tsmcts


def predict(state):
    return (1 / 6,) * 6, 0.0


def step(state, action, rng):
    return float(action == state % 6), 0.9, state + 1


model = Model(predict, step)
for method in (tsmcts, smcts, rl_smc):
    plan = (
        {"particles": 8, "depth": 8, "candidates": 4}
        if method is tsmcts
        else {"particles": 13, "depth": 5}
    )
    result = method(model, 0, rng=Random(42), period=2, **plan)
    assert (result.cost.transitions, result.cost.predictions) == (390, 391)
    print(method.__name__, result.action, result.policy)
```

Return probabilities in integer index order and a scalar value. Transitions return reward, discount in `[0, 1]` including γ, and a new immutable state. Terminate with discount zero. Supply an absorbing state with zero critic, zero rewards, and at least one valid action. Its steps still cost calls. Keep support size constant to reproduce the budgets below.

Use `random()` on `[0, 1)`. Optional `model_rng` separates environment draws. Matching seeds alone cannot align different call sequences. Optional finite `gumbels` replace internal noise by action. Defaults follow Tables 4 and 6. The `search_beta` of 10 scales weights. The `root_beta` of 100 applies to both inner and outer policy readouts. Selection uses `period=4` by default.

## Read the Result

- `rl_smc` returns the first-action marginal of the final weighted population. Its `value` is a diagnostic weighted return with a bootstrap. The paper specifies the particle law. It gives no separate direct estimate of each root action here, so `q` contains only `None`.
- `smcts` normalizes weights separately within each initial particle's family. It updates the mean of the bootstrapped returns over depths before selection, retaining the last estimate when a family dies. Duplicate actions receive the mean of their initial identifiers' estimates. Apply the prior once to these action scores. Both policy and value use the running mean from Equations 21 and 22. Algorithm 2, line 17 prints the final depth estimate, which can be undefined after extinction.
- `tsmcts` keeps the highest log priors plus Gumbel noise and halves only the active set. At each round every active action gets one new transition shared by its inner `smcts` particles. The particle count doubles each round. Weight the estimates by that count and retain the original noise when ranking survivors. The final policy removes the noise and includes every initial candidate, even one dropped earlier. See the tested [halving schedule](twice.py) and Equations 24 through 28.

In both value searches, `q` uses `None` for missing actions. The policy normalizes `prior × exp(root_beta × q)` over estimated actions. Evaluation picks the smallest maximizing index. A sampled reward shared across a whole inner population limits the benefit of increasing the population. The count weights need not be optimal for stochastic roots.

`rounds` records active actions, fresh estimates, accumulated counts and values, and survivors. In `depths`, `stage` and `arm` identify a local search. Each row reports global effective sample size before selecting parents, distinct initial identifiers, and distinct action counts before and after that selection. Identity loss, action loss, and zero mass in the final policy can differ. With `trace=True`, a corresponding trace row also records actions, prefixes, bootstrapped returns, log weights, estimates by identifier, immediate parent indices, and ancestry. Enable it only for small checks. Parent selection uses a cumulative distribution and binary search. The Python loops and the retained diagnostics have their own time and memory costs.

## Count the Calls

`correction="normalized"` computes the state normalizer in Equations 4 and 13. For each proposal, use its transition once and sample one transition for every other supported action. The log increment is `β q(a) − log Σ p(b) exp(β q(b))`, with `q = reward + discount × next_value`. With deterministic rewards and transitions this gives the ratio for the supplied critic. Sibling evaluations do not add trajectories. With random outcomes, the same draw can influence its own weight. For equal priors, a zero payoff versus a fair zero-or-one reward, zero bootstrap, and β = 2, the first action's mean ratio is `(1 + 2/(1+exp(2)))/2 ≈ 0.619`. Using expected rewards gives `2/(1+exp(1)) ≈ 0.538`. Independent scoring would remove coupling to the realized reward but still leave this nonlinear averaging effect.

`correction="unnormalized"` uses only `β q(a)` as in the [authors' configured update](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/planning/impl.py#L631-L653). This isolates one change. The [released outer search](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/sh_smcts.py#L249-L324) also caches first transitions, ranks a wider set, and keeps noise in the final policy.

Require a power of two m ≥ 2, m no greater than the positive root support, m dividing N, and log₂ m dividing T. With K positive actions at every particle step, the two-level search spends `2m − 2` root draws plus `NT` mutations and, for normalized correction, `(K − 1)NT` sibling calls. The two single searches each use just the mutation and sibling terms. Predict once at the starting state and once after every transition. Reuse each prediction along the path. The table gives the verified counts with K = 6, m = 4, and period two. All four plans reach depth five.

| Correction | Planner | N × T | Root Steps | Mutations | Siblings | Predictions | Parent Draws |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| normalized | Two levels | 8 × 8 | 6 | 64 | 320 | 391 | 32 |
| normalized | Either single | 13 × 5 | 0 | 65 | 325 | 391 | 26 |
| unnormalized | Two levels | 8 × 8 | 6 | 64 | 0 | 71 | 32 |
| unnormalized | Either single | 14 × 5 | 0 | 70 | 0 | 71 | 28 |

Two levels also draw six Gumbel variates. Compare actual `cost` fields when support varies. Equal calls do not imply equal speed. The `max_path` field counts transitions along the longest simulated path including any absorbing steps. It equals `1 + T/log₂ m` for two levels and T for single searches.

When inner depth is at most the selection period, each family has one member whenever scored. Given fixed sampled trajectories, corrections then leave `smcts` estimates unchanged. At inner depth four with period four in the two-level example, all 320 sibling calls and 16 final parent draws leave those values unchanged. We still charge both. Selection at the last step can change `rl_smc` because it reads the population afterward.

## Interpretation

A particle search can produce a policy without a learner. For a fixed normalized target, later likelihood ratios have conditional mean one. Summing the exact trajectory law leaves the first-action marginal unchanged as depth increases. The value searches can change it by estimating returns and improving again. Finite samples and estimated values give no general guarantee of better decisions.

Halving protects each initial candidate's first trial. In the low-prior test a move with probability 0.004 offers the only positive reward. Four zero-noise choices miss it. Raising just its initial noise brings it into the search and changes the recommendation. A zero-prior action stays outside the search. Cover all supported actions when the budget permits, or test a separately charged exploration proposal with the corresponding importance correction.

A [recursive search](https://proceedings.mlr.press/v306/howard26a.html) could replace the inner value estimator at a shared successor. That would change the posterior, allocation, and accounting. Compare such a hybrid under a common menu and matched model calls before attributing a gain to halving. The checks here establish the mechanics of the particle methods only.
