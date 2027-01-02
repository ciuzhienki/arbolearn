# Switching Between Search Visit Distributions

**The combined support gave the same policy as direct planning without search.** Every legal action had positive mass in at least one of the two policies at every live state in all 576 [samples](../../../../crates/bench/measurements/index.md#budget-policy-menu). The Rust test also compared their action probabilities at every layer. On both grids, allowing the planner to choose individual actions beat switching between the two visit distributions on every fit. Crediting search for this advantage would miss the effect of unrestricted action choice.

## What Each Return Measures

The [experiment](../../../../tests/adaptive_reanalysis/budget/menu.rs) starts from reset in the true task. A horizon counts environment transitions. A search budget counts root visits per state with a choice. Both take the values 8 and 128 independently. We discount by 0.9, retain task discounts, and give the last transition zero continuation.

[Three streams](../../../../examples/budget/tasks.rs) supply a fitted transition model, a critic from a separate fit, and an independent model of the same size. Each fit uses 16 observations per legal pair on the grids or per contract rate. The [searches](../../../../examples/budget/audit.rs) start new trees at every decision with `Spec::adaptive`, zero root noise, progressive widening inside the tree, and prior strength one. We freeze both tables before selecting a policy. A forced move gets all the mass. Terminal rows contain only zeros.

| Column | Decisions during Deployment |
|---|---|
| `short`, `long` | Draw an action in proportion to completed visits from the 8 or 128 visit tree. This measures a randomized policy. The played action and the improved training target can each give a different return. |
| `menu` | Choose a [policy slot](../../../../src/rl/mdp/_policy/_model.rs) for one transition, then draw from that policy. The next decision can switch slots. Greedy ties split mass across slots. |
| `union` | Choose among all actions with positive probability under either policy. `restricted_states` counts states where this removes a legal move. |
| `guard` | [Move mass toward the long policy](../../../../src/rl/mdp/_policy/_guard.rs) using a short-policy continuation. Partial transfers can produce a third distribution. |
| `direct` | Plan over all legal actions on the same model with no input from either search. |

The selector uses `fit`, `independent`, or the true law (`oracle`). The independent model chooses policies, so its own forecasts can still favor the choices it selected. Every score in the file integrates the deployed probabilities on the **true** task with [one mixed backup per layer](../../../../src/rl/mdp/_policy.rs). Only the oracle uses this task to select actions. No outcome from scoring changes a choice.

## Paired Results by Task

Each row averages 16 consecutive seeds beginning at the panel number. S and L are the frozen policies. F, I, and O are the fitted, independent, and oracle menus. D uses the independent model for direct planning. Positive differences favor the left policy.

| Task | Panel | Steps | S | L − S | F − S | I − S | O − S | I − L | I − D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lake | 7305100 | 8 | 0.003491 | +0.000012 | +0.000082 | +0.000080 | +0.000092 | +0.000068 | −0.004485 |
| Lake | 7305100 | 128 | 0.010660 | +0.000038 | +0.000198 | +0.000261 | +0.000275 | +0.000223 | −0.034230 |
| Lake | 7315100 | 8 | 0.003653 | −0.000033 | −0.000006 | −0.000003 | +0.000012 | +0.000029 | −0.005036 |
| Lake | 7315100 | 128 | 0.011159 | +0.000006 | −0.000041 | +0.000050 | +0.000096 | +0.000044 | −0.036774 |
| Cliff | 7305100 | 8 | −83.257 | +0.890 | +0.892 | +0.770 | +0.894 | −0.119 | −76.792 |
| Cliff | 7305100 | 128 | −118.974 | +2.123 | +2.205 | +1.994 | +2.272 | −0.129 | −107.016 |
| Cliff | 7315100 | 8 | −81.807 | +0.251 | +0.338 | +0.313 | +0.344 | +0.061 | −75.799 |
| Cliff | 7315100 | 128 | −116.455 | +0.776 | +1.079 | +1.052 | +1.182 | +0.275 | −105.444 |
| Contracts | 7305100 | 8 | 3.528 | −0.339 | 0 | 0 | 0 | +0.339 | −0.342 |
| Contracts | 7305100 | 128 | 6.763 | −0.649 | 0 | 0 | 0 | +0.649 | −0.655 |
| Contracts | 7315100 | 8 | 3.655 | −0.370 | −0.022 | 0 | 0 | +0.370 | −0.326 |
| Contracts | 7315100 | 128 | 7.005 | −0.710 | −0.042 | 0 | 0 | +0.710 | −0.625 |

At 128 steps the entries below count gains, losses, and unresolved differences within `1e-9`. The last column counts seeds where both fitted and independent menus fell short of the oracle menu.

| Task | Panel | L against S | F against S | I against S | I against L | I against D | Both Missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lake | 7305100 | 8/4/4 | 6/1/9 | 8/1/7 | 5/0/11 | 0/16/0 | 1 |
| Lake | 7315100 | 7/4/5 | 2/2/12 | 4/1/11 | 4/4/8 | 0/16/0 | 4 |
| Cliff | 7305100 | 15/1/0 | 15/1/0 | 15/1/0 | 10/3/3 | 0/16/0 | 6 |
| Cliff | 7315100 | 12/4/0 | 14/2/0 | 15/1/0 | 12/2/2 | 0/16/0 | 8 |
| Contracts | 7305100 | 0/16/0 | 0/0/16 | 0/0/16 | 16/0/0 | 4/12/0 | 0 |
| Contracts | 7315100 | 0/16/0 | 0/2/14 | 0/0/16 | 16/0/0 | 3/13/0 | 0 |

## Failures and Shared Errors

- On FrozenLake seed 7315112 at 128 steps, both learned menus lost to the short policy. The fitted menu returned 0.009885 and the independent menu returned 0.010107 against 0.010337. Both selectors inherit the same two distributions, critic, and task difficulty. Their errors can coincide even with separate model draws. The overlap counts measure shared losses against a common oracle. The archive contains no transition error estimates.
- On the slippery cliff, the independent menu beat the long policy ten times and lost three times in the first panel at 128 steps. Its mean still fell by 0.129. Seed 7305112 alone cost 3.043. Counting wins obscures large losses.
- Contracts allows only one choice. The horizons rescale the same future payments. L lost to S on all 32 seeds, with mean changes of −9.60% and −10.14% at 128 steps. The [schedule](../../../../src/alloc/_halving.rs) admits four of eight contracts at eight visits and all eight at 128. At 128 visits, the first round gives each contract five. The four that drop out then retain 20/128 of the total probability. Sampling those visits retains exploratory actions. The experiment varies width and budget together.
- On Contracts seed 7315103 at 128 steps, the independent menu returned 5.9053 against 5.3386 for direct planning on the same model. The oracle direct plan returned 6.6375. Greater freedom can amplify a model error. On seed 7315106 the independent guard returned 6.2319, above the oracle menu at 6.1828. Its partial transfers permit choices outside the menu.

The [recorded plan](protocol.md) covers the five original policies. We added the direct control and the overlap counts during review. The 576 rows reuse 96 task and seed pairs across models and horizons. We report descriptive comparisons within each panel. The policies require different amounts of work. These data establish no speed advantage or general switching rule.

## Reproduction

Run from the repository root. The [checker](check.py) needs only the Python standard library.

```sh
study=docs/performance/budget/policy-menu
python3 -BS "$study/check.py" > contrasts.csv
python3 -BS "$study/check.py" --report losses > losses.csv
python3 -BS "$study/check.py" --report overlap > overlap.csv
cargo test --locked --release -p arbolearn --test adaptive_reanalysis budget::menu::switch_after_a_policy_draw -- --exact
cargo test --locked --release -p arbolearn --test adaptive_reanalysis budget::menu::policy_menu_panels -- --exact --ignored --nocapture --test-threads=1 > menu.log
python3 -BS "$study/check.py" --log menu.log --report samples > replay.csv
```

Each contrast includes both mean scores, the mean paired difference, its sample standard error, and the extreme seeds. Relative change divides the mean difference by the absolute baseline mean. `better_fixed` uses the higher true score per seed in hindsight. Losses include every seed with a paired difference below `-1e-9`. The overlap report compares both selectors to the oracle menu within each seed.

At every state and remaining horizon Rust checks that the menu matches or beats both fixed policies, the guard matches or beats the short policy, and the union covers both the menu and the guard in expected return on the planning model. It also checks that deploying the chosen rows on the true task agrees with the compiled chance model within `1e-9`. Products of small probabilities can round or vanish in that representation. These checks apply to the tested distributions. The optional `--reference` accepts the original five-return log. The first four returns matched exactly in the original calculation over individual actions. The largest absolute guard difference was `8.53e-14`.
