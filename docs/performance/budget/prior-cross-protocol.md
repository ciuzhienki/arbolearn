# Does the Prior Change the Effect of Pooling?

## Preregistration

The [pooling](pooled.md) and [support](support.md) experiments fixed the prior from A. Cross the model used for search with the model supplying the prior to separate their effects. Freeze two panels at **8990000 through 8990255** and **8991000 through 8991255** on FrozenLake, the slippery cliff, and Contracts. Keep all 256 fits in each of the six groups.

Reuse the [two observation streams](pooled.md#change-only-the-model-used-for-search) A and B with 16 draws per row each. Pool their counts into AB. Fit the critic C_B once from B. For each prior source X, take one step under X with continuation C_B, standardize the action scores within each state, then apply the same inverse temperature calibrated on seeds 510000 through 510063. Use the resulting P_X throughout the tree. Generate no verifier samples on the new panels.

| Search Model | Prior P_A | Prior P_AB |
|---|---|---|
| A | `base` | `prior` |
| AB | `model` | `both` |

Run the [same deterministic searches](../../../examples/budget/pooled.rs) at eight and 128 visits independently in every cell. Freeze all eight policies before scoring. Let J8 and J128 be the true expected returns from reset over 512 transitions with discount 0.9, task discounts, and zero tail.

## Paired Effects

Compute these quantities within each fit before averaging.

```text
G(D,P) = J128(D,P) − J8(D,P)
R(D,P) = max(0, −G(D,P))
I = G(AB,P_AB) − G(AB,P_A) − G(A,P_AB) + G(A,P_A)
```

Positive G means that more visits helped. R measures the loss in a single cell. Larger R means greater harm. Compare `both` with `model` for the effect of refreshing the prior after pooling and `prior` with `base` for the same change under A. Their difference in G is I. Positive I means that refreshing the prior increased G more under AB. Report both budget scores alongside G and R. A lower J8 alone can raise G.

Keep task and panel summaries separate. The fit is the unit of replication. Treat the comparisons as descriptive. Large individual losses can dominate a mean. The experiment measures interventions on these fitted models with a shared critic and calibration. It cannot establish a general advantage or separate root guidance from later decisions.

## Controls and Work

Contracts opens each contract at zero reward. Its root forecast depends only on C_B and the selected contract. Every later state has one action. Require identical priors on this task. Whenever the priors agree bit for bit, require identical policies and work at each fixed model and budget. Retain the A+A construction check and equal root counts.

Count A and B once across the eight searches, for 3,276,800 observations across the panels. Count actual recurrent rows separately per policy. The pilot, two prior calculations, model fitting, and true scoring are separate costs.

```sh
cargo test --locked -p mcts --example budget pooled -- --test-threads=1
cargo run --locked --release -p mcts --example budget -- --prior-cross
```

The [experiment](../../../examples/budget/pooled/priors.rs) emits one `prior_cross_fit` row per fit. Strip the prefix and keep one header. The fields `prior_rows` and `prior_tv_sum` count states with any changed prior bits and sum the total variation distances between corresponding prior rows. Action changes count all states, even those unreachable from reset. Each cell compares budgets and each pair of cells compares decisions at the same budget.
