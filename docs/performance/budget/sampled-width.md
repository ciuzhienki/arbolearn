# Choosing the Number of Sampled Actions

[Root halving](../../design/continuous.md#eliminate-candidates-between-rounds) can use the same final proposal count as ordinary square-root widening. With one initial round this gives 4, 8, and 16 slots for 16, 64, and 256 visits. It removes one manual choice. The smaller menu can miss good actions, and the larger one can send several copies of one action to the final.

## Compare at Equal Simulation Counts

The [Rust example](../../../crates/validation/examples/sampled_width.rs) pairs the starting state, the proposal at each root slot, and the fresh simulator draws for that slot. Each budget starts a new tree. All runs use zero leaf estimates and the default UCT coefficient. `Uct` widens by visits and recommends the visit leader. `Auto` opens the whole square-root menu before cutting. `Fixed8` offers eight slots. Both halving rules keep at least two finalists and play the best surviving mean.

**Lower loss is better.** Each ± is one standard error of the paired difference across seeds. Every visit in this study used one new simulator call. Costs per Pendulum episode are 200 times the listed budget. There were no neural network calls.

| Task | Visits | UCT | Auto | Fixed8 | Auto − UCT | Auto − Fixed8 |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic control | 16 | 0.0789 | 0.0793 | 0.0257 | +0.0004 ± 0.0033 | +0.0536 ± 0.0065 |
| | 64 | 0.0401 | 0.0405 | 0.0255 | +0.0005 ± 0.0034 | +0.0150 ± 0.0025 |
| | 256 | 0.0244 | 0.0278 | 0.0336 | +0.0033 ± 0.0027 | −0.0058 ± 0.0030 |
| Noisy control | 16 | 0.0708 | 0.0932 | 0.0653 | +0.0224 ± 0.0057 | +0.0280 ± 0.0090 |
| | 64 | 0.0211 | 0.0259 | 0.0247 | +0.0048 ± 0.0021 | +0.0011 ± 0.0006 |
| | 256 | 0.0114 | 0.0123 | 0.0183 | +0.0009 ± 0.0010 | −0.0060 ± 0.0017 |
| Contracts | 16 | 1.697 | 1.702 | 1.421 | +0.006 ± 0.068 | +0.282 ± 0.120 |
| | 64 | 0.965 | 0.787 | 0.787 | −0.178 ± 0.051 | 0 |
| | 256 | 0.384 | 0.196 | 0.565 | −0.188 ± 0.044 | −0.369 ± 0.063 |
| Pendulum | 16 | 1,340.2 | 1,380.9 | 1,521.5 | +40.7 ± 4.0 | −140.6 ± 61.0 |
| | 64 | 1,218.8 | 1,321.1 | 1,325.1 | +102.3 ± 40.3 | −4.0 ± 2.9 |
| | 256 | 1,177.2 | 1,210.4 | 1,250.2 | +33.2 ± 5.8 | −39.7 ± 5.8 |

The first two tasks use [six-step quadratic control](continuous.md#compare-with-mctsjl) with uniform starts and the [regulator](../../../src/learning/linear/regulator.rs) scoring first-action regret. Only the one-step [Contracts](adaptation.md#estimate-the-uct-coefficient-in-return-units) experiment isolates initial width between halving schedules. It samples uniformly with replacement from eight contracts. In a deeper tree `Fixed8` also changes interior widths. Switching to UCT changes allocation and the recommendation rule.

For [Pendulum](../../../crates/envs/src/classic.rs), sample uniform torques and plan eight steps ahead at discount 0.99. Loss is negative undiscounted return over the full episode. At 64 visits `Auto` lost to UCT on 30 of 32 starts. The median paired loss was 74.9. On seed 91000014 UCT achieved −2.6 and `Auto` achieved −1,335.2, pulling the mean difference upward. On seed 91000024, raising the `Auto` budget from 64 to 256 lowered return from −1,528.6 to −1,572.0. Keep UCT as the default.

## Separate Coverage, Elimination, and Readout

For Contracts, `Auto` offered a true optimum on 104, 170, and 223 of 256 roots. `Fixed8` did so on 170 at every budget. At 16 visits the narrower menu raised the mean loss of the **best offered** contract by 0.742. Better ranking within the menu recovered 0.461. Seed 91000117 missed the optimum entirely. At 64 visits the two halving schedules agreed on every loss.

The indexed proposal prefix preserves earlier proposals as the budget grows. The regret of the best offer can only stay the same or fall. Actual regret increased on 16 roots from 16 to 64 visits and on 17 from 64 to 256. The earlier [incremental mean](menus/means/README.md) gave 15 and 15. The improved arithmetic preserves more exact ties. A different survivor can still raise regret. The [regressions](../../../crates/validation/examples/sampled_width/tests.rs) distinguish several causes.

- On 91000231 the best available contract scored three successes in seven draws, tied with two others for one remaining place. It lost the cut. Regret rose from 0.093 to 3.780.
- On 91000009 the 64-visit winner, contract 3, tied one copy of contract 6 at 21 successes in 28 draws. Another copy of 6 had 24. The 256-visit final contained only copies of 6. Regret rose from zero to 1.103. On 91000150 the previous winner survived but lost the final on sampled means.
- [Pooling](../../../src/sampled/_pooling.rs) the final two slots cannot change the physical mean winner. Either they name the same action or their means stay unchanged. Reopening **all** slots and pooling by physical action rescues contract 3 on 91000009. It also admits early losers. On 91000094 contract 6 wins on one success in two draws against ten in 21 for contract 1. Contract 6 has the lower true success rate. An earlier build selected contract 0 before reopening. At the second cut two actions had three successes in seven draws. The incremental means differed by one unit in the last place. Summing before division restores the tie and lets the seeded order decide it. Merging before a cut would change who receives later draws and needs a fresh allocation comparison.

## Isolate the Effect of a Partial Final Round

Give every action a reward of −1 for eight steps at discount one. The exact value of every action is −8. The [constant-tail tests](../../../crates/validation/examples/sampled_width/tests.rs) use five root proposals, one cached transition per action, and square-root widening at each decision. After one visit to each proposal, two finalists divide the remaining visits. One receives an extra visit. A zero estimate at a newly expanded leaf makes a path ending at depth `d` worth only `−d`.

| Budget | Final Visits | Depth of Extra Visit | Mean with Extra Visit | Other Mean |
|---:|---:|---:|---:|---:|
| 18 | 8 and 7 | 3 | −19/8 | −16/7 |
| 20 | 9 and 8 | 3 | −22/9 | −19/8 |
| 22 | 10 and 9 | 3 | −25/10 | −22/9 |
| 24 | 11 and 10 | 2 | −27/11 | −25/10 |

At the eleventh visit to a root action, its cached successor receives its tenth visit. Widening opens the fourth action there, so this simulation stops one step earlier. The extra visit now **raises** the sampled mean. With the same budgets and the exact leaf value `−(8 − d)`, every root mean stays at −8.

Giving root slot zero a first-step bonus of 1/64 makes it the unique optimum. At budget 22 on seed 0 it gets the extra visit and loses. At budget 24 on seed 1 its rival gets the extra visit and wins. The exact leaf estimate recovers the optimum in both cases, with exactly the same number of simulator requests. This isolates a bias from differing expansion depths. A real task may have variable termination, noisy rewards, and imperfect leaf estimates. Equalizing counts alone cannot make two paths equally deep.

## Stratify the Root Proposals

When the action generator can map a single quantile to an action, use [`rng::stratified_open01`](../../../src/rng/_stratified.rs) to spread the proposals over the distribution. Draw two words once per decision. Pass the same key and the zero-based slot to the function when [`Tree::try_request`](../../../src/sampled/_tree.rs) opens an action. Keep ordinary draws inside the tree unless each interior decision has its own key.

For a power of two `m` and `0 ≤ t < m`, slot `m + t` takes the other half of the interval occupied by slot `t` in the partition into `m` equal intervals. Earlier points stay fixed. Every prefix has counts differing by at most one in any partition into a power of two equal intervals up to 2⁵². A lookup takes one iteration per set bit of the slot number and stores no previous points. It leaves the number of slots, the visit schedule, and the recommendation rule to the caller.

The first word applies a common digital shift. Given any second word, a uniform independent shift makes each slot uniform over the same 2⁵² open-interval midpoints. The slots are correlated. With ideal independent random bits for each refinement, the chance of missing a fixed target set in a fixed prefix is at most the independent sampling probability. To see this, let `l` and `r` be the conditional probabilities of missing in the two halves. Each half follows the same rule. A prefix of length `2k` assigns `k` points per half. An odd prefix gives the surplus to a random half. Induction bounds the miss probability by `(lr)ᵏ` or `(lr)ᵏ(l+r)/2`, respectively. Use `lr ≤ ((l+r)/2)²` to get the independent bound.

The implementation derives offsets from one seed with the SplitMix64 finalizer. The ideal independence proof does not certify a specific sequence of generated samples, an adaptive stopping rule, or a final policy. Consider what happens if only the shift varies while the second word stays fixed. In a 16-bin partition the first two bins have indices `i` and `i XOR d` for some fixed nonzero `d`. The pair hits the set of bins `{0, d}` with probability 2/16, versus `1 − (14/16)²` for two independent draws. Draw both words afresh at each decision.

Applying the same sequence to several coordinates can constrain a vector to a curve. For tiny categorical probabilities use [`Rng::weighted_index`](../../../src/rng.rs), which can refine the draw past a single floating-point quantile.

### Paired Loss on Fresh Starts

Both methods use the same first proposal and 52-bit midpoint precision. Only the root proposal sequence changes. Each variant made 14,343,168 simulator requests and zero neural network calls. The table gives stratified minus independent loss. Average the three paired differences for each start first, then report the mean and one standard error across starts.

| Task | Starts | UCT | Auto | Fixed8 |
|---|---:|---:|---:|---:|
| Deterministic control | 512 | −0.0161 ± 0.0025 | −0.0209 ± 0.0026 | −0.0185 ± 0.0023 |
| Noisy control | 512 | −0.0195 ± 0.0021 | −0.0273 ± 0.0027 | −0.0224 ± 0.0025 |
| Contracts | 512 | −0.355 ± 0.053 | −0.297 ± 0.045 | −0.414 ± 0.050 |
| Pendulum | 64 | −17.5 ± 7.2 | −12.1 ± 7.6 | −16.1 ± 5.4 |

At 64 visits the eight stratified slots offered the optimal contract on every start, versus 169 of 256 under independent sampling. The stratified method incurred more regret on 52 starts, including 39 where independent sampling chose the best contract. The 64-visit comparison uses `Auto`.

The historical failure on 99600089 has changed. An incremental mean split a cutoff tie between slots with six successes in seven draws. The stratified policy selected contract 6 with regret 2.029. With the current accumulation, both methods choose contract 5 with zero regret. The regression covers the old arithmetic, the new choice, and losses on the entire panel.

In Pendulum at 25 visits, stratification raised `Auto` loss by 16.15 ± 8.62 and lost on 22 of 32 starts. On 100600024 the loss increased from 1,376.8 to 1,478.3. A five-slot menu gets one visit per slot before the first cut. With zero leaf values, the only action-dependent term is the immediate torque penalty. The [regression tests](../../../crates/validation/examples/sampled_width/tests.rs) retain this loss.

### Cost of Stratification

On one Arm64 CPU, generating quantiles alone added a median 2.2 to 4.2 nanoseconds per slot at widths 4, 5, 8, and 15, rising to 9.5 nanoseconds at width 257. This can matter for large, cheap one-step sweeps. Full searches included random draws, simulation, and action selection. We timed `Uct` and `Auto` on all four tasks at 16, 81, and 256 visits. The median paired time ratio ranged from 0.992 to 1.006 (stratified over independent). The ratio of P95 block times ranged from 0.988 to 1.010 and the ratio of decisions per second from 0.995 to 1.007.

This release-build probe shuffled method order within 31 matched blocks after two warm-ups. A block ran one 200-step Pendulum episode or enough searches for at least 8,192 simulations. P95 describes whole blocks. Individual decision latency, neural inference, and GPU costs remain unmeasured.

## Reproduce

The alpha reran the three quality panels on the original seeds. The [comparison script](sampled-width/review.py) rebuilds both loss tables from the [original proposal](../../../crates/bench/measurements/index.md#budget-sampled-width), [independent](../../../crates/bench/measurements/index.md#budget-sampled-width), and [stratified](../../../crates/bench/measurements/index.md#budget-sampled-width) CSV files. Use `--readme` alone to check the archives with the standard library. The timing section describes the original measurement.

```sh
cargo test --locked --release -p arbolearn-validation --features tuning --example sampled_width
cargo run --locked --release -p arbolearn-validation --features tuning --example sampled_width > width.csv
cargo run --locked --release -p arbolearn-validation --features tuning --example sampled_width -- iid > iid.csv
cargo run --locked --release -p arbolearn-validation --features tuning --example sampled_width -- stratified > stratified.csv
python3 -BS docs/performance/budget/sampled-width/review.py --readme --raw .
```

The 7,200 rows use seeds 91000000 through 91000255, with only the first 32 for Pendulum. Pair rows by task, seed, and budget. The `oracle` column is the least regret among sampled slots, blank for Pendulum. `samples` counts accepted simulator requests and `nonterminal` counts those with a positive continuation discount. The Arm64 and x86-64 release runs produced identical CSV files. Other builds can redirect later visits after small numerical changes in dynamics or rankings.

The `iid` and `stratified` runs each produce 14,400 rows. Pair them by task, seed, budget, and mode. Seeds 99600000 through 99600255 use 16, 64, and 256 visits. Seeds 100600000 through 100600255 use 25, 81, and 225 visits, exercising non-power-of-two widths. Pendulum uses the first 32 starts in each panel.
