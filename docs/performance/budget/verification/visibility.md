# Can Independent Episodes Tell Two Policies Apart?

On the slippery cliff, 128 paired episodes miss nearly **60% of the potential gain** from refreshing the model because they show no reward difference. On FrozenLake they usually show a difference, but its sign is noisy. This offline study uses true dynamics only after freezing the policies. It changes no planner defaults.

## Freeze the Alternatives

The [replay](../../../../crates/bench/compare/budget/exit/visibility/replay.rs) pools two independent streams of 16 observations per estimated row, using the first for priors and the second for the critic. Prior calibration uses seeds 510000 through 510063. Panels 9030 and 9031 retain all 256 fits starting at 9030000 and 9031000 respectively.

- S reads the incumbent at 16 visits of a 128-visit schedule at each decision state.
- M continues those trees to 128.
- C collects another 16 observations per estimated row. It pools all three streams, keeps the prior and critic, and restarts at the same 16-visit checkpoint.

As in [paired validation](../verification.md), share slip, payment, and survival draws within each pair from reset. Pairs are independent of each other and the fit. Survival probability 0.9 supplies the discount through 512 decisions. A finished side pays zero thereafter. These policies and panels differ from the earlier experiment.

## Separate Three Reasons for a Missed Gain

Let D be a paired return difference, candidate minus incumbent, and Δ its mean. The [product chain](../../../../crates/bench/compare/budget/exit/visibility/moments.rs) computes the probabilities of ever taking different actions and ever receiving different rewards in a pair. Call the latter B. Different actions can give identical rewards, and different rewards can cancel.

For a check that switches only on a strictly positive sum over 128 pairs, the expected gain on one fit cannot exceed

```text
max(Δ, 0) × [1 − (1 − B)¹²⁸].
```

The bound gives a perfect judge the sign whenever rewards differ. It excludes rules that switch on ties or use other evidence. The first two percentages weight missed fits by their share of Σ max(Δ, 0). The third gives the share with 0 < Δ < √(Var(D)/128). It measures noise, without implying a wrong decision. These shares overlap. The last three columns are mean gains against S before validation costs.

| S to C | Panel | No Different Action | No Different Reward | Below One SE | Always C | Upper Bound | Strict Check |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lake | 9030 | 0.01% | 0.17% | 84.31% | +.002850 | +.003787 | +.002389 |
| Lake | 9031 | 0.01% | 0.22% | 78.97% | +.003110 | +.003619 | +.002441 |
| Cliff | 9030 | 2.48% | 59.93% | 100% | +.002465 | +.001185 | n/a |
| Cliff | 9031 | 2.44% | 58.94% | 100% | +.002227 | +.001205 | n/a |
| Contracts | 9030 | 0% | 0.01% | 0% | +.018403 | +.019258 | +.019258 |
| Contracts | 9031 | 0% | 0.01% | 0% | +.006870 | +.009423 | +.009423 |

**Cliff.** At seed 9030000 a pair reaches different actions with probability .50214 and different rewards with probability .00418. A 95% chance of seeing at least one difference takes 5 and 716 pairs respectively. Across the two panels, M lost .00780 and .00889 against S. C improved both times, and even the perfect judge fell short of always deploying C.

Replace 128 by a common n on every changed fit. The first n for which the panel mean upper bound reaches max(0, mean Δ) is `minimum_pairs`. On Cliff, S to C needs at least **484 and 364 pairs**, averaging 7,908 and 5,975 extra real steps per fit. This condition assumes free validation and a fixed sample count.

**Changing how the two cliff policies share slip draws cannot close the gap.** Keep a common survival clock independent of the task. Let L be the expected total steps for both policies and J their summed expected return. Every live step pays −1, with an extra −99 per fall. Different rewards require a fall or one policy finishing while the clock continues. Expected falls equal (−J − L)/99. A policy ending after T steps contributes E[0.9^min(T,512)] to the bound for the second event. Summing the geometric series over both policies gives 2 − 0.1 L. Thus B is at most the sum of these bounds, capped at one. Even this looser `any_slips_upper` limits the 128-pair gains to .001934 and .001924.

**Variance.** With current difference d and successor moments μ′ and m′, average d + 0.9 μ′ and d² + 0.9 (2d μ′ + m′) over shared outcomes. The survival indicator squares to itself. Check the resulting mean against separately evaluated policy scores within 1e−9.

**Lake and Contracts.** Lake differences can only be −1, 0, or 1. Recover the probabilities of ±1 as (E[D²] ± Δ)/2 and convolve 128 times for the strict check. On Contracts the same uniform draw pays the better contract whenever it pays the worse one. Any difference has the correct sign, so the bound is attained under this coupling. On Cliff two moments cannot determine the sign probability.

## Decide When to Buy More Work

A separate experiment used the [first exit calculation](../exit.md) on each stream to compare S with the highest-prior rival. Both votes share the incumbent, rival, and critic. R keeps S if both favor it, continues to M if both prefer the rival, and uses C otherwise. All C jobs in one fit share one purchase.

A swaps jobs between adjacent fits at the same state, preserving quoted work per pair. Mean R−A stayed positive on all six panels under every single-pair omission. K also requires matching incumbents and rivals. R−K gave three negative means, two zeros, and one gain of .000046. K can change purchases and rarely swaps on Contracts.

R bought 1,018 blocks on 1,024 grid fits. Always using C achieved higher mean return at lower work in every grid panel. At Lake seed 9030005 both votes rejected action 1 at state 14. R had already bought a block for other states. Using C everywhere changed only this decision and raised return from .052771 to .068891. On Contracts R reproduced C's actions while buying 215 of 512 blocks. It never chose M, which beat C by .02851 and .02967 on the two panels.

R fell below the best retrospective mixture of S, M, and C within its mean cost on every panel. A block costs 95 units per decision state to equate 112 extra visits with a fresh initial row plus 16 visits and collection. Charge actual extra search rows, legal actions checked, outcomes read for the votes, count slots combined, and refreshed outcomes compiled. Results hold with free or double-priced samples. These prices describe work only.

The [shared prefix experiment](active.md) checks whether saved simulator calls can fund a more accurate comparison on two new panels.

## Reproduce

```sh
cargo test --locked -p arbolearn --example budget pooled::exit::visibility::
cargo run --locked --release -p arbolearn --example budget -- --visibility > visibility.csv
python3 -B -S crates/bench/compare/budget/visibility.py visibility.csv
python3 -B -S crates/bench/compare/budget/visibility.py visibility.csv --route
python3 -B -S crates/bench/compare/budget/test_visibility.py
```

The [summary](../../../../crates/bench/compare/budget/visibility.py) includes S to M, C to M, and R to C. Validation skips identical policies. Exposure counts are medians over fits with positive event probability. The routing report uses 128 adjacent pairs for standard errors and omissions. Its gaps use free, parity, and double collection prices.
