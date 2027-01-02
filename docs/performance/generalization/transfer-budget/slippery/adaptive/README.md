# Probe Risk Throughout a Skill

The [previous readout](../README.md) vetoed a command when any simulation began with a fall. In the same 1,024 comparisons it improved mean return 759 times, tied 149 times, and lost 116 times against the ordinary UCT vote. We reproduced every choice. **Paying for additional probes removed all 116 losses** under both uniform and adaptive allocation. Using a posterior on the original visits alone still lost 119 comparisons.

The [protocol](protocol.md) fixes two menus, two primitive-call caps, and 37 starts. A comparison is one seed, menu, and cap. Its return averages the 64-step expected undiscounted rewards over all starts. We then repeated the comparison on 256 new seeds. Every method spends the same number of primitive simulator calls per start. The goal stops an episode. A fall sends the agent to reset and costs 100. A policy can fall several times.

## Local Decisions on the New Seeds

| Rule | Return | Goal | At Least One Fall | Expected Falls | Reset Goal | Losses vs. Full |
|---|---:|---:|---:|---:|---:|---:|
| Full UCT | -556.83 | 11.38% | 75.14% | 5.030 | 0.49% | 0 |
| Any immediate fall | -369.35 | 13.99% | 55.98% | 3.143 | 0.98% | 113 |
| Posterior on existing visits | -364.51 | 14.02% | 54.94% | 3.094 | 0.99% | 112 |
| Uniform probes | -58.89 | 20.12% | 1.66% | 0.024 | 2.37% | 0 |
| Adaptive probes, first step | -59.56 | 20.38% | 2.01% | 0.031 | 2.43% | 0 |
| Adaptive probes, full command | -57.46 | 20.39% | 0.66% | 0.010 | 2.45% | 0 |

Adaptive beat Full on all 1,024 fresh comparisons. Against Any it won 989, tied 9, and lost 26. On the historical data the corresponding counts were 995, 5, and 24. Averaging across starts hides losses at 78 of 37,888 individual fresh starts against Full. A zero count at the comparison level does not imply safe behavior.

The extra evidence explains most of the change. Adaptive spent an average of 130.81 calls on probes across caps, compared with 216.02 for Uniform. It used the remainder for tree search. The mean gain over Uniform was 1.42 with paired standard error 0.26. The gain over first-step probes was 2.10 with standard error 0.24. These standard errors cluster the four comparisons for each seed.

| Menu | Calls | Adaptive Minus Uniform | Adaptive Minus First | Selected Risky Commands |
|---|---:|---:|---:|---:|
| Primitive | 96 | +0.68 ± 0.31 | 0 | 8 |
| With skill | 96 | +4.81 ± 0.97 | +3.85 ± 0.66 | 25 |
| Primitive | 768 | +0.17 ± 0.14 | 0 | 0 |
| With skill | 768 | +0.04 ± 0.14 | +4.54 ± 0.67 | 0 |

The table gives means ± one paired standard error. The larger cap gives little evidence for a return advantage over Uniform. Checking the whole skill matters at both caps. From state 24 the first step is safe, but the probability of a fall on the second step is 1/9. On the fresh panel, 33 selected commands had positive failure probability despite no observed failures. Across selected commands the posterior predicted a mean risk of 0.218%, above the exact 0.024%. This is a useful ordering heuristic with limited calibration. These command risks differ from the episode probabilities in the first table.

## Risk before and after Selection

The [calibration table](../../../../../../crates/bench/measurements/samples.md) (`calibration.tsv`) also counts the candidates that lost the vote. Across 156,672 fresh Adaptive candidates, the mean predicted probability of a fall was 11.20% and the exact mean was 8.69%. The posterior reduced root mean squared error from 0.14380 for raw frequencies to 0.09216. Among the 117,872 candidates with no observed fall, 112 still had positive risk. In that subset the posterior had slightly higher error than raw frequency (0.00835 vs. 0.00781). The selector chose 33 of those 112. All 37,888 selected candidates had zero observed falls.

The posterior gives equal prior probability to a safe command and a command with uniformly distributed failure probability. After `n` clean observations the predictive risk is `1/(n+2)²`. After `k` positive failures in `n` trials it is `(k+1)/(n+2)`. Early stopping, command selection, and the mix of transition laws matter when assessing calibration. Empty strata have blank estimates in the [calculation](calibration.py).

## Sharing a Model Across Starts

The local rule reached the goal from reset only 2.45% of the time. For the separate shared-model result, we reused the same adaptive probes across all 37 states and computed 64 rounds of empirical backups. Each state now has access to evidence collected elsewhere. The call budget stays fixed, while the information and CPU cost change. For a command with no observed falls, the posterior adds an expected penalty. The backup keeps the observed successors, so it does not generate a reset branch for that unseen event.

On new seeds the pooled policy scored -40.99 with 73.65% completion, 42.87% completion from reset, and a 0.61% chance of at least one fall. Using raw failure frequency gave -41.00, 73.52%, 42.74%, and 0.59% respectively. Most of this gain comes from planning across starts. This experiment cannot establish the same benefit for an online agent with access only to its current state.

## Changing the Dynamics

The [transfer study](shift/README.md) varies the motion law, discovers skills from trajectories, and charges for learning a mapping on a shuffled graph. It finds many losses on nearly deterministic ground. A [fresh comparison](shift/refit/confirm/README.md) tests a rule that sometimes skips separate probes. Its [reset failures](shift/refit/confirm/tail/README.md) show why the uniform-start mean needs a separate tail check.

## Reproduce

[All results](../../../../../../crates/bench/measurements/samples.md) (`summary.tsv`) include per-panel and combined comparisons, individual losses, posterior diagnostics, reset scores, and completion without a fall. The four `roots-*.csv.xz` archives store seed, state, menu, cap, rule, probe calls, completed visits, discarded calls, ordinary choice, and risk choice. Each command adds its ID, visits, mean, immediate and full-command fall counts, probe count, immediate and full probe falls, and a histogram. A histogram entry `code.count/` uses `code = 2 * (48 * duration + destination) + fell`. The order preserves the UCT vote followed by unvisited slots in legal order.

Run from the repository root with Bash. The [review](review.py) checks the historical choices, recomputes all frozen policies, and verifies the backwards recursion against a forward pass on selected seeds. The [tests](test_review.py) cover the two-step hazard, repeated falls, budget accounting, and seed 3277006.

```sh
set -e -o pipefail
d=docs/performance/generalization/transfer-budget/slippery/adaptive
(cd "$d" && sha256sum -c protocol.sha256 && sha256sum -c records.sha256)
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/test_review.py"
python3 -BS "$d/calibration.py" | diff -u "$d/calibration.tsv" -
for seed in 3277001 3387001 4077001 4187001; do
  ARBOLEARN_RISK_FIRST=$seed ARBOLEARN_RISK_COUNT=128 \
    cargo test --locked --release --example generalization control::metered::risk::collect -- \
      --ignored --exact --nocapture --test-threads=1 |
    grep '^risk,' | cmp <(xz -dc "$d/roots-$seed.csv.xz") -
done
```

Omitting both environment variables runs the 16 development seeds. This convenience default was added after collection. Replaying all four explicit seed ranges reproduced the archives byte for byte.
