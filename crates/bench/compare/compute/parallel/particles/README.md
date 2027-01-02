# Protecting an Action Can Still Lose Its Warning

**Stop this candidate.** With a fixed number of simulated transitions, reserving one child per root action kept both actions alive. It often removed every warning about the dangerous outcome of B. Giving the warning state a fixed quota from the start earned more at both widths. This [exact screen](protocol.md) tests one stage of parent selection in a stochastic decision. The pools span actions at one root. There are no separate problem instances sharing work, tree updates, or learned predictions.

## Decision

The prior on B is `1/8`. A has mean zero. B pays `1` unless a warning occurs and leads to a severe loss of `−15`. The true warning probability is `1/8`. The hidden chance of loss after a warning is `h`, giving B a mean of `1 − 2h`. The four equally weighted worlds favor B twice and A twice. The oracle earns `0.25` on average.

Fixed assigns half the B paths to each state and combines their sample means with the true probabilities. It led the three fixed controls at each width. The [decision table](../../../../measurements/samples.md) (`gate.tsv`) compares Guard to Fixed. The worst changes occur at `h = 7/8`. Positive risk changes mean more severe losses on fresh deployment.

| Paths | Fixed Mean | Guard Mean | Mean Change | Worst Return Change | Largest Risk Increase |
|---|---|---|---|---|---|
| 8 | 0.15625 | 0.02161 | −0.13464 | −0.59521 | 8.680 percentage points |
| 16 | 0.19434 | 0.02246 | −0.17187 | −0.63023 | 9.191 percentage points |

The required mean gain of `0.01` was possible in principle at either width. Guard missed all three thresholds at both. At width 16 and `h = 1/8`, Guard picked the valuable low-prior action B with probability 98.13% against 94.72% for Fixed. At `h = 7/8`, those probabilities were still 87.35% for Guard and only 3.32% for Fixed. Guard's deployment risk rose to 9.55% against 0.36%. Every severe loss under Guard in this world came after a plan with no simulated loss.

## Where the Evidence Went

Take 16 paths with four warnings among the eight B prefixes. The prior, proposal correction, and positive value signal give each A parent, ordinary B parent, and warning parent relative weights of `56, 28, 1`. The one protected B draw misses the warning with probability `28/29`. The other 14 global slots use a shared uniform offset. Warnings occupy the last `1/141` of their cumulative distribution, so all 14 miss with probability `127/141`. The two pools are independent. The joint miss probability is `3556/4089`, about 87%.

Correction gives a sampled warning child a coefficient of `4089/4376` in B's score, against `1/32` under Fixed. The rare large negative contribution balances the frequent positive scores in expectation. At `h = 7/8` the B score is unbiased in both methods, yet the mean squared errors are 20.91 and 0.109 respectively.

The table gives equal-world means, then width 16 diagnostics. Pruning is the **unconditional** probability that a warning was present and lost all children. Labels count distinct original parents represented at settlement. The last column is deployment risk at `h = 7/8`. See [all 104 cases](../../../../measurements/samples.md) (`summary.tsv`) for the probability of starting or ending without a warning, effective sample sizes, action extinction, and score errors. Subtracting `pruned_warning` from `no_warning` recovers the probability of starting without a warning.

| Method | Mean at 8 | Mean at 16 | Pruning at 16 | Labels at 16 | Risk at 16 |
|---|---|---|---|---|---|
| Direct | 0.06452 | 0.10104 | 0% | 16.00 | 4.33% |
| Keep | 0.09982 | 0.14433 | 0% | 16.00 | 2.45% |
| Fixed | 0.15625 | 0.19434 | 0% | 16.00 | 0.36% |
| Pool | 0.00938 | 0.01824 | 87.93% | 11.23 | 9.80% |
| Local | 0.03196 | 0.05306 | 65.42% | 12.39 | 7.64% |
| Guard | 0.02161 | 0.02246 | 85.23% | 11.16 | 9.55% |
| Route | 0.10875 | 0.13268 | 0% | 11.95 | 2.71% |
| `Strat` | 0.02161 | 0.02246 | 85.23% | 10.75 | 9.55% |
| Trigger | 0.02040 | 0.04872 | 51.98% | 12.63 | 8.18% |
| Policy | 0.04103 | 0.05169 | 66.53% | 10.40 | 7.72% |

Pool lost B entirely in 6.06% and 0.28% of plans at widths 8 and 16. Its empty score of zero still beat a negative A score in 2.20% and 0.11% of all plans. At width 16 Guard prevented extinction while its corrected slot weights gave an effective sample size of 91.95% of the width. That statistic missed the loss of warnings. Reserving one child per occupied state in Route saved every observed warning. Route still trailed Keep at width 16.

Systematic and stratified Guard draws gave the same choice probabilities throughout this grid, with different ancestry and score variance. Interleaving parents changed the width 16 mean to `0.022452`. Removing the tilt in Policy helped at both widths. Skipping the draw at high effective sample size in Trigger helped at width 16 and hurt at width 8. At width 16 and `h = 7/8`, Raw and Ratio introduced B score biases of `+1.108` and `+0.493`. Their decisions changed little. These are diagnostics only.

## Costs and Checks

Each planner pays for `2N` simulated transitions plus independent fresh deployment. Fixed forces the two B states. Others draw `N/2` proposals. Guard takes three selection offsets and its stratified variant takes N. Both use a small value table. Identical states allow grouping by counts when child masses agree. Every clone still gets an independent payout. The forced-state control requires known warning probabilities and a simulator that can choose the prefix state. The result gives no speed claim or guarantee for a simulator lacking that interface.

Run from the repository root with Python 3.11 or newer. No download, random seed, or data archive is needed.

```sh
cd crates/bench/compare/compute/parallel/particles
sha256sum -c inputs.sha256
python3 -BS test_parents.py
python3 -BS particle_screen.py | cmp - summary.tsv
python3 -BS particle_screen.py --gate | cmp - gate.tsv
```

The source and protocol were fixed before enumeration. The tests check four labeled parents on integer offset grids, separate payout coins, empty support, triggers, and readouts. A separate local calculation also checked all 2,080 printed metrics and both decisions by counting integer offsets and recovering correction factors from expected state counts. The printed tables agree byte for byte on `CPython` 3.12.12, 3.14.9, and 3.15.3 on one x86-64 core of [HW4](../../../../measurements/hardware.md). Comparisons use exact fractions before printing nine decimals.
