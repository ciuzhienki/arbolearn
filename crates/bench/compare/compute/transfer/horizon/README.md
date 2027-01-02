# When a Probe Earns Its Cost

For sensor `01123120` and a one-half chance of a reward moving, the best probe changes with the number of decisions left. With four more offers, check whether an old reward moved. With five, choose a route that can distinguish the old maps. **If the probe itself cannot earn a point, it takes six more offers to justify probing at all.** These thresholds depend on the prior, payments, and feedback schedule.

## One Probe before a Batch

Use the [eight routes](../alias/protocol.md#what-a-probe-can-identify) of a three-step binary tree. In source order their endpoint labels are `ACCDBCDE`. Suppose we know which two of the three unique endpoints A, B, and E paid in the source. Local action numbers can change. As in the [original protocol](../alias/protocol.md#data-and-information), the player knows that the target sensor merges exactly one group of endpoints but must infer its members. We relax that assumption in the last example.

Before a batch, draw a map uniformly from the specified possibilities. Independently, with probability q, replace one uniformly chosen paying endpoint with the one unused endpoint. Keep both the map and rewards fixed through the batch. The player knows the model and prior, observes the sensor partition, and never sees the actual draw. We use hypothetical priors for an offline calculation. No fitted policy receives the true change rate from an environment.

An ordinary offer gives two distinct routes drawn uniformly from the 28 pairs. The player chooses one. Each paying route earns one point. A probe can use any one route and reveals whether it pays. This costs one of the available three-step attempts. Count its payment separately as either a scored delivery or an observation that earns nothing.

Allow at most one probe, before any offers. The player commits to a ranking after observing its answer or skipping the probe. There is **no feedback during the remaining offers**. Offers carry no information about the hidden draw.

## A Finite Decision Rule

For probe i let P be its chance of delivering, V its expected delivery per later offer, and U the best expected delivery per offer without a probe. To calculate V, give each possible world its prior weight. For each answer y let `w(j, y)` be the total weight of worlds that give answer y and pay on route j. Then

```text
V = sum over y and pairs (a, b) of max(w(a, y), w(b, y)) / 28.
```

For each answer a single ranking in descending order of those weights attains all the pair maxima. The weights include the probability of the answer, so no normalization by that probability is needed. Ignoring the answer gives the same formula for U with a single branch.

Let n be the number of offers left after a probe and let c equal one for a scored probe or zero for an unpaid probe. Skipping it gives `(n + 1) U`. Probing gives `c P + n V`. Choose the largest of these values across skipping and all eight possible probes. A probe improves on skipping precisely when

```text
n (V − U) > U − c P.
```

This separates the value of more information from the value of playing an unrestricted route. Every alternative uses `3 (n + 1)` primitive steps. Setup is common and there are no learned model calls. Here n counts offers **after** the probe. The [paid feedback game](../feedback/README.md#what-the-player-sees) instead counts all B slots, restricts the probe to the current pair, and charges an extra slot for the answer.

## A Known Map

Suppose the old rewards are at 0 and 4, with 7 as the only possible replacement. Probing 7 detects a change perfectly but leaves the two old routes tied after a change. Probing 0 distinguishes the loss of 0 but leaves two possibilities after a success. The only uncertain comparison then is between 4 and 7. Its unconditional error weight is the smaller of `1 − q` and `q/2`.

| Probe | Immediate P | Later V |
|---|---:|---:|
| Replacement | q | `(13 − q/2) / 28` |
| Either old route | `1 − q/2` | `(13 − min(1 − q, q/2)) / 28` |

Here 13 of the 28 pairs contain a paying route. If the new reward could instead be at either 6 or 7 and either old reward could disappear, every single probe has at least one change that gives the same answer as no change. Detecting a change with certainty then requires more information.

## What a Contradiction Can Reveal

Suppose A and B paid in the source. The [transfer rule](../alias/protocol.md#probes-and-controls) assumes persistence and checks whether a probe rules out every proposed reward set. Two examples show why a move can escape detection.

- Merge C and D and observe `01112113`. Two compatible action orderings predict routes 0 and 4. Two others predict 0 and 7. If the first pair was correct and 4 moves to 7, the second pair now fits **every** reward observation. Even knowing both old source winners cannot distinguish this move from a different map with unchanged rewards.
- Observe `01202031`, which merges A and B under a different ordering. The only compatible map puts the old winners at 2 and 4 with replacement 6. Every proposed score is zero or one. All routes tie in distance from one half, so the transfer rule probes 0. That route always misses. Probing 6 would detect either possible move.

## Two Maps and a Shared Replacement

Suppose A and E paid. Merge their sensor labels. Numbering the observations by first occurrence gives `01123120`. The two compatible maps put the old rewards at either 0 and 7 or 3 and 6. The replacement is 4 in both. Let q equal one half.

In eighths, the two unchanged worlds each carry weight two. Each of the four moved worlds has weight one. Probing 4 detects every move. Probing 0 distinguishes the two maps if nothing moved. When moves are possible, a miss on 0 leaves both maps possible.

| Probe | Immediate P | Later V |
|---|---:|---:|
| 4 | 1/2 | 45/112 |
| 0, 3, 6, or 7 | 3/8 | 48/112 |
| 1, 2, or 5 | 0 | 41/112 |

For example, after a hit on route 0 the nonzero route weights in eighths are 3, 2, and 1. Their pair maxima sum to `7 × 3 + 6 × 2 + 5 × 1 = 38` in those units. After a miss the weights are 3, 3, 3, and 1, giving 58. Thus `V = (38 + 58) / (8 × 28) = 48/112`.

Without information, U is 41/112. If the probe scores, the difference between probing 0 and 4 is `(3 n − 14) / 112`. Both dominate skipping. Route 4 wins through four later offers. Route 0 and its three equivalents win from five onward. If the probe earns nothing, the best probe beats skipping only when `7 n > 41`, or at least six later offers.

## When Both Goals Agree

Now let A and B pay in the source and observe `01120120`. With exactly one merged group it must contain A, B, and E. The possibilities are old routes 0 and 4 with replacement 7, or old routes 1 and 5 with replacement 2. Set q to three quarters.

A probe at 2 or 7 gives an immediate probability of 3/8 and a later value of 186/448. Probing any old candidate gives 5/16 and 181/448. A possible replacement therefore wins on both measures among the probes. A miss there still cannot rule out a move under the other map. Since U is 148/448, a scored probe always improves on skipping. An unpaid one needs `38 n > 148`, or at least four later offers.

## Why the Sensor Assumption Matters

Allow any partition into three labels. Merging B with D and A with E also gives `01120120` under two local action orderings. The extra maps have old routes 1 and 6 with replacement 3, or old routes 3 and 4 with replacement 6. In each ordering, one of 3 and 6 is an old route and the other is its replacement.

Weight all four compatible maps equally and keep q at three quarters. Now U is 268/896. Routes 3 and 6 each give P of 11/32 and V of 318/896. Routes 1 and 4 each give 5/16 and 329/896 and dominate routes 0, 2, 5, and 7 on both measures. The latter pair gains `(11 n − 28) / 896` over the former for a scored probe. Probe 3 or 6 with up to two later offers. Switch to 1 or 4 from three onward. An unpaid probe needs at least five later offers since `61 n > 268` must hold.

## Reproduce the Checks

Run the [exact checks](test_horizon.py) with Python 3.11 or later. They require no records.

```sh
python3 -BS crates/bench/compare/compute/transfer/horizon/test_horizon.py
```

The checks try all 128 action permutations, reconstruct compatible sensor groups, and compare the pair calculation with an exhaustive search over rankings of all possible winners. These examples were chosen after the earlier study. No outcomes from that study determine the thresholds. The optimality calculation assumes the stated prior, deterministic rewards, one optional probe, and a frozen ranking. Repeated probes, learning from earlier offers, noisy rewards, and unknown priors require a different analysis.
