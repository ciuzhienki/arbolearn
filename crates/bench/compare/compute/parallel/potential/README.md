# Which Branches Survive a Change of Reward Baseline?

**Moving a reward between adjacent edges can change which particles survive even when every adjusted return stays the same.** In our first example, the chance of choosing the better root action ranges from 24.29% to 81.79% under the raw weight update. Centering the score restores invariance to this change of baseline. A pair of errors in the critic can cause the same swing under centering.

Use this property as a calculation check. These [finite examples](protocol.md) test a mechanism. They establish no general preference for a planner or parent selection schedule.

## What Changes

For an edge with reward r and discount d, define `q = r + d V(next)`. Move a potential difference into the reward and subtract the potential from every estimate, including a partial path's final prediction. At any state all action values shift by one common amount. The [derivation](invariance.md) explains when this preserves the complete [particle tree](../paths/README.md), including its unseen action values and final weight correction.

In [twice sequential search](../twice/README.md), paths from different states compete to provide the next generation of particles. Test three increments to the log weight. The proposal is the prior.

- **Raw** uses `β q`. The offset may differ across parents.
- **Centered** uses `β (q − V(current))`. Both terms have the same offset.
- **Normalized** uses `β q − log Σ p(a) exp(β q(a))`. The two offsets cancel here as well. Centering alone generally misses this probability ratio.

The [authors' code](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/planning/impl.py#L631-L653) provides the first two alternatives via `advantage_softmax`. [Equation 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/oren26a/oren26a.pdf#page=4) uses probability ratios. We use the [reference order of updates](../../../../../../docs/design/details/twice-search.md) in all cases. This isolates the score change from other differences in the released implementation.

## Same Returns, Different Parents

Route can earn six units with an optimal continuation. Safe earns 0.7. Route offers A and B with equal probability. Only A pays, at inner step five. After step four the search has no reliable early signal. It draws parents with replacement for the last step. The two rounds use two and four Route particles. A family that disappears keeps its last estimate of zero.

Let w denote the weight of an A parent relative to B at selection. Use units of `log(2)/10` and the inverse temperatures in the [protocol](protocol.md).

- A potential of f after step one leaves every adjusted return from the inner root unchanged. Raw gives `w = 2^(−f)` because the score on step two shifts by `−f` units.
- Give the critic errors e and `−e` after steps three and four on A. Their contribution to the running mean vanishes by step four. The raw increments also cancel. The centered increments sum to the critic at step four minus the starting estimate, so `w = 2^(−e)`.
- The normalized ratio is one by construction. The first step has equal scores on both actions. Later states have one action each. See the [second example](signal.md) for a different outcome.

Given one A and one B in a two-particle round, the probability of retaining A is `1 − 1/(1+w)²`. Even the two opposite errors with mean zero give average survival 0.66, below the 0.75 at zero error.

| Relative Weight | Hit | Regret in Units | Lost A | Wrong with A Alive | Live Labels | Effective Size |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/4 | 24.29% | 4.0124 | 22.62% | 51.52% | 64.92% | 80.75% |
| 1 | 61.55% | 2.0380 | 4.66% | 32.23% | 70.57% | 100% |
| 4 | 81.79% | 0.9650 | 0.37% | 16.28% | 64.92% | 80.75% |

The [exact totals](../../../../measurements/samples.md) (`results.tsv`) separate three kinds of error. All A proposals are missing with probability 1/64. Lost A counts decisions where A appeared but left no label in either round. A wrong decision with A alive includes a Route score diluted by stale estimates. All three are unconditional. Effective size describes weight concentration before selection. Live labels count distinct initial identifiers left after selection. Both columns divide the totals across Route searches by six. The two extreme rows agree in these columns and differ by 57.50 percentage points in hit rate. For equal frequencies of the two nonzero e signs, the centered rule hits 53.04%.

With no parent draws the running estimates hit 93.75%. Directly averaging completed returns on the same allocation hits 98.44%. Both controls, Raw, and Centered spend 86 transitions and 87 predictions including the root. Normalized spends **92 transitions and 93 predictions** here. Its row checks the formula at w = 1. It makes no claim at equal cost. With b supported actions at all 80 mutations, normalization by expansion would cost `80(b − 1)` extra transitions and predictions.

## Can an Early Signal Help?

In a [separate check](signal.md), the first estimate favors a useful branch and a further choice can introduce errors. One successful descendant suffices. Every method spends 32 transitions and 33 predictions. The normalized rule spends ten calls on siblings. The others can afford another trajectory per arm.

| Rule | Particles per Arm | Later Error | Keep Parents | Draw Parents |
| --- | ---: | ---: | ---: | ---: |
| Normalized | 2 | 0 | 43.75% | 50.75% |
| Normalized | 2 | ±2 | 43.75% | 43.31% |
| Raw or centered | 3 | Either | 57.81% | 53.13% |

The [hit probabilities](../../../../measurements/samples.md) (`signal.tsv`) show that parent selection can help with a useful signal. It loses that benefit under error on the later choice. The additional independent trajectory improves on both outcomes here. The timing of the signal, legal alternatives, critic, and cost of normalization all matter.

## Reuse and Checks

[The adapter](models.py) uses each stored prediction as the potential for Centered. It calls the predictor once per observation, emits the temporal difference as the new reward, and gives the planner a zero critic. Add the initial prediction back for a value in original units. Arbolearn already provides [edge operations](../../../../../../src/utility.rs), [model shaping](../../../../../../src/rl/planning/_potential.rs), and [table shaping](../../../../../device/src/table.rs). No new library interface is needed.

Run from this directory with Python 3.11 or later. No download or training is required.

```sh
sha256sum --strict --quiet -c inputs.sha256
python3 -BS test_potential.py
python3 -BS count.py | diff -u results.tsv -
python3 -BS replay.py
python3 -BS signal_check.py | diff -u signal.tsv -
```

[Counting](count.py) uses inclusion and exclusion. [Replay](replay.py) enumerates ordered parent lists separately and checks 5,805 representative cases in the original two-level search. The [signal calculation](signal_check.py) checks 1,600 cases. [Unit tests](test_potential.py) include terminal boundaries, uneven discounts, and paired searches with identical draws. The exact tables agree on Python 3.11.18 and 3.15.3 on one x86-64 core of [HW4](../../../../measurements/hardware.md). There are no wall-clock comparisons.
