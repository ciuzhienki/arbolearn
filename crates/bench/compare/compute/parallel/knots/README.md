# When Can Two-State Plans Share a Table?

For a known finite horizon with two states and unit discount, the future enters each decision through one number. Let x be the value of state one minus the value of state zero. An action with immediate reward r and probability q of reaching state one scores `r + qx` after removing the common offset. Keeping that offset separately recovers both values.

## Choose a Representation

| Goal | Condition and Result | Details |
| --- | --- | --- |
| Exact maximization | If the difference of the two row maxima is monotone at every step, the number of joint knots in a block is at most the sum at its leaves. The sign can change between steps. | [Proof and costs](proof.md), [serial reference](reference.py), [tests](test_knots.py) |
| Approximate the raw return after reverse-KL policy improvement | On certified intervals with ordered transition ranges, interpolate both coordinates at the same leaf knots. Exact merging keeps every suffix difference error within the largest shifted chord bound. | [Bounds and adaptive cells](chords.md), [algebraic checks](checks.py) |
| Allow changes of direction within a step | Count actual crossings and stop an expensive merge, or compress both coordinates using midpoint queries. The latter spends an explicit error budget at each tree level. | [Extensions and limits](extension.md), [finite checks](folds.py) |

For example, let F₀=max(0,(x−1)/2) and F₁=max(x/4,3x/4). The transition ranges overlap. Yet the slopes of F₁−F₀ are 1/4 below zero, 3/4 between zero and one, and 1/4 above one. The transfer qualifies for exact merging. It has more than one varying segment, beyond the [clipped affine case](../clamp/proof.md).

## Reproduce the Checks

Run from this directory with Python 3.11 or later and the standard library. Keep assertions enabled.

```sh
python3 -BS test_knots.py
python3 -BS test_knots.py --work
python3 -BS checks.py
python3 -BS folds.py
```

In the exact synthetic family, 128 steps give 256 root knots and 2,303 retained pieces over the tree. With two actions per state and a change of direction inside each step, an explicit response curve can require 3ᴴ pieces over H steps. The folded example reaches 81 pieces in four steps. A single terminal pair still permits ordinary backward induction.

These checks cover exact rational cases and selected high-precision samples. The serial code counts work. Parallel latency, floating-point stability, and action accuracy near ties need separate tests. The smooth error bound concerns value differences. It gives no guarantee of matching a [serial device recurrence](../bitwise/proof.md) bit for bit.
