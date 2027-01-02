# Exact Scans for Two-State Switching

**A changing greedy action need not force a sequential sweep.** For two states with two common successor probabilities, a clipped affine function carries the difference between the next state values. Composing these functions preserves their form even if a transition reverses the slope. A balanced scan can evaluate every hard decision. Generic stochastic transitions can require exponentially many linear pieces. The [proof](proof.md) gives the boundary and explains why the same scan can disagree with a recursive policy update.

## What the Scan Computes

Let x be the difference between the next values of state one and state zero. Removing their common base value leaves the score `reward + probability × x` at each action. At each state maximize over actions. Subtract the maximum in state zero from that in state one. The [recognizer](scan.py) checks whether the resulting map has a single varying segment. For the two switching tasks the maps are

```text
Wait      max(0, x − 1/(4H))
Switch    b_t + clamp(x, −1/2, 1/2).
```

The [protocol](protocol.md) fixes the rewards and terminal condition. The other three models admit a simpler representation on reachable inputs. The action with the larger immediate reward is always optimal, so its affine map suffices. This property depends on the reward sequence and the terminal difference.

The [hard reference](hard.py) scans the difference maps from the terminal back to the root. Given each next difference, it computes the two action gaps and the payoff in state zero relative to its next value. A second scan adds these increments to recover the common base. Add the difference to recover the value in state one. At a tie select the first slot.

This construction has direct precedents. [Pipelining Saturated Accumulation, Section III](https://nachiket.github.io/publications/sat-accum_trcomp-2009.pdf#page=5) composes translations with lower and upper clipping and uses a parallel prefix. That unit slope case already covers Switch. [Theorem 2 of the parallel dynamic programming study](https://arxiv.org/pdf/2104.03186#page=4) combines optimal costs conditional on both endpoints. Maximizing rewards gives the matrix comparison below. The [parallel decoding construction](https://arxiv.org/pdf/2102.05743#page=7) uses the analogous maximum over intermediate states.

## Exact Results

At all 20 inputs the scan returned every state value, gap, and action of independent rational backward induction. The table gives counts at horizons 32, 128, 512, and 2048 in order. The Changed column counts decisions that differed from the first action maximizing immediate reward. Each horizon has 2H decisions. Peak is the largest absolute difference between the state values over time, including the terminal. Only displayed peaks are rounded.

| Model | Exact Ties | Changed | Peak |
| --- | --- | --- | --- |
| Reset | 0, 0, 0, 0 | 0, 0, 0, 0 | 1, 1, 1, 1 |
| Stay | 0, 0, 0, 0 | 0, 0, 0, 0 | 1.93454, 1.76136, 1.42297, 1.86963 |
| Flip | 0, 0, 0, 0 | 0, 0, 0, 0 | 1.97949, 1.97949, 1.92662, 1.39245 |
| Wait | 32, 128, 512, 2048 | 32, 128, 512, 2048 | 1, 1, 1, 1 |
| Switch | 0, 0, 2, 10 | 3, 20, 50, 188 | 1, 1, 1, 1 |

Wait and Switch have deterministic successors. For each time, a two by two matrix stores the best reward for each pair of states, with unreachable entries treated as minus infinity. Composition takes the maximum over intermediate states of the sum of two entries. This independent matrix scan returned identical full values in all eight cases. It needs only one scan. The result gives no reason to prefer a scalar scan unconditionally.

## Work and Dependency Depth

The Python code executes the schedule on one CPU. Count a simultaneous batch of compositions or applications as one dependency stage. For H = 2ᵏ with k ≥ 1, the upward pass stops with two maps and uses H−2 compositions over k−1 stages. On descent each right child receives the segment's terminal input. Applying its map gives the left child's input. This uses H−1 applications over k stages. One final application gives the root. Both passes keep O(H) entries. Width and cost per entry depend on the representation. Rational operands can grow with H.

| H | Compositions per Scan | Applications per Scan | Stages per Scan | Two Scans and Final Addition |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 30 | 32 | 10 | 21 |
| 128 | 126 | 128 | 14 | 29 |
| 512 | 510 | 512 | 18 | 37 |
| 2048 | 2046 | 2048 | 22 | 45 |

The last column excludes initial map construction. Readout of the actions and state zero increments can run alongside the first scan's last application. It uses 2H local comparisons. The second scan uses scalar addition throughout. Recovering the second state's values requires a final batch of additions. These counts describe dependencies without charging device launches, latency, or memory traffic. The matrix control spends up to eight additions and four maxima per composition and four additions and two maxima per application. A serial backward sweep visits H levels, with two action comparisons at each. When the optimal actions are fixed, a single affine scan on both values is also possible.

## Limits as an Initial Estimate

These are [analytic checks](proof.md) of the raw reverse KL rule at the stated penalties. The executable comparison never runs a soft solver.

- **Reset, Stay, and Flip.** For every horizon and every positive penalty up to 1/4, even the true soft values give the same greedy choices as immediate rewards. Agreement on those choices alone says little about convergence of the values or policy probabilities.
- **Wait.** The hard root continues in state one. The soft root stops at penalty 1/4 for all four horizons. At 1/64 it continues for 32 and stops for 128, 512, and 2048. At 1/4096 and at 1/(4H) all state one actions continue. State zero always ties.
- **Switch.** At any positive penalty up to 1/64 the greedy root action in state zero agrees with hard optimization for every continuation beyond time 16. At any penalty of at least 1/4 the choice reverses regardless of that continuation. An exact hard scan alone cannot stand in for the [soft recursion](../temporal/protocol.md).

The result supports a specialized execution strategy when the transition structure is known and the target is hard optimization. It does not establish a new search default, a hardware speedup, or a guarantee for a learned initialization.

## Reproduce

Use Python 3.11 or newer from the repository root. The [tests](test_clamp.py) check exact composition, coverage of the clipped class, the exponential counterexample, the periodic bounds, and the sign changes with rational inequalities. No data, model weights, or third party packages are required.

```sh
d=crates/bench/compare/compute/parallel/clamp
python3 -BS "$d/test_clamp.py"
python3 -BS "$d/hard.py"
```

The protocol SHA-256 before the hard calculations was `1153eb3b98e4a0f9b7fff3965e816cdcaae9432f67ca793cd042773202cddfed`.
