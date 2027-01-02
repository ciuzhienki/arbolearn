# The Value of Learning a Shared Hazard

**Skip the probes when the three exposed moves each have at least a 2% chance of a fall.** On this Bridge, take fast steps to position 15, then slow steps. That policy maximizes expected return even against a planner that knows the exact hazard and the time left. The bound requires known geometry, costless decisions, and the [original score](../score.rs).

## What Is Known

The [rules](../task.rs) start at zero, end at 18, and charge one per step up to 64 steps. A fall costs another 99 and returns to zero. A slow step advances with probability 1/3 and otherwise stays. Waiting stays. Fast steps advance for certain before position 15. At 15 through 17 each fast step falls with probability p and otherwise advances. A skill repeats fast until a fall, the goal, or timeout. One can reproduce it with individual steps. There is no bonus for arrival or penalty for missing the deadline beyond elapsed time.

Here the positions, all other transitions, and the shared nature of p are public. The law draws p once per task. Conditional on p, trials are independent. The agent knows the prior but never sees p. This gives it more structure than the [learned controllers](../commitment/README.md) had. Give every comparator that same information. The calculations below use continuous uniform priors and exact transition probabilities. They require no saved samples.

## Screen before Sampling

All eight fixed tables go fast to 15. The three letters then give one command per position, including on every retry. F means fast and S means slow. Choose the table with the best prior mean return. Reversing the order of integration and optimization gives the information ceiling.

```text
Value of perfect information = E[max over tables V(p)] − max over tables E[V(p)]
```

Only the offline calculation can choose with knowledge of p. The last column also allows the informed controller to use the remaining time, against the same fixed baseline. It therefore bounds the combined advantage of knowledge and extra flexibility. Intervals enclose exact integrals by rational arithmetic. They describe numerical precision.

| Prior | Best Fixed | Mean Return | Perfect Information | With Time Left |
| --- | --- | ---: | ---: | ---: |
| Rare, .002 to .02 | FFF | −21.932732 | [.11583587, .11583595] | [.11584386, .11584396] |
| Middle, .02 to .12 | SSS | −23.999998 | 0 | 0 |
| Delayed, .12 to .45 | SSS | −23.999998 | 0 | 0 |
| Continuous, .002 to .45 | SSS | −23.999998 | [.08771388, .08771389] | [.08771420, .08771421] |
| Outer (equal mixture of Rare and Delayed) | SSS | −23.999998 | [1.09155056, 1.09155061] | [1.09155456, 1.09155461] |

**A necessary condition for more work** is that the relevant ceiling exceed the desired gain plus the net added cost per deployment, in return units. For Continuous even a cost of .09 exhausts the opportunity. Outer hides the component label. Replacing a continuous range with two separated bands changes the decision problem.

## Why the Upper Two Bands Need No Probes

Let C(s,n) be expected cost under SSS with n steps left. Earlier progress weakly dominates waiting. Before the exposed region a fast step is certain. Within it, one fewer slow advance saves at most one geometric waiting time with mean three. At an exposed position s, the extra cost of one fast step instead of slow, followed by SSS with n steps left, is

```text
p [99 + C(0,n) − C(s+1,n)] − (2/3) [C(s,n) − C(s+1,n)].
```

For n at least seven, C(0,n) is at least seven and C(s+1,n) is at most six. The first term is at least 100p and the second at most two. For n at most six, C(0,n) equals n and the second term is at most `2 (1 − (2/3)^6)`, below 1.98, by truncating that geometric wait. Thus at p at least .02 a single deviation cannot improve return at any horizon. Backward induction gives optimality. This is a sufficient condition.

## What Finite Evidence Can Buy

As an optimistic experiment allow n direct probes of an exposed fast step before choosing a table. For each possible number k of falls, integrate each full table cost against the prior times `p^k (1−p)^(n−k)` and minimize. This preserves the common p across retries. Average over counts with their binomial weights. A stream of at most n paid primitive transitions can be generated from those n trials and independent random draws for known moves. Hence these gains also bound any such data collection followed by a choice among the eight tables. These are **total direct probes**, unlike a budget per root with calibration.

| Prior | Gain at 24 | Gain at 96 | Gain at 192 | Change in Any Fall at 96 |
| --- | ---: | ---: | ---: | ---: |
| Rare | .000011 | .000640 | .002862 | −.0216 percentage points |
| Continuous | 0 | .029957 | .054158 | +.0679 percentage points |
| Outer | .729148 | 1.027775 | 1.035055 | +1.5653 percentage points |

On Continuous the first strictly positive gain occurs at **66 trials**. At 65 every count favors SSS. At 66 only zero falls change the choice to FSS, for a mean gain of .000693. Earlier counts cannot do better because extra samples can be ignored. Even 96 probes cannot justify a target of .05. At 192 the same illustrative target leaves .004158 for all additional costs.

### Counterexamples

- At 96 the Continuous choice is FFF after zero falls and SSS otherwise. Evaluating that same decision against SSS separately, it gains 1.16204 on Rare, loses .07494 on Middle, and loses .0000066 on Delayed. On Rare it adds .9864 percentage points of fall risk. Both this increase and the pooled Outer increase exceed a .5 point margin. The margin illustrates a possible veto.
- A severe policy has expected reset return below −200. Only FFF can cross this line, at p between .338546112 and .338546113. Applying the fixed Rare winner to Delayed therefore produces severe policies on 33.774% of laws. Such a change of prior breaks the sampling assumptions.
- At p equal to .02, charging .1 per command makes the complete fast skill cheaper than SSS with separate decisions, 25.351 versus 26.400 including elapsed costs. This reverses the comparison of those two implementations.

## Verification and Decision

[The solver](envelope.py) uses polynomials. With m entries into the exposed region, a path has at most `min(3m, 64−15m)` risky moves, at most nine. On a probability interval rescale p to a coordinate x in [0,1]. In the nonnegative basis `x^i (1−x)^(d−i)`, taking the minimum at each coefficient gives a lower cost bound. Choosing one action for the interval gives an upper bound. For fixed tables do this at the root. For decisions with time left do it inside the backward recursion. Bisect the interval with greatest integrated gap until the total mean gap is at most 0.0000001. [The screen](screen.py) bounds severe risk by the mass above the lower crossing times the binomial probability, there, of seeing at most the largest count selecting FFF.

Run from the repository root with standard library Python 3.11 or later. The tests include forward propagation at ten distinct probabilities, full backward optimization at all 18 positions, and separate binomial integrals at 65 and 66 trials.

```sh
d=crates/bench/compare/compute/risk/shared
python3 -BS "$d/test_shared.py"
python3 -BS "$d/screen.py"
```

The known structure supports **level 4**, a conditional recommendation for SSS under the stated bound. The unknown case supports **level 1**, further study where attainable gains cover costs and risk. The dependence on the prior, the transfer losses, and the absence of deployment measurements weigh against an experimental library option, a formal algorithm, or a general default.
