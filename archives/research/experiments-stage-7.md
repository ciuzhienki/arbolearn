# Experiments of the Seventh Stage

These runs test the generalizations of the seventh stage against exact solvers: values and box bounds for `N` players, rewards and discounts on edges, and the rules of chance nodes. The scope and the exit gate are in `docs/staging.md` (stage 7). Every search here holds visits on their path, `Spill::Root`, the default since 14 December 2026.

## Box Bounds for `N` Players

`src/search/_many_tests.rs` searches random trees and graphs of three players, `src/_testing/three.rs`, with utilities in `{0, 1, 2}` so that ties are frequent, and compares every box of every node with the `max^n` values that some breaking of ties gives. Before the change every test failed; after it every box held every such value, every exact node had a single one, and every solved root played an action of the best value. On 300 trees of depth 4 the reference settles the decision at 37 roots, 22 of them through a single value, and the boxes proved 22, since a box keeps every value of a child that its mover might still choose.

`src/search/_rolit_tests.rs` repeats the test on Rolit, the multi-player Othello of the literature on multi-player search (Nijssen, PhD thesis, Maastricht, 2013; Schadd and Winands, IEEE TCIAIG, 2011), implemented in `src/_testing/rolit.rs`: three players on a board of side 4 from 60 positions with 7 empty squares, and four players from 30 positions with 6, at budgets of 32, 256, and 2048 visits, both roots, packets of 1 and 4, and two evaluators. Every box held every `max^n` value of its position. With 20000 visits, 8 of 60 three-player roots were solved, each to an action of the best value. The center of the start is drawn differently by the two sources; the code follows Schadd and Winands.

## Rewards and Discounts

`src/search/_reward_tests.rs` searches random trees with rewards in `[-1, 1]` on every edge and discounts in `[0.5, 1]`, for one player, two with zero sum, and three, with and without chance, and compares every box with the exact discounted value. Every box held it, and every search of small trees with 20000 visits solved its decision, the root becoming exact in 111, 115, and 120 of 120. With the handling of rewards switched off, both tests fail. Two faults turned up on the way: `advance` dropped the constant sum, which `src/search/_reward_tests.rs` now checks, and under rewards the epoch that skips recomputation missed that a new child at the declared range narrows its parent through the reward of its edge, which a check of debug builds caught.

### Solitaire Yahtzee

`src/_testing/yahtzee.rs` implements Solitaire Yahtzee, with the points paid as rewards and the rolls as chance nodes of up to 252 outcomes, and solves it exactly by backward induction over the open categories, the upper total, and whether the Yahtzee box holds 50. Three sets of rules give three published values of the whole game:

| Rules | Solver | Published |
|---|---|---|
| Those of Verhoeff: An extra Yahtzee may be scored in any open category | 254.589609 | 254.5896 (Verhoeff, [trivia](https://www-set.win.tue.nl/~wstomv/misc/yahtzee/trivia.html)) |
| The same, but an extra Yahtzee that earns the bonus must take its upper box while that is open | 254.589373883660 | 254.589373883660, the fraction of Liese and Kelly on the same page |
| No bonus for extra Yahtzees and no joker | 245.8708 | 245.87 (Glenn, *An Optimal Strategy for Yahtzee*, Loyola College, 2006, section 6, which gives 254.59 with both) |

The page prints the fraction as the exact form of 254.5896, but the two differ in the fourth decimal, and the solver matches the fraction to 13 digits only under the second set of rules. Whether its authors meant that rule, the page does not say.

`src/search/_chance/_yahtzee.rs` searches endgames of one to three open categories under all three sets of rules, from starts of turns, which are chance nodes, and from decisions with one or two rolls left, at budgets of 256, 2048, and 50000 visits, both roots, and packets of 1 and 4. Every box of every node held the exact value of its state, every exact node had that value, and the searches that ended solved, 820 of the 3744 of the last turn, all played a best move. None of the endgames with two or three open categories was solved, whose proofs need the whole last turn below each of their outcomes.

## Chance Nodes

The protocols are in `docs/open-questions.md`, deficit tracking and control variate at chance nodes, written before the runs; the code is `src/search/_chance/_experiments.rs`. Each searched 1000 chance states of the dice game of 4 rounds, `src/_testing/dice.rs`, from the chance state as root with packets of one, under an evaluator that gives the exact value plus a fixed noise per state, uniform in `[-0.3, 0.3]`. The error is the squared difference between the value of the root and its expectimax value; the sign test compares the paired errors.

### Deficit Tracking against Sampling

| Budget | Deficit, the Library | Sampled | Library Lower, Higher, P | Sampled, Mean of Returns | Library Lower, Higher, P |
|---|---|---|---|---|---|
| 16 | 0.0670 | 0.0270 | 110, 767, < 0.0001 | 0.0300 | 195, 738, < 0.0001 |
| 64 | 0.0096 | 0.0099 | 376, 504, < 0.0001 | 0.0121 | 493, 439, 0.08 |
| 256 | 0.0064 | 0.0078 | 445, 437, 0.81 | 0.0086 | 565, 371, < 0.0001 |

Sampling had lower errors at 16 visits by both rules and at 64 by the sign test, though not by the mean, so by the rule written before the run the question reopens. The cause is not the allocation at the root, where both rules gave the outcomes nearly the same visits, but the chance nodes below it that only a few visits reach. Deficit tracking visits the likeliest outcome first and breaks ties toward the lower edge, which in this game is the face of no points, and the mean over the visited mass is then biased toward the outcomes visited first, the same way at every node; sampling spreads the same bias in random directions. At 256 visits deficit tracking is at least as good as either sampling rule.

### Repairs of Deficit Tracking

The candidates, the reasons for them, and the rule of decision are in `docs/open-questions.md`, deficit tracking at chance nodes, written before the run: `Tied` breaks ties among equal deficits at random, `Phased` gives visit `n` of a node to the outcome at the quantile `frac(u + n * phi)` of the probabilities, and `Inclusion` adds to the visits of `Phased` the weights `max(p_k, tau)`. The states are new, 1000 of the dice game and 1000 of Yahtzee, under uniform priors. The table gives the mean squared error, for Yahtzee in squared points.

| Game, Budget | Library | `Tied` | `Phased` | `Inclusion` | Sampled | Sampled, Mean of Returns |
|---|---|---|---|---|---|---|
| Dice, 16 | 0.0656 | 0.0439 | 0.0314 | 0.0278 | 0.0245 | 0.0278 |
| Dice, 64 | 0.0089 | 0.0136 | 0.0087 | 0.0082 | 0.0091 | 0.0097 |
| Dice, 256 | 0.0061 | 0.0129 | 0.0085 | 0.0076 | 0.0077 | 0.0076 |
| Yahtzee, 16 | 4.41 | 4.46 | 4.01 | 3.39 | 5.19 | 6.50 |
| Yahtzee, 64 | 8.99 | 12.87 | 14.27 | 13.43 | 15.85 | 18.29 |
| Yahtzee, 256 | 15.91 | 26.11 | 30.13 | 26.11 | 32.61 | 36.17 |
| Dice with afterstates, 16 | 0.0217 | 0.0189 | 0.0138 | 0.0133 | | |
| Dice with afterstates, 64 | 0.0027 | 0.0028 | 0.0023 | 0.0022 | | |
| Dice with afterstates, 256 | 0.0037 | 0.0034 | 0.0024 | 0.0022 | | |

No repair passes, so the library keeps its rule. `Tied` and `Phased` lose to sampling on the dice game at 16 visits and to the library at 256. `Inclusion` comes closest and fails in the same two cells: sampling beats it at 16 visits, with the lower error at 474 positions against 410, P = 0.034, and the library at 256, 473 against 406, P = 0.026. With afterstate values on, it beat the library in all three cells, P < 0.0001 each. Yahtzee at 64 visits shows why a rule must ask the mean and the sign test to agree: the library has the lower mean squared error, while `Inclusion` is closer at 625 of 980 positions.

**The test could not tell the rules apart on Yahtzee.** The errors there grow with the budget, whichever rule the chance nodes follow. `experiment_priors_and_yahtzee_values` splits them on 300 other states, after the fact and so as a diagnosis only: the mean error is negative and grows in size with visits, from -0.02 points at 16 visits to -4.28 at 4096 for the library. Under uniform priors over some 40 moves, the value of a decision node averages over poor moves that its visits explore, and this covers the error of the chance nodes. Under informed priors, the softmax of the exact values of the moves at a scale of one point, the errors no longer grow:

| Priors, Budget | Library | `Inclusion` | Sampled |
|---|---|---|---|
| Uniform, 16 | 5.54 | 3.78 | 5.21 |
| Uniform, 256 | 14.45 | 28.23 | 32.54 |
| Uniform, 4096 | 27.99 | 36.71 | 51.17 |
| Informed, 16 | 4.63 | 1.52 | 2.47 |
| Informed, 64 | 3.24 | 0.92 | 1.08 |
| Informed, 256 | 2.05 | 0.60 | 1.01 |
| Informed, 1024 | 1.19 | 0.65 | 1.22 |
| Informed, 4096 | 1.00 | 0.58 | 1.21 |

With informed priors `Inclusion` had 0.28 to 0.58 of the error of the library and the lowest of the three at every budget. These states and the scale of the priors were chosen after the test had failed, so this suggests the next test and decides nothing.

### Inclusion under Informed Priors

The protocol is in `docs/open-questions.md`, deficit tracking at chance nodes, written before the run, on 1000 chance states and 1000 decision states of each game drawn with seed 4. Squared errors are at chance states and regrets, the exact value of the best move less that of the played one, at decision states searched by the default root; the dice game measures both in units of its utility and Yahtzee in points. The positions count where `Inclusion` did better and where worse.

| Game, Priors, Budget | Error: `Inclusion`, Library, Sampled | Regret: `Inclusion`, Library, Sampled | Regret, `Inclusion` against Library |
|---|---|---|---|
| Dice, informed, 16 | 0.0101, 0.0231, 0.0118 | 0.0027, 0.0005, 0.0051 | 10:66, P < 0.0001 |
| Dice, informed, 64 | 0.0021, 0.0031, 0.0030 | 0.0011, 0.0012, 0.0022 | 28:46, P = 0.047 |
| Dice, informed, 256 | 0.0010, 0.0029, 0.0013 | 0.0004, 0.0005, 0.0011 | 34:22, P = 0.14 |
| Yahtzee, informed, 16 | 1.29, 3.02, 2.19 | 0.358, 0.366, 0.396 | 242:224, P = 0.43 |
| Yahtzee, informed, 64 | 0.56, 2.50, 1.08 | 0.123, 0.138, 0.181 | 158:138, P = 0.27 |
| Yahtzee, informed, 256 | 0.51, 1.89, 1.09 | 0.063, 0.091, 0.098 | 132:90, P = 0.006 |
| Dice, uniform, 16 | 0.0289, 0.0681, 0.0261 | 0.0344, 0.0343, 0.0496 | 131:146, P = 0.40 |
| Dice, uniform, 64 | 0.0082, 0.0106, 0.0101 | 0.0070, 0.0097, 0.0128 | 72:54, P = 0.13 |
| Dice, uniform, 256 | 0.0069, 0.0072, 0.0085 | 0.0095, 0.0139, 0.0082 | 117:110, P = 0.69 |
| Yahtzee, uniform, 16 | 3.04, 3.89, 4.22 | 2.17, 1.89, 2.30 | 352:326, P = 0.34 |
| Yahtzee, uniform, 64 | 13.08, 9.48, 14.59 | 1.07, 1.10, 1.16 | 299:243, P = 0.018 |
| Yahtzee, uniform, 256 | 25.84, 16.31, 32.15 | 1.03, 0.90, 1.11 | 157:207, P = 0.010 |

Under informed priors `Inclusion` had the lowest error in every cell and beat the library in four, as the rule asks, but the library beat it in regret twice, on the dice game under informed priors at 16 visits and on Yahtzee under uniform priors at 256, so it failed.

### Ordered Visits

The last test of the stage on chance nodes, by the same protocol on states drawn with seed 5, put `Ordered`, which visits the outcome with the least `(n_k + u_k) / p_k` and keeps the weights of `Inclusion`, in place of `Inclusion`.

| Game, Priors, Budget | Error: `Ordered`, Library, Sampled | Regret: `Ordered`, Library, Sampled | Regret, `Ordered` against Library |
|---|---|---|---|
| Dice, informed, 16 | 0.0079, 0.0177, 0.0098 | 0.0034, 0.0005, 0.0042 | 14:81, P < 0.0001 |
| Dice, informed, 64 | 0.0019, 0.0026, 0.0030 | 0.0011, 0.0009, 0.0017 | 27:37, P = 0.26 |
| Dice, informed, 256 | 0.0009, 0.0030, 0.0013 | 0.0005, 0.0005, 0.0008 | 33:26, P = 0.44 |
| Yahtzee, informed, 16 | 1.30, 3.35, 2.19 | 0.402, 0.378, 0.410 | 234:233, P = 1.0 |
| Yahtzee, informed, 64 | 0.79, 2.88, 1.08 | 0.152, 0.175, 0.181 | 180:141, P = 0.034 |
| Yahtzee, informed, 256 | 0.57, 1.86, 1.06 | 0.079, 0.078, 0.098 | 105:117, P = 0.46 |
| Dice, uniform, 16 | 0.0303, 0.0632, 0.0229 | 0.0343, 0.0325, 0.0535 | 105:120, P = 0.35 |
| Dice, uniform, 64 | 0.0070, 0.0083, 0.0083 | 0.0064, 0.0084, 0.0102 | 72:69, P = 0.87 |
| Dice, uniform, 256 | 0.0066, 0.0060, 0.0072 | 0.0089, 0.0137, 0.0091 | 123:118, P = 0.80 |
| Yahtzee, uniform, 16 | 3.46, 4.55, 4.74 | 2.16, 1.93, 2.04 | 356:335, P = 0.45 |
| Yahtzee, uniform, 64 | 13.05, 8.89, 15.28 | 1.04, 1.04, 1.10 | 294:223, P = 0.002 |
| Yahtzee, uniform, 256 | 26.77, 16.48, 33.89 | 1.04, 0.89, 1.07 | 140:236, P < 0.0001 |

`Ordered` failed in the same two cells. On the dice game at 16 visits, sequential halving gives each of the four moves four visits; deficit tracking spends them on all three faces of a die by decreasing probability and knows the expectation of the move exactly, while a random order, however even, may not have reached a face of probability 0.2 by then. Deficit tracking therefore stays, and the question rests.

### Control Variate

| Evaluator | Budget | Blend, the Library | Control Variate | Variate Lower, Higher, P |
|---|---|---|---|---|
| Noisy | 16 | 0.0227 | 0.0542 | 379, 621, < 0.0001 |
| Noisy | 64 | 0.0027 | 0.0448 | 97, 903, < 0.0001 |
| Noisy | 256 | 0.0034 | 0.0449 | 176, 824, < 0.0001 |
| Biased by 0.25 | 16 | 0.0752 | 0.1147 | 392, 608, < 0.0001 |
| Biased by 0.25 | 64 | 0.0428 | 0.0992 | 404, 596, < 0.0001 |
| Biased by 0.25 | 256 | 0.0399 | 0.0985 | 360, 640, < 0.0001 |

The control variate lost everywhere, and its error stopped falling with visits: `z + sum p_k (Q_k - U(c_k))` keeps the noise of the single evaluations `z` and `U(c_k)` however many visits the outcomes get, while the blend lets the weight of `z` fade. By the rule the blend stays.

## Variance Statistics

The design is in `docs/design/estimation.md`, variance and uncertainty; the code is `src/search/_spread.rs`, with its tests and experiments beside it.

### Exact Checks

`src/search/_spread/_tests.rs` enumerates every return that a search gathered below every node with visits, with its weight, on random trees of one, two, and three players with rewards and discounts, with and without chance, afterstate values, and bounds, at budgets of 1, 7, and 150 visits and packets of 1 and 4. At every node and for every player the noise and the luck summed to the variance of those returns, within `10^-9`, there was no luck without chance, and no noise in a proven value. Two mutations each failed the test: a discount applied once instead of squared, and the scatter between outcomes counted as noise.

The backward induction of Yahtzee also carries the second moment of optimal play. Moves of equal value leave it open, so that the variance of the final score under the rules of Verhoeff lies between 3553.523 and 3553.558, a deviation from 59.61144 to 59.61173. The page of Verhoeff gives both 59.6117 for the deviation and 3553.52 for the variance, and they fall at the two ends of this range. On the endgames of Yahtzee, the luck of every proven root lay in the range of its optimal play.

This check found one case that the design had missed. A chance node may become exact while one of its outcomes is open by a rounding error: below that outcome, the child that proves it closed through another parent, and the outcome, off the path of that backup, kept an upper bound a few units in the last place above its lower bound, which the weighted sums of the chance node no longer saw. The values and the proofs were right; the luck of the chance node, read from the open outcome, was 69.97 where optimal play gives 70.55. The luck of a proven node now follows the lower bounds down to exact nodes.

### Lower Confidence Bound for the Played Action

The protocol is in `docs/open-questions.md`, written before the run. Both rules read the same search on 1000 new Othello endgames with PUCT at every node; the table gives the optimal moves of 1000, and the positions where only one rule played an optimal move.

| Evaluator, Budget | Most Visits | Bound | Bound Alone | Visits Alone | P |
|---|---|---|---|---|---|
| One playout, 256 | 780 | 794 | 17 | 3 | 0.003 |
| One playout, 1024 | 842 | 852 | 12 | 2 | 0.013 |
| Static, 256 | 813 | 823 | 13 | 3 | 0.021 |
| Static, 1024 | 831 | 836 | 8 | 3 | 0.23 |

The bound played more optimal moves in three cells and fewer in none, so by the rule it became the option `Config::lower_bound`, with the numbers of KataGo as its default. The run broke ties between equal bounds toward the later action in stored order and the library breaks them toward the earlier, as elsewhere; a second run with the order of the library gave the same table, and in all 4000 of its searches the option played what the rule of the test computed from the statistics of the actions.

### How Well the Error Covers the Error

On the 300 chance states of Yahtzee of the diagnosis above, under the informed priors, `experiment_standard_errors_of_yahtzee_values` compares the root mean square of the error of the value of the root with that of its reported standard error:

| Budget | Error | Reported | Ratio | Reported with Luck | Ratio |
|---|---|---|---|---|---|
| 16 | 2.15 | 1.08 | 1.99 | 1.36 | 1.58 |
| 64 | 1.80 | 0.45 | 4.00 | 0.70 | 2.58 |
| 256 | 1.43 | 0.24 | 5.99 | 0.39 | 3.71 |
| 1024 | 1.09 | 0.12 | 8.79 | 0.21 | 5.10 |

The reported error understates the true one, by more as visits grow. The error of these values is mostly the bias of a mean over the moves and evaluations that the visits tried, which the variance of the visits around their own mean does not see, and counting the luck as error makes the report larger without making it fit. The standard error is therefore a measure for comparing the actions of one search, as the bound does, and not an interval for the exact value.

