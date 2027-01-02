# When an Action Returns to the Same State

**Eliminating self transitions can help or hurt.** With a known model of the slippery lake it reduced the number of synchronous sweeps to a stable policy threshold from 46 to 26. On inventory the count rose from 2 to 36. Only Lake clears the [screen for testing a learned policy](../../../../measurements/samples.md) (`gate.tsv`). The [subsequent learning screen](fit/README.md) stopped at development. Eight outcomes per action left serious policy losses. With 64, a shorter ordinary fit matched every selected decision. Keep the current defaults.

Each synchronous sweep starts with a vector of state values. R solves for the value of repeating the same action until leaving. The [derivation](protocol.md#frozen-transition-law) follows [Jacobi value iteration](https://arxiv.org/pdf/math/0506489#page=12). Restoring the ordinary one-step value G after finding the best continuation preserves the maximizing actions exactly. Greedy actions coincide in this table calculation. A fitted model can distort either set of labels.

## Exact Policies

The [two tasks](../../../../measurements/samples.md) (`tasks.tsv`) start at the top left of a slippery lake or with six units in stock. Both use discount 0.99. Compute the expected return from reset of every complete greedy policy. The scale is the difference between optimal and uniform play. A gain of 0.01 represents one percent of that difference. The [work count](../../../../measurements/samples.md) (`work.tsv`) includes constructing an ordinary model and a separate normalization pass for R.

| Task | Sweep | Mean Scaled Regret | First Sustained 1% | Dense Work | Sparse Work |
| --- | --- | ---: | ---: | ---: | ---: |
| Lake | Ordinary D | .118452 | 46 | 25,476 | 6,948 |
| Lake | Repeat R | .081436 | 26 | 16,544 | 3,824 |
| Lake | Forward in place | .110110 | 35 | 19,668 | 5,386 |
| Lake | Reverse in place | .055895 | 32 | 18,084 | 4,960 |
| Inventory | Ordinary D | .003182 | 2 | 4,180 | 2,340 |
| Inventory | Repeat R | .068001 | 36 | 32,725 | 11,720 |
| Inventory | Forward in place | .012502 | 3 | 4,950 | 2,650 |
| Inventory | Reverse in place | .004771 | 1 | 3,410 | 2,030 |

On Lake the improvement for R over D averages 0.037016 of the available difference. Removing the best sweep leaves 0.032353. Reverse order in place has a lower mean regret than either synchronous rule. It takes more sweeps than R to stay within 1% at every remaining stop. If direct planning is available, also consider exact policy iteration. Starting from uniform play, it took three linear solves on Lake and four on Inventory. A solve costs more than a single backup. Work counts here describe table construction and coefficient access, without pricing the linear systems or measuring training time.

On Inventory, 258 of the 260 self transitions have a nonzero reward. The largest row sum after the change remains 0.98890, close to the original 0.99. R loses as much as 0.12207 of the available difference, including at sweep 32. It never improves the reset return in any paired comparison here. The zero-stock, zero-order action is a trap. With mean immediate reward −0.585, repeating forever gives −58.5. A shared model forced to fit that value may struggle to predict the much less extreme score of taking the action **once** and then ordering.

The [results](../../../../measurements/samples.md) (`results.tsv`) compare every sweep through 64 and every global tie convention. All states share one priority order. Repeated policies are counted for each order and stop where they occur. On Lake, 1,536 order and stop combinations produce only 79 distinct pairs of D and R policies. On Inventory, 7,680 combinations produce four pairs. These are exact finite comparisons without sampling intervals. They say nothing about random seed replication or performance on unseen tasks.

## Why the Direction Changes

On a [six-stage chain](../../../../measurements/samples.md) (`chain.tsv`) with a 15/16 chance of waiting at each stage, R finds the correct choices in six sweeps. D needs 97. With no self transitions both take six. But R can also make a mediocre action look good long before the reward from a better path arrives. In the [reverse example](../../../../measurements/samples.md) (`delay.tsv`), staying pays 0.1 forever, worth 10, while leaving leads to a path worth 99. D switches on sweep 2. R waits until sweep 12. Exact convergence preserves the optimum without guaranteeing a better intermediate policy.

The [small bank example](../../../../measurements/samples.md) (`bias.tsv`) distinguishes estimation error from a training target averaged over many independent batches. Take one or earn 0.1 for waiting with an 80% chance of returning. At discount 0.95, waiting once is worth 0.86 and waiting repeatedly is worth about 0.417. With a frozen bank of eight outcomes, the all-self event has probability 0.167772. On it all three methods prefer waiting once they solve the empirical model. With eight fresh outcomes at every update, the mean repeat label is 0.683 while the mean restored label is 1.019. Only the latter reverses the ordering in expectation at that batch size. An ordinary one-step label with continuation fixed at one averages 0.86. A random denominator and a maximum inside the batch can both cause bias.

## Reproduce the Screen

Use Python 3.11 or later. The [source list](source.sha256) binds the protocol, calculations, independent environment checks, and the Rust descriptions. The two state solvers check exact rational results against floating-point policy evaluation. The Rust environments are references for the laws, without a claim of matching their rounding. No empirical records or random inputs are required.

```sh
g=crates/bench/compare/compute/history/holding
python3 -BS "$g/test_holding.py"
python3 -BS "$g/review.py" | diff -u "$g/gate.tsv" -
```
