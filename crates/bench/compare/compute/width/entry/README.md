# Can Eight Visits Tell Us When to Admit a Third Candidate?

**Stop this gate at validation.** Always keeping two candidates had lower observed mean regret than the learned gate in all four settings. Each difference was smaller than one paired standard error. Allowing a third candidate can still help on individual roots. The best possible assignment chooses the better of the two measured schedules on each root after seeing its true return. Solving the pooled empirical model directly had lower observed mean regret even than this assignment.

| Task | Visits | Openings | Gate | Two | Selected Fixed | Zero | Best Possible Assignment | Direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inventory | 32 | 263 | .011042 | .011017 | .011168 | .011077 | .010767 | .009329 |
| Inventory | 64 | 372 | .011087 | .010994 | .011168 | .011077 | .010594 | .009329 |
| Transit | 32 | 512 | .022620 | .022509 | .022620 | .025329 | .020274 | .020121 |
| Transit | 64 | 242 | .023267 | .022730 | .024018 | .025329 | .021039 | .020121 |

Each task has 64 independent validation worlds of eight roots. Both budgets reuse those roots. We subtract regrets before rounding, average the eight paired differences in each world, then divide the sample standard deviation of the 64 means by eight for the standard error (SE). A positive difference favors the second method.

| Task | Visits | Gate Minus Two | SE | Best Assignment Minus Direct | SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inventory | 32 | .000024 | .000113 | .001438 | .000521 |
| Inventory | 64 | .000094 | .000240 | .001265 | .000512 |
| Transit | 32 | .000111 | .000876 | .000153 | .001460 |
| Transit | 64 | .000537 | .000864 | .000918 | .001584 |

On transit the best assignment reduced mean regret relative to Two by .002235 and .001691 at 32 and 64 visits. Both additional advantages of Direct over that assignment were smaller than one standard error. The assignment gives a lower bound on regret only for rules choosing between `w2` and `s3` on these roots with the realized seeds. Other schedules and readouts may behave differently. We made no confirmatory tests or timing claims.

## Experiment

The [worker](worker.rs) reuses the [inventory dynamics and fitting procedure](../src/tasks.rs). The second task dispatches freight from eight docks on 24 routes. A delay costs 0.4 and diverts freight to the next hub. Four service options at each hub return it to a dock. Both tasks continue with discount 0.9. True action values use optimal continuation. Fitting uses three independent sets of 16 transitions per legal pair, totaling 27,648 inventory observations or 13,824 transit observations per world.

The first forecast uses the first transition table and a critic fitted on the second. The second forecast uses the third table and its own critic. Their mean ranks the 24 actions and supplies the priors. Zero picks first in this ranking. Direct pools the same observations and runs one value iteration to convergence. The two forecasts already require two such solves. With knowledge that demand is common across inventory rows, pooling observed sales when at least 20 units are available reduces regret further to .000010. This structural assumption applies only to inventory. On transit the `share` output repeats `direct`.

Each paid search uses one initial model prediction and 32 or 64 recurrent predictions, checked by the worker. In the two schedules of interest, each of the top two actions gets four visits in its own resumable search. Only the root is masked. Tracking handles interior decisions. Each candidate's score averages its search value and second forecast. Keep both and split the remaining visits equally, or give four visits to the third candidate, keep the two highest scores, and split the rest equally. Play the higher final score.

The gate uses both fitted forecasts and search. Write `p` for the forecast mean and `r` for the second forecast. Subtract the better of the two updated scores `(search + r) / 2` from the third candidate's `p` and divide by the standard deviation of all 24 values of `p`. We divide 512 roots from 64 separate development worlds per task into quartiles, separately by budget. Ties at a cut enter the higher bin. Identical signals all enter the last bin. Open only in bins where the paired mean payoff improved. The prior control uses the initial gap. The shift rotates the gate decisions within each world. The screen replays assignments from both measured schedules and checks the common signal. The actual screen runs 12 fixed searches per budget and root. Its simulated assignments exclude the cost of implementing the gate online.

The fixed comparison selects on development from equal allocations to two, three, four, or eight candidates and staged elimination from three or four down to two. Equal allocation gives any remainder to the higher prior ranks. Selections in table order were four, eight, staged three, and eight. The [runner](run.py) also reports Sequential Halving with caps of two, three, four, eight, the default 16, and the budget-dependent cap. These use their native readout with zero root noise. Comparisons across families include allocation and readout differences.

## Coverage and Selection

On transit at 32 visits the gate always opened. Compared with keeping two, the number of menus covering an optimum rose from 381 to 430 of 512. Mean regret from missed candidates fell from .009584 to .005623, while regret from selecting within the menu rose from .012925 to .016997. The net change included 23 improvements, 23 declines, and a worst loss of .186437. The default 16 covered all 512 optima yet had .028514 mean regret. For methods without search, the menu contains every scored action.

## Reproduction

The scripts need no data attachment. The build extracts named sections from `src/tasks.rs` in the parent directory and depends on that layout. All three tables reuse identical reward and successor entries for observed outcomes, so the worker can group them by exact equality. The runner generates development first and fits the rules. It checks the validation opening counts, selected fixed methods, all six regret means and both paired differences and standard errors at the precision above. It prints the complete matrix. Add `--check` to compile with Clippy.

```sh
q=crates/bench/compare/compute/width/entry
python3 -BS "$q/test_entry.py"
mkdir -p archives/lab
python3 -BS "$q/run.py" --work "$(mktemp -d archives/lab/entry.XXXXXXXX)"
```
