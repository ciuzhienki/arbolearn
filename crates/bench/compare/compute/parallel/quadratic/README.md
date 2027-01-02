# Continuous Action Menus

Retain the current default. Neither path batches nor two-level particle search qualified for confirmation on this continuous control screen. In deterministic trials a four-action menu already accounts for about 91% of each selected control's regret. In noisy trials the three-step baseline improved when it sampled independent first steps.

## What the Budget Buys

The [protocol](protocol.md) fixes two scalar control problems. Immediate rewards depend on state and control effort. The first control reaches the state after one or two steps. The predictor sees the current state. Every planner except the direct mean starts with the same four Gaussian actions. These actions are continuous. The root decision is a finite comparison. The [labels](oracle.py) give exact expected return after the selected action if optimal feedback takes over. This measures one decision. The two plants are members of the same family.

- The [current default](../../width/defaults/method.rs) uses `T16`. With noise off its cap covers the four samples. Each full search pays for 198 or 774 transitions, one prediction per transition, and the initial prediction. The eight [Rust controls](main.rs) always use the same action samples at each shared history.
- [Particle Monte Carlo tree search](https://arxiv.org/pdf/2605.08982v4#page=32) also draws four actions per node and assigns equal mass. The [reference](../paths/README.md) implements the equations. The authors' software archive was unavailable. `PM6x16` uses six paths per round and multiplies the policy scale by 16. The [path counts](../../../../measurements/samples.md) (`paths.tsv`) charge duplicate expansions and show effective sample sizes before and after merging as fractions of the batch.
- [Two-level search](https://proceedings.mlr.press/v306/oren26a.html) and `Flat` sample new continuous actions below the root. `Menu` repeats the flat comparison on the trees' four-action menus. The [authors' continuous branch](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/sh_smcts.py#L249-L324) caches root transitions and ranks the initial array. Our [implementation](two.py) takes another step per surviving arm, updates by initial family before drawing parents, and uses the immediate parent for each prefix. Only active arms receive more calls. All four remain eligible at the end.
- `Raw` and `Center` use the [code's two weight increments](../potential/README.md). `Keep` disables parent selection. Suffix 16 multiplies both inverse temperatures by 16. `Z` knows enough about the dynamics to integrate a conditional quadratic. For a standard Gaussian coordinate z and score `A + Lz − Cz²`, the log normalizer is `βA − log(1+2βC)/2 + (βL)²/(2+4βC)`. This score averages over process noise. Its normalizer need not describe a frozen simulator. We exclude `Z` from selection.

## Validation Results

We chose one setting per family and budget on [12 development blocks](../../../../measurements/samples.md) (`choices.tsv`). Each [validation interval](../../../../measurements/samples.md) (`primary.tsv`) uses 40 independent blocks, each averaging eight paired deterministic decisions. Positive gain means lower normalized regret. Values are in squared proposal deviations from the continuous optimum. Bonferroni adjustment gives 98.75% individual intervals across four comparisons.

| Calls to Step | Control | Challenger | Gain | Interval | Worse in 320 | Severe Losses |
| ---: | --- | --- | ---: | --- | ---: | ---: |
| 198 | `W16` | `PM6x16` | −0.01826 | [−0.04044, 0.00393] | 37 | 0 |
| 198 | `W16` | `Center16` | −0.06055 | [−0.09550, −0.02559] | 75 | 4 |
| 774 | `Flat3` | `PM18x16` | −0.00512 | [−0.02671, 0.01648] | 52 | 0 |
| 774 | `Flat3` | `Raw16` | 0.00267 | [−0.01171, 0.01705] | 30 | 0 |

The [menu floor](../../../../measurements/samples.md) (`quality.tsv`) was 0.23949. Selected controls scored 0.26215 and 0.26187. The default scored 0.27004 and 0.27094. Only `Center16` showed a clear decline, losing up to 1.300 units relative to `W16`. The other three comparisons remain uncertain. `Raw16` gained about 1% against `Flat3`, or 12% of the remaining loss above the floor. The 3% threshold would require removing 35% of that margin. In table order, the observed interval radii consumed 98%, 154%, 96%, and 64% of the margins. These ratios describe resolution at the observed standard errors. A different estimator can change those errors. `Keep1` had the lowest validation loss among controls at 774, 0.25857. We kept the development choice for the primary comparison. See [changes by plant and predictor](../../../../measurements/samples.md) (`contrast.tsv`).

The zero critic makes `Raw` and `Center` identical. Only 48 development decisions per budget distinguish them. On nonzero critics, `Raw16` loss minus `Center16` loss was +0.00644 and −0.00122 in development and −0.00118 and +0.00506 in validation. Both orders reversed.

In the [ancestry counts](../../../../measurements/samples.md) (`ancestry.tsv`), `best_active` counts cases entering round two with the best proposal. Both rows repeat that count. At 774, `Raw16` retained the best menu entry for round two in 306 cases and chose it in 253. Within round one, selection at four steps kept 30.94% of initial identifiers. It lost the inner action nearest the continuous optimum in 43.28% of arm searches. The final parent draw raises that loss to 62.73% but comes too late to change the estimate.

Under process noise at 774, `Flat3` fell from 0.63200 loss with one outcome per root action to 0.27904 with 258 fresh outcomes across four actions. `Raw16` fell from 0.74882 to 0.65741 with six fresh outcomes. Its inner score can favor lucky outcomes. The frozen root error persists across visits. These comparisons cannot isolate the effect of parent selection.

## When a Lost Family Looks Better

Here is a separate analytic example prompted by the protocol review. Consider two arms in the first round, equal outer rewards, a zero critic, and three inner samples each. Every inner step costs `c = 1/32` on A and `1.3c` on B. Keep the discount at 7/8 and the policy inverse temperature at 100. All slot weights within an arm are equal. Four steps into the simulation draw three parents independently per arm.

An identifier without children keeps the average of four truncated returns. Survivors average eight. For A the two averages are −0.06895 and −0.10641. B scales both by 1.3. Under the improved policy the expected values for one, two, or three surviving identifiers are as follows.

| Arm | One | Two | Three |
| --- | ---: | ---: | ---: |
| A | −0.06939 | −0.07064 | −0.10641 |
| B | −0.08983 | −0.09038 | −0.13834 |

B ranks higher precisely when every A identifier survives and some B identifier dies. This has probability `(6/27)(21/27) = 14/81`. Add c to every reward. A now ranks higher for every draw. The normalized slot weights and true ranking stay fixed. This example concerns first-round ordering alone.

The [diagnostic](../../../../measurements/samples.md) (`horizon.tsv`) adds the mean change from four to eight steps among survivors to each extinct estimate. Each survivor contributes one matched change. With at least one parent and fixed discount and depth, a constant reward offset shifts all corrected estimates equally. With no matches the code raises an error. The adjustment assumes survivors predict how missing families would change. For `Raw16` at 774 and zero critic, the share of first-round inner searches ranking an extinct identifier first fell from 50.47% to 1.09%.

Here `loss` means a first-round decision. Each row covers 160 deterministic cases at 774 calls. The primary table scores the full decision over 320.

| Rule | Critic Switch | Original | Corrected | Four Steps |
| --- | ---: | ---: | ---: | ---: |
| `Raw16` | 0 | 0.27071 | 0.27275 | 0.26012 |
| `Raw16` | 1 | 0.28936 | 0.28964 | 0.27660 |
| `Keep16` | 0 | 0.28283 | 0.28283 | 0.26012 |
| `Keep16` | 1 | 0.29801 | 0.29801 | 0.27660 |

Four steps also helped `Keep16`, where every identifier survived. The correction failed to reduce loss. These descriptive results leave the cause open. Changing the first ranking could change the second allocation. We did not rerun round two for either diagnostic.

## Reproduce the Comparison

The [offline tests](test_quadratic.py) need only Python 3.11 or later. From the repository root, run the first two commands alone for those checks. The remaining commands use Rust and a new local directory to recompute the opened panels without any archive.

```sh
q=crates/bench/compare/compute/parallel/quadratic
python3 -BS "$q/test_quadratic.py"
mkdir -p archives/lab
work=$(mktemp -d archives/lab/quadratic-repeat.XXXXXXXX)
python3 -BS "$q/build.py" --work "$work" --check
python3 -BS "$q/review.py" --repeat "$work/worker" --records "$work/replay"
```

The [freeze](../../../../measurements/samples.md) (`freeze.json`) binds sources and executable. The [selection](../../../../measurements/samples.md) (`selection.json`) binds development records and choices. Only development and validation [salts](../../../../measurements/samples.md) (`reveals.json`) are open. The complete archive check uses `scripts/test/compute quadratic`. It requires all raw files and compares the regenerated summaries. A new computation checks decisions, work, and numerical summaries separately from clocks.

The [four runs](../../../../measurements/samples.md) (`runs.tsv`) used two pinned cores at a time. Each Python driver and its Rust worker shared one core. The [costs](../../../../measurements/samples.md) (`cost.tsv`) show rates per process, excluding transport and scoring, with the Rust workers timed separately. Comparing rates across languages cannot establish an algorithmic advantage. Each action Gaussian and each innovation requires two uniform variates. The `uniforms` column counts additional search draws. Parent draws are a subset. Costs include diagnostic arithmetic. With zero critic we ran `Raw` once for both identical rules. The `Center` timings cover the nonzero critic only.
