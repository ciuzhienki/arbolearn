# Parallel Scans for Recursive Policy Improvement

**Four Newton updates met the accuracy tests on all 18 long cases of Reset, Stay, and Flip.** Every greedy choice in these cases was already correct at initialization. The simpler Posterior scan also passed the potential test. The stronger test for a benefit specific to the derivative failed.

The [protocol](protocol.md) and [additional controls](controls.md) fixed 64 models with two states, two actions, and a common terminal payoff vector. Each method uses the same complete graph. The target is backward induction with a local reverse KL penalty and the resulting **raw** policy payoff passed to earlier decisions. The [mathematical notes](math.md) explain the difference between the computed values and the return from executing a policy.

## What Passed

The [summary](../../../../measurements/samples.md) (`summary.tsv`) gives six results per method in order of 0, 1, 2, 4, 8, and 16 updates. Each schedule also pays for a final readout. A plus requires bounds of at most `10⁻⁴` on raw values and `10⁻⁵` on action probabilities, and agreement with every reference greedy choice. Greedy means the larger score, with ties going to action zero. A prior can give the other action more probability.

- **Mechanism.** Newton qualified on both long horizons with one update for Stay and Flip at penalty 1/4096. At two, four, and eight updates it qualified at all three penalties. Jacobi failed through eight updates on each of these six pairs in the [original gates](../../../../measurements/samples.md) (`gates.tsv`). Exchanging successor labels turns one transition table into the other. Count them as one persistent mechanism.
- **Potential.** A family needs at least two penalties that qualify at both 512 and 2,048 decisions. Each run must use at most half the serial stages and nine times the paired solves. Two families suffice at four or eight updates. The table applies the same test to the controls as a diagnostic. Only Newton receives a potential score in the original gates.

| Method | Updates | Reset | Stay | Flip | Wait | Families | After Merging Stay and Flip | Potential |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Newton | 4 | 3 | 3 | 3 | 0 | 3 | 2 | Yes |
| Newton | 8 | 3 | 3 | 3 | 1 | 3 | 2 | Yes |
| Posterior | 4 | 2 | 2 | 2 | 0 | 3 | 2 | Yes |
| Posterior | 8 | 3 | 3 | 3 | 0 | 3 | 2 | Yes |
| Midpoint | 4 | 0 | 0 | 0 | 0 | 0 | 0 | No |
| Midpoint | 8 | 0 | 3 | 3 | 0 | 2 | 1 | Yes |
| Jacobi | 4 | 1 | 0 | 0 | 0 | 0 | 0 | No |
| Jacobi | 8 | 2 | 0 | 0 | 0 | 1 | 1 | No |

The four model columns count penalties out of three. The extra Wait penalty, its alternative initialization, and Switch stay outside this table. Midpoint uses only transition probabilities for the slope. Its pass depends entirely on counting the two persistent models separately.

## Where the Choice Changes

The `changed` column compares initial greedy choices with backward induction across both states and all times. It uses zero future differences except at the terminal, even for rows reporting the separate start from one. Counts below follow penalties 1/4, 1/64, and 1/4096 in order.

| Model | 512 Decisions | 2,048 Decisions |
| --- | --- | --- |
| Reset, Stay, and Flip, each | 0 / 0 / 0 | 0 / 0 / 0 |
| Switch | 1 / 50 / 51 | 1 / 192 / 197 |
| Wait | 17 / 127 / 511 | 19 / 135 / 2,047 |

**Engineering failed at four updates.** In addition to potential, Newton must qualify on Switch at the same penalty at both lengths, with at least one initial change and no successful control through that schedule. At 1/4 Jacobi failed at every integer count through four. Posterior and Midpoint failed at zero, one, two, and four. Newton agreed on every greedy choice, but both bounds at 2,048 exceeded the limits. The measured errors alone would have passed. The original bounds decide the result.

| Horizon | Maximum Value Error | Value Bound | Maximum Probability Error | Probability Bound |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 3.36e−9 | 8.02e−6 | 3.67e−9 | 7.59e−8 |
| 2,048 | 6.06e−6 | 0.0191 | 1.88e−6 | 3.76e−5 |

At the other two penalties, four Newton updates gave 89 and 248 greedy disagreements at 2,048. The first qualifying schedule there used 16 updates for each penalty. At 1/64, eight updates matched every greedy choice despite a maximum probability error of 0.0251.

Wait always ties in state zero. At 2,048 and 1/4096, eight Newton updates missed 1,997 of the 2,048 choices in state one. The largest reference gap on a mistake was 0.987. With an initial guess of one, Newton qualified in two updates here and needed eight at 1/4. The starting values matter even on a fixed graph.

## Work and Depth

For horizon H and k updates, [the accounting](scoring.py) charges `(k + 1)H` paired solves. Newton adds `2kH` derivative evaluations tracked separately from structural work units. Serial induction takes H units and H stages. With `h = log₂ H` the schedules cost

| Schedule | Units | Stages |
| --- | --- | --- |
| Newton, Posterior, or Midpoint | `(3k + 6)H − 3k − 7` | `(2k + 3)h` |
| Jacobi | `(k + 6)H − 7` | `k + 3h` |

**Eight scan updates always exceed the engineering budget here.** Their cost is `30H − 31` against a cap of `24H`, regardless of accuracy. Four cost `18H − 19`. Fewer updates can still mean more stages. On Reset at 2,048 and 1/64, Newton qualified at two updates with 24,563 units and 77 stages. Jacobi qualified at six with 24,569 units and 39 stages.

A schedule uses linear storage in H. The scan needs all intermediate layers, while serial induction can stream a single pair if only the root matters. The audit shares update prefixes and uses converged suffix inputs for the long Jacobi control, charging it H² paired solves. The structural counts assume ample parallelism and concurrent scans at readout. They omit hardware costs. This calculation measures neither latency nor performance on a growing search tree.

## Reproduce

The original run used `CPython 3.11.18` on one Linux x86-64 core. Run from the repository root with Python 3.11 or newer and its standard library. These models use no random draws, training data, or device calls.

```sh
d=crates/bench/compare/compute/parallel/temporal
python3 -BS "$d/test_oracle.py"
python3 -BS "$d/test_solver.py"
python3 -BS "$d/test_screen.py"
python3 -BS "$d/interval.py" --check
python3 -BS "$d/screen.py" --check
```

The [integer check](interval.py) verifies rounding of the [high precision reference](oracle.py) and checks serial error. The [comparison](screen.py) checks [source hashes](source.sha256), recomputes all 2,016 rows and compares the two compact tables. To retain every error, bound, and work count, replace the last command with

```sh
mkdir -p archives/lab
out=$(mktemp -d archives/lab/temporal.XXXXXXXX)
python3 -BS "$d/screen.py" --out "$out/first"
cmp "$d/gates.tsv" "$out/first/gates.tsv"
cmp "$d/summary.tsv" "$out/first/summary.tsv"
```

In the original `all.tsv`, the `inverse` column gives 1/λ. The file had SHA-256 `90bb574983fbf87c574943fc2ce8527638e9a7b8f54792d38e9a25bd7f7eccfa`. The compact checks allow differences in the last bits that preserve the recorded outcomes.
