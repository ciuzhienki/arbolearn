# Can a Challenger Beat Halving Under a Short Budget?

Keep the existing tree search. On 4,096 fresh positions the challenger reduced simple regret under random continuations against two flat controls. Neither improvement cleared the [registered practical threshold](protocol.md#selection-and-validation). With optimal subsequent play its mean score was 0.21790, compared with 0.21948 for the default tree. Both games had too many severe reversals against the tree to meet the risk requirement at 32 visits.

## Why Test Two Arms?

[EB-TC](https://arxiv.org/abs/2305.16041) repeatedly compares the empirical leader with the rival whose observed gap is easiest to explain by noise. The sampler can reconsider any arm without a learned prior, a posterior draw, or knowledge of the remaining budget. It scans at most nine arms and updates one ordered pair per pull. The tradeoff is that an unlucky first draw can leave the best arm far behind. The paper's half tracker assigns the first two draws of each fresh pair to the challenger. Here the leader received just 28.0% of adaptive draws at 32 pulls and 41.6% at 128.

[Sequential halving](https://proceedings.mlr.press/v202/zhao23g.html) provides a simple regret baseline. [SHOT](https://tristancazenave.com/papers/shot.pdf) applies elimination recursively. [Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/seq_halving.py) and [OpenSpiel](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/mcts.py) show mature implementations of visit schedules and tree selection. We implemented flat halving and an upper confidence index locally and used Arbolearn for the tree. A [2025 Bayesian fixed allocation](https://proceedings.mlr.press/v258/nguyen25a.html) exploits prior structure. A [two-stage minimax and Bayes approach revised in 2026](https://arxiv.org/abs/2506.24007) estimates variances and solves a Gaussian game. We chose to test a rule requiring neither prior calibration nor an optimization stage.

## Validation

We [committed](../../../../measurements/samples.md) (`registration.json`) the sources, executables, and seeds before development. All 4,608 positions differed from each other and from 253,952 registered nine-empty positions in four earlier studies. We compared exact mover and opponent bitmaps per game. This check leaves symmetric positions eligible. Each development game contributed 256 roots. [Selection](../../../../measurements/samples.md) (`selected.tsv`) fixed a shared slack of 0.5 for EB and a shared UCB coefficient of 1.4 for both games and budgets. Every method used both budgets on the same positions. No validation result entered the choice.

The experiment values a move under two continuation rules. Uniform random play by both sides gives μ. Perfect play gives v, scoring wins, draws, and losses as 1, 0, and −1. An improvement in μ tests how well a sampler learned its own simulation objective. The v comparison also depends on how useful that objective is. The tree can exploit repeated states and proofs. Its state-based rollouts do not obey the independent arm model.

| EB Minus Control | Objective | Panel A | Panel B | Mean | Simultaneous Interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Flat halving | μ | 0.00974 | 0.00787 | 0.00880 | [0.00369, 0.01392] |
| Tuned UCB | μ | 0.00252 | 0.00636 | 0.00444 | [0.00027, 0.00862] |
| Flat halving | v | 0.01953 | 0.01465 | 0.01709 | [0.00323, 0.03095] |
| Tuned UCB | v | 0.00464 | 0.00537 | 0.00500 | [−0.00702, 0.01703] |
| T16 tree | v | −0.00195 | −0.00122 | −0.00159 | [−0.02486, 0.02168] |
| First legal move | v | 0.39136 | 0.41064 | 0.40100 | [0.35878, 0.44322] |

The [paired estimates](../../../../measurements/samples.md) (`paired.tsv`) average budgets within each root and weight panel and game strata equally. The 95% family correction covers six intervals, 24 cell limits, and 32 harm limits. Only the first legal move comparison passed all its mean gates. The pooled lower limits must exceed 0.005 for μ and 0.01 for v. Each cell also has a lower limit requirement. For example, EB against UCB on Othello with 32 pulls had a v difference of −0.00049 and a lower limit of −0.02420, short of the −0.02 floor. This screen had limited power for small differences.

## Model Mismatch and Sampling

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) separates regret in μ from regret in v. In each row the last two columns sum to perfect regret. Mismatch is the cost of playing a true maximizer of μ. The signed term measures how much more perfect value the sampled choice lost. It can be negative on an individual root.

| Game | EB Pulls | Sampling Regret | Perfect Regret | Mismatch | Signed Term |
| --- | ---: | ---: | ---: | ---: | ---: |
| Othello | 32 | 0.09045 | 0.18652 | 0.08105 | 0.10547 |
| Othello | 128 | 0.03086 | 0.12256 | 0.08105 | 0.04150 |
| Hex | 32 | 0.14881 | 0.21777 | 0.02051 | 0.19727 |
| Hex | 128 | 0.02627 | 0.05273 | 0.02051 | 0.03223 |

An additional count after validation found that no maximizer of μ achieved perfect value on 105 Othello and 21 Hex roots, each out of 2,048. More accurate simulation alone cannot repair that mismatch. In contrast, consider Hex root 2 in panel A, with zero-based squares and indices. The only winning move, 21, had μ of 0.82857. Its first simulation lost. EB never sampled it again in 32 pulls and chose square 1, which had a sample sum of 3 over seven draws but μ of −0.11429. T16 played 21. This failure came from sampling.

The example represents one source of harm. A further descriptive count restricted to T16 wins that became EB losses at 32 pulls found that the tree move had higher μ than the EB move in 144 of 152 Hex cases and 67 of 84 Othello cases. EB sampled that tree move exactly once in 34 and 13 cases respectively. Each of those single draws lost. At 128 pulls no severe reversal had this pattern. The subsets depend on the outcome, so these counts cannot establish that forcing another sample would help.

## Reversals and Cost

The [risk table](../../../../measurements/samples.md) (`risks.tsv`) reports losses from a comparator win to an EB loss, recoveries in the opposite direction, and changes involving draws. The [examples](../../../../measurements/samples.md) (`cases.tsv`) give the first worst loss in each comparison. Of 2,048 roots per cell, 890 Othello and 942 Hex positions offered moves with different perfect outcomes. Conditional rates describe those roots. The corrected upper limits apply to all roots.

| Game | Budget | T16 Win to EB Loss | Reverse | Win to Draw | Draw to Loss | Conditional Severe | Severe Upper Limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello | 32 | 84 | 94 | 23 | 14 | 9.44% | 5.67% |
| Othello | 128 | 52 | 52 | 20 | 13 | 5.84% | 3.83% |
| Hex | 32 | 152 | 137 | 0 | 0 | 16.14% | 9.42% |
| Hex | 128 | 39 | 36 | 0 | 0 | 4.14% | 3.06% |

Both 32-visit cells missed the 5% severe limit against T16. Both 128-visit cells passed. Every cell met the separate 10% bound for any downgrade. We checked all 32 upper limits independently by summing binomial probabilities with integer coefficients and decimal arithmetic. A separate calculation using rational first and second moments and inversion of the error function reproduced all 30 rows of paired estimates to the reported precision.

| Validation Method | Pulls or Tree Visits | Tree Evaluator Rows | Simulation Moves | Decision Milliseconds |
| --- | ---: | ---: | ---: | ---: |
| EB | 655,360 | 0 | 5,500,997 | 649.60 |
| Flat halving | 655,360 | 0 | 5,543,644 | 602.99 |
| Tuned UCB | 655,360 | 0 | 5,506,972 | 679.46 |
| T16 | 498,264 | 479,606 | 3,318,203 | 1,429.42 |
| First legal | 0 | 0 | 0 | 1.41 |

EB stayed within 102% of the two flat controls' simulated moves in each cell. Each flat pull ran from the root through termination, including the chosen action. Tree moves count only leaf continuations. T16 can evaluate the root in addition to its visits. At 32 visits on Othello it used 67,059 evaluations for 65,536 visits. At 128 on Hex it stopped on proof in 1,439 of 2,048 positions and made only 126,758 visits. This difference precludes an equal-work claim against the tree. No method called a learned model. Clocks include selection, simulation, and recording flat outcomes in memory. They exclude formatting, opening generation, and labels. Timing is descriptive.

Development, including discarded choices and controls, took 636,673 pulls or tree visits and 60,895 tree rows. Its recorded decision time totaled 0.725 seconds. The full run spent another 0.016 seconds drawing positions and 29.42 seconds enumerating labels across workers. Collection used two virtual CPUs on [HW2](../../../../measurements/hardware.md) with Linux, glibc 2.39, and Python 3.14.2. The runner took 27.64 seconds of wall time and 50.23 CPU seconds across stages, or 90.9% of two cores. The three sampling phases used 17.44 seconds and 33.18 CPU seconds. Timings exclude worker compilation, provisioning, transfer, and local table reconstruction. One upload needed a quoting fix before execution. There were no sampling retries.

## Reproduce

Use the [registered source copy](../../../../measurements/README.md). Run from its root with Python 3.11 or later. The original build used Rust 1.101.0 with a locked release library and one optimized code generation unit. The small Python tests need no archive. The Rust checks also use Clippy.

```sh
d=crates/bench/compare/compute/width/contest
mkdir -p archives/lab
w=$(mktemp -d archives/lab/contest.XXXXXXXX)
python3 -BS "$d/test_contest.py"
python3 -BS "$d/build.py" --work "$w" --check
```

These commands rerun every decision from the registered seeds without an archive. A fresh build needs the locked Cargo packages in its local cache. Registration regenerates the opening digest. Historical comparisons used the four older archives only during the original registration. Compare rebuilt non-clock tables with the published ones. Machine clocks and binary hashes can differ.

```sh
python3 -BS "$d/build.py" --work "$w"
python3 -BS "$d/register.py" --work "$w" --records "$w/records" --seeds "$d/seeds.json"
python3 -BS "$d/run.py" --work "$w" --records "$w/records" --workers 2
python3 -BS "$d/review.py" --records "$w/records" --out "$w/results"
for file in selected.tsv cases.tsv risks.tsv paired.tsv
do
    cmp "$d/$file" "$w/results/$file"
done
```

For the archived audit set `records` to the restored contest records directory. The audit checks [digests](records.sha256), locks, source files, decision order, common prefixes, every flat recommendation, independent perfect labels, and all summary fields. Fresh collection additionally computes all 34,432 perfect labels with two implementations. It verifies every Hex mean by counting terminal completions and checks the first Othello opening in each stage with a separate coordinate implementation using fractions.

```sh
python3 -BS "$d/review.py" --records "$records"
```
