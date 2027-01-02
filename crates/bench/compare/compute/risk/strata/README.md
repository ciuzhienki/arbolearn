# Does Stratifying Full Skills Improve a Decision?

**Keep this sampler experimental.** Randomized Latin hypercube sampling lowered mean regret against independent rollouts at both budgets. At eight simulations, sharing ordinary random numbers across skills gave a better tuned mean. At sixteen simulations, stratification raised the chance of a fall in one profile. Both budgets failed the [decision screen](../../../../measurements/samples.md) (`checks.tsv`).

This comparison requires a generative simulator that accepts a separately controlled random input at each tick. It studies one decision between two complete skills. It makes no claim about a hidden simulator stream, repeated tree updates, or an adaptive stopping rule.

## What Changes

For each skill, independently shuffle the strata at each time and draw a uniform coordinate within each assigned stratum. Every simulated trajectory has the correct marginal law. Different trajectories in the same design are dependent. Fix all counts before sampling. The [controller](skills.py) observes only completed simulations and public costs. It cannot read hidden probabilities or future outcomes.

In the [six profiles](protocol.md) both skills take the same time. Guard costs extra. A fall costs 100. Neither skill can stop early. The evaluator integrates over the search and a fresh independent deployment of the chosen skill. Only the evaluator knows the better skill.

The existing [quantile generator](../../../../../../src/rng/_stratified.rs) supports nested scalar proposals. These trials use a fresh uniform permutation for each coordinate at a fixed sample count. [Stein's analysis](https://stat.cmu.edu/technometrics/80-89/VOL-29-02/v2902143.pdf) relates asymptotic variance reduction to additivity. [A study of variance reduction in tree search](https://proceedings.neurips.cc/paper/2011/hash/d736bb10d83a904aefc1d6ce93dc54b8-Abstract.html) examined common random numbers. [A more recent analysis](https://arxiv.org/abs/2605.04732) studied coupling in rollout planning.

## Deployment Results

Regret is expected return lost to the better skill on the same setting. A severe mistake chooses a skill more than ten units worse in expectation. A fall is a deployment outcome. Variance measures the estimated return difference within each setting. The [summary](../../../../measurements/samples.md) (`summary.tsv`) averages the four settings per profile and then all six profiles equally. These are exact integrals for that mixture. There is no sampling uncertainty or population claim.

| Simulations | Method | Mean Return | Regret | Wrong Choice | Severe Mistake | Fall | Variance |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Fixed | −22.380 | 3.217 | 50.00% | 12.50% | 6.55% | NA |
| 8 | IID | −21.331 | 2.168 | 33.83% | 8.47% | 10.21% | 482.3 |
| 8 | Latin | −21.054 | 1.891 | 30.96% | 6.87% | 9.87% | 330.3 |
| 8 | Common | −21.010 | 1.846 | 30.94% | 6.76% | 10.23% | 334.1 |
| 8 | Joint | −20.961 | 1.798 | 29.79% | 6.54% | 10.62% | 245.6 |
| 16 | IID | −20.824 | 1.661 | 29.49% | 5.30% | 9.74% | 220.6 |
| 16 | Latin | −20.145 | 0.982 | 22.25% | 2.52% | 9.40% | 114.9 |
| 16 | Common | −20.487 | 1.324 | 25.89% | 4.06% | 9.84% | 136.3 |
| 16 | Joint | −20.136 | 0.973 | 23.45% | 2.14% | 9.25% | 98.2 |

IID, Latin, and Common independently tune the Guard fraction to one quarter, one half, or three quarters. Common shares coordinates across matched trajectories. Joint shares the whole Latin design and is a diagnostic at equal counts only. Fixed chose Guard on every profile using validation. Its mean chance of a fall was lowest. Paying for probes improved mean return over Fixed at a cost in absolute reliability.

At equal counts, switching from IID to Latin reduced mean regret from 2.280 to 1.971 at eight and from 1.739 to 1.095 at sixteen. Latin reduced variance in 23 of 24 settings at each budget. In ten and nine of those settings respectively, the probability of a wrong choice still rose. Retrospectively removing Gate reversed the tuned return gain at eight from +0.277 to −0.128. At sixteen the gain fell from +0.679 to +0.318.

The [profile comparisons](../../../../measurements/samples.md) (`profiles.tsv`) isolate a coupling effect. Late and Mirror have identical true skill returns. Mirror reflects only the Dash danger window. With eight paths per skill, Common regret rose from 1.012 to 1.468, crossing the IID value of 1.449. Latin stayed at 0.999. Including both profiles gives their marginal laws double weight. On the 16-tick Trail, tuned Common beat tuned Latin in regret at both budgets.

## Two Exact Counterexamples

**A rare final failure.** In Rare, Guard always succeeds at a premium of two. Use setting 24. Dash fails with probability 0.01, making it better by one expected unit. With four simulations per skill the controller switches to Guard after even one Dash failure. IID switches with probability 1 − 0.99⁴ = 0.03940399. Latin switches with probability 0.04 because one stratum contains the entire hazard. Variance falls from 24.75 to 24 while the decision gets worse.

**Two interacting coordinates.** In Cross at setting 1,200, Dash fails when exactly one coordinate lands below one half. Guard always succeeds and costs 20 extra. At four simulations per skill, Dash is selected by mistake only after zero simulated falls. IID gives probability 1/16. Under Latin the two sets of two rows below one half coincide with probability 1/6. The possible fall counts are zero, two, and four with probabilities 1/6, 2/3, and 1/6. Regret rises from 1.875 to 5 and variance rises from 625 to 833.33. On the whole Cross profile at eight simulations Latin raised mean regret, fall probability, and severe mistake probability relative to tuned IID.

At sixteen simulations both tuned designs devoted twelve to Dash on Cross. Latin reduced mean regret from 1.131 to 0.710, but raised deployment falls from 5.46% to 6.15%. At setting 180, Dash maximizes return despite a 13.875% chance of a fall. Latin always picks it and IID sometimes pays for Guard. At setting 1,200 the extra exposure instead reflects a severe error. Latin chose Dash with probability 37/924 against 79/4,096 for IID. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) preserves both directions.

## Cost and Reproduction

The [costs](../../../../measurements/samples.md) (`costs.tsv`) count simulated ticks, external uniform draws, permutations, and bounded integer draws for swaps. Each deployment uses another T ticks and T fresh draws. On Trail with sixteen simulations and an equal split, every paid design executes 256 simulated ticks plus 16 at deployment. IID needs 256 search draws. Latin also needs 32 permutations with 224 swaps. Common uses 128 search draws and Joint adds 16 permutations with 112 swaps to that count. Sharing coordinates never shares a simulator transition. No timing advantage follows.

The [selection trace](../../../../measurements/samples.md) (`choices.tsv`) uses exact averages for separate development and validation settings. This privileges all selectors with an offline evaluator. The evaluation grid does not enter the choice. In the tables `guard` is a count except for Fixed, where one means always select Guard. Fixed rows use the comparison budget as a label and pay zero search ticks. NA marks absent variance or a candidate excluded from validation. Probabilities are fractions. All comparisons use rational arithmetic before display rounding.

The [integrator](integrate.py) uses four joint event labels at each tick. Each stratum assigns integer mass by intersection length. Conditional on these counts, a fresh permutation assigns labelled events uniformly to previous states. Combine labels by set union for persistent damage or exclusive OR for Cross. Project the final counts onto the two skills, apply the return comparison, and average the deployment scores. Every event and stratum boundary lies on the grid of 2,400 equal cells, so using cell midpoints gives exactly the continuous model's events.

The [independent check](oracle.py) shares the task definitions. It counts subsets of clean paths by overlap and recovers probabilities by binomial inversion. For Cross it integrates sign products. It checks all 960 count distributions across the three grids, including unused validation candidates. This extra arithmetic changes no selection. It compares return, regret, and variance with the primary implementation.

Run from the repository root with Python 3.11 or newer. The first command checks explicit permutations on small cases and the controller's call counts. The second verifies the [source inventory](source.sha256) and recomputes all six tables. The third runs the independent check. The last command writes fresh tables into an empty directory. There are no raw observations or training runs to download.

```sh
p=crates/bench/compare/compute/risk/strata
python3 -BS "$p/test_strata.py"
python3 -BS "$p/review.py"
python3 -BS "$p/oracle.py"
mkdir -p archives/lab
python3 -BS "$p/review.py" --export "$(mktemp -d archives/lab/strata.XXXXXXXX)"
```
