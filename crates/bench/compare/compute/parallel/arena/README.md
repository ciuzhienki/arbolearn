# First Actions at Equal Model Cost

On these two five-step problems, the development panel chose **Flat** at both budgets. Flat samples complete continuations for every first action. In all seven validation comparisons, the challenger earned less on average and suffered more severe losses than severe gains against Flat. None passed the [screen](protocol.md). Leave both confirmation panels closed. This finding concerns the tested implementations and scales on short deterministic tasks. The evidence reaches at most level one, further research.

## What Was Held Fixed

The 48 independent validation blocks each pair an Aim tracking problem with a Lights switching problem. Each problem supplies eight combinations of prior, value prediction, and dynamics. The same physical instance and play key recur across these conditions and budgets. A budget buys 70 or 390 transitions plus an initial prediction. Every competing method pays for 71 or 391 predictions. [Flat](methods.py) calls the predictor at the root and after every transition, including the last. It uses the priors for continuation draws and discards the value estimates. Every planner gets the same supplied model. Offline labels come from the **true** dynamics. Score the recommended first move followed by optimal continuation. The secondary return uses the same nominal heuristic on subsequent real states for every planner.

We test the planning step with fixed predictors. K0.25 uses [recursive posterior optimization](../recursive/README.md) with coefficient 0.25. N10 uses [Particle MCTS](../paths/README.md) in `pmcts` mode with ten particles. A10 and B10 use [Twice Sequential Monte Carlo](../twice/README.md) with unnormalized and normalized proposal corrections respectively. Both normalize particle weights for parent selection. We score one planning decision without training a policy on its output.

[Development](../../../../measurements/samples.md) (`choices.tsv`) used 16 separate blocks to choose among two settings per family and among 13 controls overall. It never chose by task or condition. Compare [validation gains](../../../../measurements/samples.md) (`primary.tsv`) with the chosen control. The intervals use paired block means and a two-sided Student approximation with a Bonferroni correction across seven comparisons at family error 0.05. They condition on the frozen choices. They exclude uncertainty from rerunning development. The more permissive screening gates only decide whether to investigate further.

| Calls | Method | Return | Regret | Optimal / 768 | Gain and Interval | Severe Wins / Losses |
| ---: | --- | ---: | ---: | ---: | --- | ---: |
| 70 | Flat | −.08166 | .01009 | 502 | Reference | |
| 70 | Recursive K0.25 | −.09224 | .02067 | 485 | −.01058 [−.01846, −.00271] | 44 / 114 |
| 70 | Particle N10 | −.09570 | .02412 | 440 | −.01404 [−.02176, −.00632] | 39 / 133 |
| 70 | Twice A10 | −.09126 | .01969 | 454 | −.00960 [−.01661, −.00259] | 39 / 102 |
| 390 | Flat | −.07560 | .00403 | 554 | Maximum gain below .005 | |
| 390 | Recursive K0.25 | −.08776 | .01619 | 529 | −.01216 [−.01750, −.00682] | 13 / 93 |
| 390 | Particle N10 | −.08928 | .01771 | 503 | −.01368 [−.01940, −.00796] | 14 / 108 |
| 390 | Twice A10 | −.08996 | .01839 | 484 | −.01436 [−.02071, −.00800] | 13 / 107 |
| 390 | Normalized B10 | −.09148 | .01991 | 455 | −.01588 [−.02200, −.00976] | 13 / 115 |

At 390, even perfect recommendations could recover only .00403 on this panel, below the .005 gate. [Paired outcomes](../../../../measurements/samples.md) (`contrast.tsv`) count differences of at least 26/512 as severe. Each primary comparison has a worst loss of 86/512. In the primary table, `worst_loss_rate` is the higher of the two task rates of severe losses, each over 384 decisions. Severe losses touch 33 to 44 of the 96 task instances per comparison. Repeated conditions do not give independent risk estimates.

The common heuristic continuation gives Flat returns of −.12231 and −.11185. The challengers trail by .01444 to .02487. This secondary score reuses the same first moves. On the heuristic prior settings, Flat samples from the policy whose mode supplies the later real actions. That overlap may favor Flat and limits the score's value as independent evidence.

## Where the Gaps Arise

- **Controls.** [All settings](../../../../measurements/samples.md) (`quality.tsv`) remain visible. Among tree controls alone, development would select P16 at 70 and R16 at 390. Their validation regrets are .01597 and .01098. They find 533 and 582 optimal actions, more than Flat despite higher regret. The best tree on validation at 390 is M4 at .00761. This last comparison uses hindsight. T16 reaches .01934 and .01113. Redraw W16 and maximum M16 improve on T16 by .00165 to .00227 on average, short of .005.
- **Coverage.** In Lights the four A10 candidates include an optimum in all 384 decisions at each budget. The final choice still misses 106 and 98 times. In Aim they exclude every optimum 80 times at each budget, costing at least .00295 mean regret. At 70, A10 narrowly beats Flat on Aim by .00009 and trails by .01929 on Lights. The task average conceals this difference.
- **Value error.** With ordinary predictions K0.25 gains .00407 and .00101 over Flat. With distorted predictions it loses .02524 and .02533. At 390, 97 of 107 severe A10 losses occur under distortion. A10 retains intermediate estimates even when descendants reach a terminal reward. See the [individual conditions](../../../../measurements/samples.md) (`stress.tsv`). These splits are descriptive.
- **Calibration.** On Aim and Lights the heuristic prior cuts expected regret for one sampled action from .03619 to .02300 and .05828 to .04221. Distortion increases mean absolute prediction error from .04197 to .07556 and .19458 to .22073. [Diagnostics](../../../../measurements/samples.md) (`diagnostics.tsv`) weight depths equally. A highest-prior set can contain an optimum even when the tie rule misses it.
- **Model error.** Solve computes an exact plan for the supplied dynamics. It reads every reachable edge and needs zero prediction rows. The transition count fits 0/768 cases at 70 and 72/768 at 390. Its pooled first-action regret of .00237 beats Flat at both budgets. Splitting the archived validation decisions by dynamics gives 384/384 optimal choices and zero regret with the correct model, versus 288/384 and .00474 with the faulty model at each budget.
- **Continuation.** Even with correct dynamics, handing the remaining steps to the heuristic yields −.12236 for Solve and −.12044 and −.10663 for Flat at 70 and 390. An optimal first action can require later choices that the heuristic misses. The order can therefore reverse without any model error.

## Particle Behavior and Cost

The [particle summaries](../../../../measurements/samples.md) (`particles.tsv`) separate effective sample size (ESS), distinct action histories, and surviving initial identifiers. Compute each ratio within the reported groups as defined in the protocol. On Lights at 390, A10 has ESS per draw .510, distinct histories per draw .613 and surviving identifiers .408. B10 has .751, .888 and .598 but slightly worse regret. B10 spends six transitions per mutation, so its population is smaller. N10 visits all six roots at 390. Its Lights root ESS averages 7.68 before merging duplicate paths and 7.20 afterward. These statistics cannot identify decision quality alone.

Relative to a single inner search at equal cost, A10 gains .00574 and .00434, and B10 gains .00652. Relative to the corresponding runs without parent draws, all three estimates turn negative. Parent draws change subsequent random draws as well as ancestry. The comparisons cannot isolate the effect of selecting parents alone.

[Work and rates](../../../../measurements/samples.md) (`cost.tsv`) include repeated visits. At 390, T16 spends 54.4% of transitions leaving the absorbing state, K0.25 spends 7.7%, and Flat spends none. A fixed horizon favors rollouts that stop exactly there. Counted calls need not supply equal information. On validation, the [same Rust worker](../segments/main.rs) runs T16 and K0.25. At 390, pooled T16 rates are about 691,000 transitions and 1,771 completed decisions per second. The Rust K0.25 kernel reaches 11.47 million and 29,418 with higher regret. These CPU rates divide summed work by summed per-decision time. They exclude serialization, model construction, scoring, and process startup. Flat and the particle methods run in Python. Timings include particle bookkeeping where applicable but exclude later analysis. Avoid comparisons across languages. The scalar model batch is one. GPU utilization and peak device memory do not apply. There were no host to device synchronizations.

[Collection totals](../../../../measurements/samples.md) (`runs.tsv`) cover all controls and diagnostics. Development made 12,800 decisions and 3,258,432 transitions in 27.23 seconds on one [HW4](../../../../measurements/hardware.md) thread with Python 3.15.3. The 13 controls alone cost 1,530,880 transitions. Validation made 38,400 decisions and 9,747,984 transitions on three pinned machine [HW1](../../../../measurements/hardware.md) cores with Python 3.14.4. The concurrent shards took 20.13 seconds together and 59.58 CPU seconds. Peak resident memory reached 38,888 KiB for a single process. The worker column reports the operating system's peak child reading. Do not add process peaks.

The [source lock](../../../../measurements/samples.md) (`freeze.json`) and [commitments](../../../../measurements/samples.md) (`commitments.json`) preceded collection. The [selection lock](../../../../measurements/samples.md) (`selection.json`) and a separate check of the winning settings preceded validation. The two architectures agreed on integer decisions and work for 448 synthetic Rust searches before validation began. The one-minute load average on the four-core validation host rose from 0.16 to 0.97 during collection. All workers exited and the remote directory was removed after verifying both local copies.

## Reproduce

Use Linux, Python 3.11 or newer with its standard library, and Rust 1.101.0. The original ARM build used Zig targeting GNU Linux 2.31. The standalone tests need only Python and the source checkout. From the repository root run

```sh
f=crates/bench/compare/compute/parallel/arena
python3 -BS "$f/test_arena.py"
mkdir -p archives/lab
d=$(mktemp -d "$PWD/archives/lab/arena-repeat.XXXXXXXX")
python3 -BS "$f/../segments/build.py" --work "$d"
bash "$f/repeat.sh" "$d/segments" "$d/replay"
```

The replay uses the [measured source inventory](source.sha256) and [disclosed salts](../../../../measurements/samples.md) (`reveals.json`). The local single-threaded run took about 128 seconds. It needs no archived inputs. It checks choices, integer work, menus, decisions, path counts, and scores. Timings, floating diagnostics, binary bytes and compressed output may vary. The replay wrapper was added after collection. For the archived run restore `compute-arena` into `$f/records` in the measured checkout and run

```sh
python3 -BS "$f/review.py" --records "$f/records"
python3 -BS "$f/review.py" --records "$f/records" --fresh "$d/segments"
```

The first command verifies the complete inventory, model inputs, selection, and every table. It checks selected recursive runs against the independent decimal reference. The second also reruns both panels and compares floating estimates and diagnostics within 1e-7. The x86 build reproduced the ARM decisions. A separate forward shortest path calculation checked all validation and development quality rows and the seven paired intervals.
