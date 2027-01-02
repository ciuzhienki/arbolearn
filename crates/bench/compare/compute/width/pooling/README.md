# Should a Planner Pool Its Observations?

**Pool the data for the continuous task. Keep the other decisions open.** Fitting one model to all 48 observations reduced average regret and saved time on all four tasks relative to the previous Mean rule. Only the continuous task met the registered requirements for mean improvement, severe loss frequency, and time saved. On dispatch, for example, the pooled model cut mean regret by 30% but caused a severe loss in 79 of 256 worlds.

**No task justified adding the selected search to the pooled model.** The search improved on Mean in continuous control, where its own direct forecast was already slightly better and took about 1/490 of the time. This experiment covers low visit budgets on fitted models with known task structure. It provides no general recommendation to remove search.

## What Changed?

The [earlier control study](../controls/README.md) used three empirical models estimated on independent samples of the same world. Its strongest direct rule was Mean. Here the [protocol](protocol.md) made that rule a primary control and added an alternative using the same observations.

For each tabular state and action we collected one log of 48 transitions. For continuous control we collected 48 noisy regression examples **per world**, with no state table. Every method paid for this log. A table entry contains only observed successors and rewards. No method could query the reference simulator during planning.

- **Pool** fits one model to the full log and selects its optimal initial action. We solve tabular models by dynamic programming to a Bellman residual of at most 1e-12.
- **Mean** splits the log into three disjoint blocks of 16. Forecast q uses the first model's transition and the second model's optimal continuation. Forecast r uses the third model for both. Choose the action with highest average score.
- **Pool128** starts with the pooled model, uses standardized exponential priors from its action scores, and makes 128 visits with the [Q32 search rule](../defaults/method.rs). This rule uses Sequential Halving with at most 32 candidates and PUCT below the root.

The [six search choices](../../../../measurements/samples.md) (`choice.tsv`) combined these two forecasts and a short horizon with 32 or 128 visits. On 32 development worlds per tabular task the two finalists were Pool128 and Pool32. On another 32 validation worlds per task, opportunity normalized regret was 0.03721 and 0.03891 respectively. This locked Pool128 for all tasks. **Continuous control contributed no development or validation scores.**

## Does Pool Replace Mean?

The table shows true regret after a single recommendation with optimal continuation. Lower is better. Each task supplied 256 independent final worlds in two panels, with eight roots per world. The lake uses a fixed map with fresh observations and starts. Columns A and B give Pool minus Mean in millionths of payoff. The upper bound uses both panels. The last column counts worlds with at least one severe loss and shows the upper confidence limit on their frequency.

| Task | Mean Regret | Pool Regret | A | B | Upper Bound | Severe Worlds [Upper] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | 0.001004 | 0.000842 | −6 | −318 | +390 | 9 [8.36%] |
| Inventory | 0.010818 | 0.009278 | −1,736 | −1,345 | −597 | 6 [6.65%] |
| Dispatch | 0.033734 | 0.023508 | −11,050 | −9,401 | −6,911 | 79 [39.98%] |
| Continuous | 0.001693 | 0.001188 | −455 | −555 | −126 | 0 [2.49%] |

The [paired results](../../../../measurements/samples.md) (`paired.tsv`) reserve 0.05 / 32 for each one sided paired Student mean bound and each exact binomial risk bound. Pool128's own forecast is Pool, so one planned contrast repeats. We keep the original allowance. The two panel estimates and the upper bound must each stay below +200 millionths on the lake and +500 elsewhere. To claim improvement all three must also be negative. Severe loss means an increase over 0.02 on the lake or 0.05 elsewhere. A risk bound below 5% allows at most three severe worlds. The Student approximation can be fragile for sparse events.

Inventory and dispatch clear the improvement threshold on the mean alone. The inventory risk estimate of 6/256 is below 5%, with insufficient precision for qualification. Dispatch fails even on the observed fraction. Its 602 changed decisions gave 387 gains and 215 losses, including 94 severe losses. The worst was a 0.1861 decline on panel A, world 31, slot 4, from choosing destination 3 instead of 38. On the lake neither bound passed.

In continuous control the new worlds had unknown linear dynamics, independent bounded noise, 32 possible initial actions, and eight later feedback gains. Both direct rules fitted coefficients from the noisy examples and evaluated previously unseen states. The [reference calculation](ledger.py) integrates second moments to obtain exact expected quadratic costs for this action set. None of 1,536 block fits needed regularization. The search uses two disturbances with the correct moments. The distribution of simulated paths can differ from the true one. These results assume the dynamics belong to the fitted model class, the noise variance is known, and the horizon and costs are known.

## What Did Search Add?

This table compares Pool128 with Pool. Changes and simultaneous upper bounds are again millionths. Depth is the mean maximum number of recurrent edges reached, including chance edges.

| Task | Regret Change | Upper Bound | Severe Worlds [Upper] | Actions Tried | Depth | Time Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | −36 | +18 | 0 [2.49%] | 4 | 6.12 | 1.36 |
| Inventory | +165 | +627 | 9 [8.36%] | 24 | 5.16 | 1.16 |
| Dispatch | −558 | +921 | 36 [21.53%] | 32 | 7.98 | 2.00 |
| Continuous | +46 | +162 | 0 [2.49%] | 32 | 4.93 | 489.55 |

Search passed the quality limits against Pool on the lake and in continuous control. On the lake, the marginal 95% interval favored search, but the second panel's change was +5.5 millionths and the simultaneous upper bound was positive. On dispatch a seemingly helpful average concealed 37 severe losses. The worst reduced payoff by 0.2027 on panel B, world 76, slot 4. A solved empirical model already has an optimal action for its own objective. Changing that action can still help or hurt on the true task.

At 32 visits on dispatch and continuous control, Pool32 expanded only the first layer. It exactly matched Pool in all 4,096 decisions. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) also shows the first action under each rounded prior after shuffling, without expanding a tree. For Pool only two lake decisions changed, with the same measured regret. Short on the lake is different. With many ties, shuffling alone changed 1,423 actions and reduced mean regret from 0.012300 to 0.008640. An observed difference between a search and a deterministic direct recommendation can include this effect.

## Is There a Better Use of the Samples?

These are diagnostic point estimates. Pair averages two independently solved models fitted from disjoint sets of 24 observations. Triple does the same with three sets of 16. Repeat uses a single set of 24 twice, algebraically identical to using that estimate once. Short uses the pooled data and one continuation stage, followed by the root decision.

| Task | `q` | `r` | Repeat | Pair | Triple | Short |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | 0.001704 | 0.002459 | 0.001777 | 0.000733 | 0.000673 | 0.012300 |
| Inventory | 0.014262 | 0.013581 | 0.012260 | 0.009598 | 0.009323 | 0.008721 |
| Dispatch | 0.055536 | 0.059722 | 0.042422 | 0.024486 | 0.023664 | 0.044138 |
| Continuous | 0.002880 | 0.003821 | 0.002177 | 0.001240 | 0.001302 | 0.001626 |

Pair improved on Repeat in all four sample means. It also used twice as many unique observations. Triple had the lowest lake regret. Neither comparison isolates independence from the size of each fit. The direct q and r rules used only 32 and 16 observations respectively. Mean used all 48, including in the search version where r contributed to priors at every decision. The recurrent model in that case used the first block with the second block's continuation.

**Inventory warrants a new test of the planning horizon.** Short used about 11% of Pool's total time and had lower observed regret. A post hoc comparison with Pool gives changes of −134 and −980 millionths on the two panels. Applying the same numerical cutoff as the registered comparisons gives an upper mean bound of +68 millionths and a severe bound of 6.05% from five events. This cannot establish an improvement. On continuous control, a different rule, Short128, achieved the lowest observed regret of 0.001122. Its marginal 95% paired interval against Pool spans zero and it took about 502 times as long. These comparisons were selected after inspection.

## What Did the Decisions Cost?

The [deployment ledger](../../../../measurements/samples.md) (`deploy.tsv`) gives microseconds per root including sampling, fitting, solving, and prediction. The first two columns charge the full setup to one root using the average measured root latency. The others spread setup over the eight roots actually measured. A table decision reads the action stored by the solver or a separately prepared action cache. Continuous control evaluates each root on demand.

| Task | Mean at 1 | Pool at 1 | Mean at 8 | Pool at 8 | Short at 8 | Pool128 at 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lake | 8,502.36 | 4,823.65 | 1,062.85 | 603.04 | 92.09 | 821.98 |
| Inventory | 30,904.47 | 16,196.34 | 3,863.11 | 2,024.63 | 220.66 | 2,354.21 |
| Dispatch | 3,670.94 | 2,561.15 | 458.92 | 320.21 | 296.97 | 639.28 |
| Continuous | 2.093 | 1.450 | 0.880 | 0.568 | 0.543 | 278.294 |

Pooling cut the eight root average by 43%, 48%, 30%, and 35% respectively. It cleared the 5% saving requirement on both panels in each task. Recomputing Mean at the eight roots without preparing a decision table reduced its time to 1,054.53, 3,848.07, and 438.70 microseconds on the three tables. This sensitivity check left the ordering unchanged. A cached action by itself cost about 0.06 to 0.10 microseconds in these measurements. Timer overhead matters on that scale. Latencies describe this implementation on shared virtual CPUs.

The lake, inventory, and dispatch models have 212, 576, and 816 legal state and action pairs. Sampling cost was therefore 10,176, 27,648, and 39,168 transitions per world respectively. Continuous control used 48 triples per world. The deployment column `draws` charges the full log. The `used` column records unique observations entering that method. Pool pays for one fit and one solve. Mean pays for three fits and the B and C solves. The search comparisons include the graph and priors when needed. A forecast recomputed only for checking a cached choice appears in the separate scan alternative. The `Prior` rows in the matrix use the initial rankings recorded during search and have no standalone timing.

The [work ledger](../../../../measurements/samples.md) (`work.tsv`) counts actual shared computation once. Across development, validation, and both final panels we used 24,649,728 observations, 7,296 fits, 4,669,440 visits, 58,368 initial requests, and 4,503,280 recurrent requests. Solver work counts each nonzero branch per sweep for tables and each gain tested by the analytic recurrence for continuous control. These units have different costs. The tabular solver checks the residual after the accepted sweeps, updating the policy with the returned continuation. That check is charged. The clocks for sampling, fitting, solving, preparation, and decisions summed to 4.67 seconds for development, 4.72 for validation, and 40.53 for final measurement. These numbers exclude scoring and file handling.

Two single threaded workers ran on two virtual CPUs on [HW8](../../../../measurements/hardware.md) running Ubuntu 24.04 with glibc 2.39. The development and validation command took 5.77 seconds of wall time and 11.30 CPU seconds. The final command took 25.02 seconds and 48.69 CPU seconds. These commands include checks, compression, and bundling. Transport and local checks are separate. Selection and verification of the development panels took 1.29 seconds locally, and full verification with table generation took 7.12 seconds.

## Reproduce the Comparison

The [protocol](protocol.md), [source inventory](source.sha256), and [seed commitments](../../../../measurements/samples.md) (`registration.tsv`) were locked locally before development. The [search choice](../../../../measurements/samples.md) (`selection.tsv`) and [selection lock](locked.sha256) preceded either final panel. There is no outside timestamp. The worker used the unchanged task extract, queue, and locally built libraries from the [earlier study](../controls/build.py). The executable in this separate working directory keeps the queue's filename `controls`. Only a stripped executable, a queue script, synthetic input keys, and checksums went to the worker host. An initial filename mismatch stopped unpacking before execution. Correcting that name allowed the same bundle to pass its checks. Every measured shard ran once.

Restore the [13 original files](records.sha256) under `$r` and use the recorded source version. From the repository root run the following with Python 3.11 or later. The small tests need no saved measurements.

```sh
d=crates/bench/compare/compute/width/pooling
python3 -BS "$d/test_pooling.py"
python3 -BS "$d/audit.py" --records "$r"
```

For a new run on Linux use Rust 2024 with the workspace dependencies available offline. Omit the `--seeds` option to draw new salts. The following commands rebuild the tables in a separate directory with fresh clocks and digests.

```sh
d=crates/bench/compare/compute/width/pooling
w=$(mktemp -d)
r="$w/records"
python3 -BS "$d/build.py" --work "$w" --check
python3 -BS "$d/build.py" --work "$w"
python3 -BS "$d/audit.py" --work "$w" --records "$r" --register --seeds "$d/seeds.tsv"
python3 -BS "$d/audit.py" --work "$w" --records "$r" --bundle tune
(cd "$w" && bash run.sh tune)
cp "$w"/dev-*.gz "$w"/validation-*.gz "$r/"
python3 -BS "$d/audit.py" --records "$r" --choose
python3 -BS "$d/audit.py" --work "$w" --records "$r" --bundle final
(cd "$w" && bash run.sh final)
cp "$w"/blind-*.gz "$r/"
python3 -BS "$d/audit.py" --records "$r" --out "$w/report"
```

Keep every completed shard with its matching checksum. On interruption move any incomplete or corrupt pair aside for inspection and resume the same stage with the same inputs. The [reader](ledger.py) independently regenerates labels for all tasks and fits for continuous control. It checks root identities, the arithmetic of Mean, prior rankings, search coverage, graph sizes, and work counts. The action cache is checked against fresh scoring in the [worker](main.rs). The Python checks do not independently solve every fitted tabular model or replay tree allocation.

Reproduce the post hoc horizon checks from the same data with the following commands. The fields follow the [paired table](../../../../measurements/samples.md) (`paired.tsv`).

```sh
python3 -BS - "$d" "$r" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import audit
import judge

records = Path(sys.argv[2])
salts = audit.shared.entries(records / "seeds.tsv")
data = audit.Data()
for panel in ("blind-a", "blind-b"):
    data.panel(records, panel, salts[panel])
for task, name in (("stock", "Short"), ("linear", "Short128")):
    print(*judge.pair(data[task], name, "Pool"), sep="\t")
PY
```
