# Can Better Labels Make Action Ranking Useful?

**Ranking with recomputed action gaps passed the mean and risk tests against the tuned neural control in ten of 12 settings.** It passed all 12 against a narrower control using sampled gaps, the same unit ranking weight, and the same parameter average. At full coverage, simply regressing on empirical targets gave higher sample means in all six settings when each method chose its own average. A fixed empirical table had higher sample means than the new ranking method in ten settings.

**Keep the defaults.** Only Reserve with two visible actions favored the new margins over both neural controls and empirical regression at both budgets. Under changed evaluation dynamics on Dispatch, the new margins lost at least 0.025 against empirical regression in 337 to 463 of 2,048 fits per setting. None of the three [recommendation rules](../../../../measurements/samples.md) (`decisions.tsv`) passed across all tasks.

## Which Labels Change?

The [Burn DQN](../../../../../burn/src/dqn.rs) normally fits the sampled return of the chosen action with Huber loss. The [experimental CPU plan](../../../../../burn/bench/q_control/plan/cpu/decision.rs) can compare different observed actions at the same state. This experiment uses the small [reference learner](../learn.rs) and [task simulator](../task.rs) so that each neural method can share a full replay and a target schedule.

For action a in state s, write y for one sampled reward plus the discounted target value of the next action selected online. The estimate z uses all outcomes observed so far for that pair. It stores the reward sum and the counts of the two possible successors. At each update, add each count times the **current** Double Q continuation to the reward sum and divide by the observation count. Terminal rewards have no continuation. No old target prediction enters the sum.

| Method | Regression | Ranking | Readout |
|---|---|---|---|
| H | Sampled y | None | Best on development |
| K | Sampled y or a residual variant | Optional, with a tuned weight or [earlier reliability rule](../README.md) | Jointly selected on development |
| W | Sampled y | Sampled difference | Same as R |
| R | Sampled y | Difference of z | Best on development |
| E | Estimated z | None | Best on development |
| Y | Estimated z | Difference of z | Same as E |
| P | Empirical transition table | None | Linear interpolation of planned action values |

W, R, and Y use a fixed ranking coefficient of one and the same margin cap of one. R versus W changes only the difference used for ranking. Averaging before clipping can alter both direction and magnitude. For example, opposite differences of +2 and −2 each give a sampled margin of one, while their mean gives no ranking term. The current network also depends on the same observations, so z can be biased.

W uses the average chosen for R. Y uses the average chosen for E. These comparisons isolate one change at a given readout. Neither W nor Y gets a separate readout search. R versus E compares two uses of history and may change the average. The development budget uses the same fits and exact source labels for each method. K screens 63 combinations of objective and readout. R and E screen seven each. Every deployed neural policy runs one network.

The [regression step](margin.rs) applies Huber loss to the mean label in E and to each sampled label in H. This can change which value minimizes expected loss as well as the noise in the gradient. For example, suppose a label equals zero with probability 0.9 and three otherwise. Its mean is 0.3, but the expected [unit Huber slope](../loss.rs) on sampled labels vanishes at 1/9, where `0.9 × (1/9) − 0.1 = 0`. This example illustrates a possible effect. The records do not give the frequency of errors above one in magnitude. A squared loss control could help distinguish the two effects.

## Where the Evidence Applies

One update includes a new transition for each of two or three observed actions at each of 30 training states. Every action remains legal for bootstrap and deployment. No missing action contributes a regression or ranking label. Two actions allow one comparison per state. Three allow three comparisons and supply 50% more observations in total. Only within-mask contrasts control the data budget. These stationary tasks allow repeated sampling of identical state-action pairs. Averaging replay duplicates would overstate the evidence. A moving environment could invalidate the accumulated estimates.

For each source task we used 64 [development fits](../../../../measurements/samples.md) (`development.tsv`) and 64 fresh [validation fits](../../../../measurements/samples.md) (`validation.tsv`). The [choices](../../../../measurements/samples.md) (`selected.tsv`) depend on exact outcomes for all actions at training states in development. That includes actions absent from a particular training mask. This privileged tuning access matters when the old task recurs. Each new learner receives fixed indices and its own observed data. No label from an unseen state participates in an update or selection.

Two independent blind panels each contribute 1,024 fresh fits per task. Dispatch and Reserve reuse the source laws. Service is the only transfer task. It supplies no development data here, though earlier studies used it. We train a new network for every seed and task. The primary endpoint is exact discounted return over 24 starts at four unseen interpolation coordinates. [Other endpoints](../../../../measurements/samples.md) (`descriptive.tsv`) reuse the same frozen policies on observed states or under a changed evaluation law on the unseen starts. None tests online tracking of new dynamics.

The [protocol](protocol.md) fixes 60 mean comparisons and 120 directional limits on severe losses, splitting 5% family error equally. A gain needs an adjusted lower bound above 0.0005, positive means in both panels, and an upper risk below 1% for declines of at least 0.025. Seven events fail the last condition. The absolute cutoff has a different practical meaning on each reward scale.

Each independent seed pair contributes one return difference per setting. Repeated states, masks, budgets, and hardware checks do not add independent observations. Bonferroni adjustment permits dependence between comparisons. The risk limits are exact one-sided binomial bounds. The paired normal intervals for means are approximate and can be sensitive to heavy tails. Inference conditions on the frozen development choices. The median intervals are a separate descriptive check.

## Policy Return on Unseen States

These are exact discounted returns averaged over 2,048 paired fits per row. Each row has a shared set of seeds for its methods. The two budgets and both masks within each task use the same underlying draws. The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) also gives regret, action ranking agreement, optimal hits, hits within 0.005 of optimal, and error in the gap between the top two actions.

| Task | Actions | Updates | H | K | W | R | E | Y | P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dispatch | 3 | 336 | +0.793629 | +0.795000 | +0.785156 | +0.797193 | +0.797606 | +0.798037 | +0.797889 |
| Dispatch | 3 | 672 | +0.796185 | +0.797257 | +0.788948 | +0.799753 | +0.800210 | +0.800430 | +0.800892 |
| Dispatch | 2 | 336 | +0.784543 | +0.788842 | +0.778280 | +0.791253 | +0.790368 | +0.791967 | +0.795685 |
| Dispatch | 2 | 672 | +0.789150 | +0.792426 | +0.780997 | +0.794483 | +0.794390 | +0.795427 | +0.799169 |
| Reserve | 3 | 336 | +0.296477 | +0.297133 | +0.297070 | +0.299271 | +0.299491 | +0.300167 | +0.301174 |
| Reserve | 3 | 672 | +0.298630 | +0.299187 | +0.299119 | +0.301389 | +0.301708 | +0.302137 | +0.303379 |
| Reserve | 2 | 336 | +0.290519 | +0.292050 | +0.292253 | +0.294430 | +0.293307 | +0.294675 | +0.293632 |
| Reserve | 2 | 672 | +0.293029 | +0.295044 | +0.294692 | +0.296741 | +0.295540 | +0.296558 | +0.295403 |
| Service | 3 | 336 | +0.464832 | +0.465620 | +0.465817 | +0.467488 | +0.467929 | +0.468315 | +0.468715 |
| Service | 3 | 672 | +0.467175 | +0.467490 | +0.467946 | +0.469538 | +0.469977 | +0.470180 | +0.470900 |
| Service | 2 | 336 | +0.458721 | +0.459920 | +0.459876 | +0.462848 | +0.462744 | +0.463547 | +0.466683 |
| Service | 2 | 672 | +0.462327 | +0.462803 | +0.463573 | +0.465769 | +0.465885 | +0.466357 | +0.469186 |

Each cell below shows the paired mean change and the number of severe declines among 2,048 fits. **Bold** indicates a gain under the joint rule. The [complete comparisons](../../../../measurements/samples.md) (`contrasts.tsv`) include both panel means, mean and median intervals, both risk bounds, and the loss counts in each direction.

| Task | Actions | Updates | R − W | R − K | R − E | E − K | Y − E |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dispatch | 3 | 336 | **+0.012037** / 0 | **+0.002193** / 0 | −0.000413 / 3 | **+0.002607** / 1 | +0.000431 / 0 |
| Dispatch | 3 | 672 | **+0.010805** / 0 | **+0.002496** / 0 | −0.000457 / 0 | **+0.002953** / 0 | +0.000220 / 0 |
| Dispatch | 2 | 336 | **+0.012973** / 1 | +0.002411 / 8 | +0.000885 / 16 | +0.001526 / 31 | **+0.001599** / 4 |
| Dispatch | 2 | 672 | **+0.013487** / 0 | +0.002057 / 10 | +0.000093 / 12 | +0.001964 / 12 | **+0.001037** / 0 |
| Reserve | 3 | 336 | **+0.002201** / 0 | **+0.002138** / 0 | −0.000220 / 0 | **+0.002358** / 0 | +0.000676 / 0 |
| Reserve | 3 | 672 | **+0.002270** / 0 | **+0.002202** / 0 | −0.000319 / 0 | **+0.002522** / 0 | +0.000429 / 0 |
| Reserve | 2 | 336 | **+0.002177** / 0 | **+0.002380** / 1 | **+0.001123** / 0 | **+0.001257** / 4 | **+0.001368** / 0 |
| Reserve | 2 | 672 | **+0.002049** / 0 | **+0.001697** / 0 | **+0.001201** / 0 | +0.000496 / 7 | **+0.001018** / 1 |
| Service | 3 | 336 | **+0.001671** / 0 | **+0.001868** / 0 | −0.000441 / 0 | **+0.002309** / 0 | +0.000386 / 0 |
| Service | 3 | 672 | **+0.001592** / 0 | **+0.002049** / 0 | −0.000439 / 0 | **+0.002488** / 0 | +0.000202 / 0 |
| Service | 2 | 336 | **+0.002971** / 3 | **+0.002928** / 2 | +0.000104 / 4 | **+0.002824** / 6 | +0.000803 / 0 |
| Service | 2 | 672 | **+0.002195** / 1 | **+0.002965** / 1 | −0.000116 / 2 | **+0.003082** / 0 | +0.000472 / 1 |

### What Does Ranking Add?

The size of the gain depends on the control. On Dispatch with all three actions at 336 updates, W already trailed plain Huber H by 0.008473. R gained 0.012037 against W but only 0.002193 against K. K's wider search gives a stronger test of whether to adopt R.

- **Replacing sampled margins.** R improved on W in every setting. Even the smallest gain, on Service with full coverage at 672 updates, was +0.001592 with adjusted interval [+0.001291, +0.001893] and no severe decline. All 12 median intervals were positive. Every upper risk bound was below 0.732%. The [worst paired decline](../../../../measurements/samples.md) (`cases.tsv`) was 0.034965 on Dispatch, two actions, 336 updates, panel A, fit 641. At the most affected start, R chose action 2 over action 1 and lost 0.157.
- **Changing the reference.** K screened 63 combinations. It chose centered regression on Dispatch and for the transfer to Service. On Reserve it chose pairwise residuals once and ranking with weight 0.5 or 2 elsewhere. R improved on K in every sample mean, with lower regret, better ranking agreement, and more optimal hits. The gap error grew in 11 settings. On Dispatch with two actions, eight and ten severe declines put the risk bounds above 1%. The largest drop was 0.052175 in panel B, fit 952 at 672 updates.
- **Using empirical labels for regression.** E beat K at full coverage in all six comparisons. R trailed E in sample mean in those same six and had higher gap error in all 12 settings. R passed against E only on Reserve with two actions. Its mean improvements were +0.001123 [+0.000674, +0.001572] at 336 and +0.001201 [+0.000780, +0.001622] at 672. No severe decline occurred in either comparison. These were the only two settings to pass [all three requirements](../../../../measurements/samples.md) (`decisions.tsv`) for R.
- **Adding ranking to empirical regression.** Y exceeded E in every sample mean. Four comparisons passed the joint rule, both budgets with two actions on Dispatch and Reserve. The other eight lower limits fell short of 0.0005. On Service at two actions and 336 updates, the mean change was +0.000803 [+0.000383, +0.001224] and the median was zero. The larger mean on Dispatch at two actions and 336 updates came with four severe declines. Y still trailed P by 0.003718 in that setting.

The absolute size of R's gain depends on the reference. On Dispatch with two visible actions at 672 updates, W suffered 352 severe losses against R. The new margins had none against W but ten against K. The [uniform comparison](../../../../measurements/samples.md) (`uniform.tsv`) uses no development labels. R exceeded W in mean return by 0.001228 to 0.011880 and E by 0.000340 to 0.003247. The latter sign reverses at full coverage when R and E each choose an average on development. K selected uniform weights in 11 of 12 settings. E consistently selected the last two checkpoints or an exponential average with incoming weight 0.5.

The largest R versus K failure on the original law illustrates what missing labels can hide. In a post hoc check of Dispatch fit 952 in panel B, start 23 was at coordinate 7/8 in the final stage with condition 1. Both neighboring training coordinates lacked action 0 at this stage and condition. R scored action 0 at 0.571165 and action 2 at 0.570181. K chose action 2. Their true returns were 0.430625 and 0.588625 respectively. Action 1, chosen by E, returned 0.589625. The missing labels and small predicted gap coexist in this example. It cannot identify the cause of the error.

### Limits of Transfer

Direct planning is an important check on what the network learns. P beat K in sample mean in all 12 interpolation settings, R in ten, E in 11, and Y in nine. The only two settings where R led P were the same two Reserve settings that passed the three neural comparisons. At 336 the gain against P was +0.000798 with seven severe declines. At 672 it was +0.001338 with none. These are descriptive comparisons with a single interpolation rule. The coordinate and a small finite state space favor a table.

Changing the evaluation probabilities to 0.6p + 0.2 exposed losses hidden by the original means. On Dispatch, R trailed E by 0.005614 to 0.007958 across all four settings. With two visible actions at 672, R trailed K by 0.000903. There were 287 severe losses, 271 severe gains, and a worst decline of 0.121446 in panel A, fit 876. E still had a positive mean relative to K in all shifted settings but suffered 41 to 254 severe losses each. The methods had no observations from the shifted law. Improved ranking within one stationary law offers little assurance after a change.

## Costs and Scope

The [cost table](../../../../measurements/samples.md) (`costs.tsv`) counts a separate deployment at each budget. All neural paths use 30 online rows per update, 20 target rows at initialization and after each copy, and 40 cached continuation lookups per update. The last copy also rebuilds the cache. Each update uses 60 or 90 fresh observations. R and Y compare 30 or 90 pairs. R, E, and Y each keep 90 cells of 16 bytes for reward sums and successor counts. At partial coverage 30 reserved cells stay unused. Revaluing a transition uses cached predictions, adding no network pass. The reference code can exploit the two known successor slots per state. The library's general replay can have a much larger support.

One average needs 1,816 parameter bytes and nine pushes. Serving a trained network also takes 1,816 parameter bytes. The local planner needs 720 bytes for its action values plus the coordinate grid. Storage figures exclude model training, allocation overhead, and shared replay. For a standalone learner the training snapshots need no simultaneous storage. This study retains additional averages for matched comparisons and saves nine snapshots at each requested endpoint of the first fit per task and panel for checking.

At 672 updates mean fitting times across the settings ranged from 7.62 to 9.08 milliseconds for W, 7.75 to 9.32 for R, 7.35 to 8.35 for E, and 7.74 to 9.14 for Y. R used 1.36% to 2.86% more fitting time than W across both budgets. The clocks exclude sampling, average updates, and readout. Prediction clocks cover 54 rows, ending before greedy selection and serialization. A control that uses the same average reuses its clock. Planning has operation counts only. Fixed order and shared CPU contention limit any speed comparison.

Each blind panel ran 38,912 distinct fits and 25,460,736 optimizer updates, reusing both masks' shared observations and both budgets' common prefixes. Each used 185,794,560 distinct draws. Development required 1,182,720 exact start evaluations to choose losses and readouts. Preliminary sizing used 832 fits on earlier development seeds. Two debugging jobs for development and two for validation used separate seeds and only the training grid. None enters the formal results.

## Verification Boundaries

The reference run used two workers under x86-64 Linux on the shared machine [HW4](../../../../measurements/hardware.md) with Python 3.15.3 and Rust 1.101.0. The compiler used edition 2024, optimization level 3, and one code generation unit. The four panels took 14.09, 6.93, 166.93, and 161.33 seconds. Selecting controls added 5.50 seconds. Checking validation added 0.93 seconds. These times exclude compilation and archive review. The [panel costs](../../../../measurements/samples.md) (`panels.tsv`) separate elapsed collection from the two early checks. The blind panels had no tuning or scoring during collection.

A clean source copy produced a second executable with the same compiler for AArch64 Linux, using Zig 0.17.1 as the linker driver and stripping symbols. We replayed every worker request on four Arm cores, carrying over the frozen control indices from the reference run. The SHA-256 digests matched for all four uncompressed payloads, 133,176,640 bytes in total. These include the observed aggregates, action orders, retained scores or choices, and the first fit's parameter snapshots in each task and panel. A static check of these builds found no fused multiply-add instruction or dynamic dependency on a separate math library. These checks cover the recorded outputs on these builds. They give no guarantee for every optimizer state, compiler, or architecture.

The [decoder](readout.py) regenerates all observation counts, checks the reward totals, and reconstructs the first fit's scores from the nine recorded models per readout. It checks the sampled masks and floating point outputs and compares forward state occupancy with backward policy evaluation. The [gradient tests](tests.rs) check complete and masked derivatives, single-action menus, terminal rewards, and current successor values after a target copy. The sampled control tests also compare online weights after every update against the original implementation.

Checking a separately verified backup and reconstructing all tables took 77.18 seconds. A clean source copy verified the archive with Python 3.11.18 in 74.68 seconds. A separate calculation on the Arm payloads enumerated all 729 deterministic policies for each coordinate. It reproduced 48 development choices, 396 neural mean returns, 60 paired decisions, and 120 risk limits using direct binomial sums. These checks reuse the same observations.

## Reproduce

Run from the repository root with Rust 1.95 or newer and Python 3.11 or newer. The [build helper](build.py) binds a private objective to the existing reference training loop in memory. It leaves the original files and the library unchanged. Ordinary checks require neither the archive nor a network connection.

```sh
study=crates/bench/compare/compute/history/retarget
(cd "$study/.." && sha256sum --quiet -c retarget/source.sha256)
(cd "$study" && sha256sum --quiet -c commitment.sha256)
python3 -BS "$study/test_retarget.py"
python3 -BS "$study/build.py" --test
```

To check the recorded measurements, set `records` to the restored directory with the [ten required files](records.sha256). The [reviewer](review.py) rejects missing, extra, or altered inputs. It builds a small [counter](counter.rs) and reconstructs the controls, outcomes, diagnostics, and decisions.

```sh
python3 -BS "$study/review.py" --records "$records"
```

To retrain from source alone, use a fresh location. The [collector](run.py) uses two workers and the local [seed commitment](commitment.sha256). It freezes control indices after development and fully validates a fresh source panel before starting the two blind panels. The second command verifies the [uncompressed training payloads](../../../../measurements/samples.md) (`payload.tsv`), all decisions, and deterministic cost columns. New clocks and compression can differ.

```sh
mkdir -p archives/lab
fresh=$(mktemp -d "$PWD/archives/lab/retarget.XXXXXXXX")
python3 -BS "$study/run.py" --records "$fresh"
python3 -BS "$study/review.py" --records "$fresh" --retrained
```
