# Allocating Search for a Whole Policy

**For these densely observed graphs, start with the pooled empirical model.** It gave the highest mean return on each blind panel and took the least time to prepare on average. It still made severe mistakes on inventory. Across both panels, uniform search cost more and returned less than the zero-search forecast in all ten settings. Concentrating search on frequently visited states with disagreeing forecasts improved on uniform in all ten means, but placing the same quotas at random did better and cost less. None of the ten settings met the joint requirements.

The strict test has little sensitivity to small gains on the cliff and inventory. Even constant gains would need to exceed about 2.13 and 0.098 respectively. For scale, pooling improved mean return over zero by 0.0053 on the cliff and by 0.0135 and 0.0299 on the two inventory tasks. The observed rankings and costs inform the choice here. Failure to clear a lower bound alone cannot establish harm.

## What Changes When a Policy Is Deployed?

The [root comparison](../README.md) evaluated an action followed by an optimal continuation. We now fill an entire policy table before deployment. Whenever execution revisits a state, it takes the same stored action. Each independent graph fit supplies **one** return from reset under its true transition law. An action that looks good in isolation can send the process into states where the policy makes costly mistakes.

The [protocol](protocol.md) combines two observable signals. Discounted visits d estimate how often the zero-search policy reaches each state under the empirical model. Disagreement g measures the average cost of acting on the mean forecast when either of two forecasts is used as the reference. The joint schedule ranks by their product and gives each state up to 32 visits while the graph budget lasts. An unvisited state keeps the mean forecast's greedy action. A state with either score rounded to zero joins a random tie for any remaining budget.

The average budgets are 8 and 16 visits per live state. All nine paid planners use the real serial model search with Sequential Halving, standardized values, and zero root noise. Each graph has the same planned visits across these methods. The trial measures several different decisions.

- **Placement.** Visits and gap use one signal each. Random assigns exactly the same concentrated quotas without looking at the signals.
- **Coverage.** Uniform spreads visits evenly. Floor reserves half the uniform budget at every state and assigns the rest by g. Balanced reserves the same minimum and assigns the rest by the product.
- **Search configuration.** Play uses the default sixteen-candidate search with Tracking. Except for play and tuned, the paid methods use the winner of the uniform grid. Tuned uses the winner selected specifically for joint placement.
- **Alternatives to search.** Zero deploys the mean forecast. Direct uses the first forecast wherever joint allocates search. Pooled solves one empirical model using the same 48 observations per legal row.

We sampled 16 transitions per legal state and action in each of three batches. Search uses transitions from the first batch and continuation values fitted on the second. These give the first forecast q. The third batch provides the second forecast r for the mean prior and the placement score. Searching a disputed action can put more weight on first-batch errors. Pooled fits a single transition law to all three batches. Comparing it with search changes both the use of the data and the planning algorithm. No planner receives true probabilities or deployment returns.

The [collector](main.rs) seeds observation sampling with the graph seed. The [search](tree.rs) adds the state index to that seed, so the two initial seeds coincide at state zero. The frozen search consumes no random draws. [Zero root noise](../../../../../../src/search/_root.rs) skips the Gumbel draws, [equal-prior shuffling](../../../../../../src/search/_settings.rs) stays off, and [chance nodes](../../../../../../src/search/_chance.rs) allocate visits by probability deficit. The allocation tie order uses the bitwise complement of the graph seed. A study enabling random search should give it a separate stream.

[Selection](../../../../measurements/samples.md) (`selected.tsv`) used 64 development graphs and 64 validation graphs for each of the small lake, cliff, and original inventory. Each grid advanced two finalists per task, budget, and allocation. Candidate counts, interior rules, and depth limits could change. A code such as `p-2-0` means PUCT at 0.4 with two candidates and no depth cap. A leading `t` means Tracking. Equal results are resolved by recurrent rows and name. Several small lake configurations had identical outcomes. Selection there need not distinguish the interior rules.

We transferred the small lake choices to the larger map and the inventory choices to different demand levels. Each of two new blind panels includes 512 graphs per task. These are independent fits on the same three grid layouts and independent demand draws on inventory. Only the larger lake holds out the layout itself. Both budgets and all schedules in a graph use the same observations.

## Deployed Return

The table gives expected discounted return from reset on 1,024 fits in each row. Larger values are better. The final column is the distribution-free lower bound for joint minus uniform. The two budgets share fits. Zero and pooled run once and appear in both rows.

| Task | Visits per State | Zero | Uniform | Random | Joint | Pooled | Lower vs Uniform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small lake | 8 | 0.057113 | 0.051230 | 0.056127 | 0.053890 | 0.058419 | 0.001774 |
| Small lake | 16 | 0.057113 | 0.053299 | 0.055100 | 0.053605 | 0.058419 | −0.000511 |
| Cliff | 8 | −9.955036 | −9.965479 | −9.956215 | −9.959186 | −9.949737 | −2.111106 |
| Cliff | 16 | −9.955036 | −9.960182 | −9.957187 | −9.959013 | −9.949737 | −2.116198 |
| Inventory | 8 | 2.155405 | 2.149777 | 2.154955 | 2.153411 | 2.168857 | −0.094208 |
| Inventory | 16 | 2.155405 | 2.154649 | 2.155275 | 2.154925 | 2.168857 | −0.097520 |
| Large lake | 8 | 0.004346 | 0.003696 | 0.004213 | 0.003894 | 0.004650 | 0.000129 |
| Large lake | 16 | 0.004346 | 0.003823 | 0.004074 | 0.003874 | 0.004650 | −0.000013 |
| Changed demand | 8 | 1.509835 | 1.504346 | 1.509279 | 1.506473 | 1.539690 | −0.095819 |
| Changed demand | 16 | 1.509835 | 1.509278 | 1.512485 | 1.511114 | 1.539690 | −0.095990 |

Joint improved over uniform in the pooled means throughout. At 16 visits, the difference was negative on the small lake in panel B (−0.000035) and on original inventory in panel A (−0.000102). Only the two lakes at eight visits cleared both mean bounds for that component. Even there zero and random had higher means. Descriptively, random also exceeded uniform throughout. A comparison against uniform alone mixes changing the locations of searches, giving some states no search, and changing the declared halving budgets. Against random, joint trailed on both panels in eight comparisons. The two original inventory comparisons changed sign between panels. These point differences alone do not establish that a different ranking would harm decisions.

The [full matrix](../../../../measurements/samples.md) (`metrics.tsv`) includes the other schedules. Joint trailed visits alone on both lakes and the cliff at both budgets. On the small lake at eight visits, giving every state a minimum reduced the mean to 0.04223 with gap and 0.04267 with product priority. Using a separately tuned search configuration raised joint to 0.05428 there. It still trailed zero. Switching directly to the first forecast on the selected states gave lower means than joint in every comparison. That forecast also supplies the search model's transition law. A disagreement can flag errors in that law as well as an opportunity to improve.

### Policy Feedback

For each graph, evaluate the advantage of the new action at each state assuming subsequent use of zero. Weighting those advantages by actual discounted visits under the new policy gives its exact gain over zero. Weighting them by visits under zero instead freezes the old state distribution. We verified the former identity for every policy. Both calculations use true dynamics only for evaluation.

With changed demand at 16 visits the frozen calculation averaged −0.00230 for joint against zero. The deployed mean difference was +0.00128, with 71 graphs reversing direction. Panel A gave +0.00284 and panel B gave −0.00028. Removing the largest absolute change, a gain of 0.616, would leave +0.00068 overall. The approximate lower bound was −0.00581. Neither a stable advantage nor a reliable reason to search follows from the positive pooled mean.

With original demand at eight visits, the product schedule expected to cover 77.24% of discounted visits. Under true dynamics the same searched states covered 72.38% of visits under zero and 61.27% after deployment. Random covered 24.92% after deployment. On the 6,144 searched states apiece, joint admitted and visited an optimal action on 3,349. Random did so on 3,828. Across all 24,576 states, including fallbacks, joint picked an optimal action 5,561 times against 5,591 for random. Frequency of use is only one part of the value of changing an action.

At 16 visits, joint spent 14.48% to 37.48% of visits on states where the rounded product was zero. The random tie rule determined the order there. The `zero_product` column includes both zero estimated occupancy and agreement between forecasts. The estimates `forecast_share`, `old_share`, and `new_share` give the fraction of live-state visit mass at states that received tree searches, using the indicated policy and dynamics.

For direct, zero, and pooled, all three shares are zero and `skipped` counts every state because they run no trees. These columns do not measure action changes. The `hits` column covers every final action, including direct readouts and fallbacks. For example, direct changed 848 of 1,024 maps relative to zero on the small lake at eight visits. It paid for forecast fitting, scheduling, and readout.

**Disagreement can be positive even when q favors the current action.** With q = (2, 0) and r = (0, 1), both q and the mean favor the first action, yet g is 0.5. In a descriptive check on original inventory at eight visits, 6,096 of the 6,144 states searched by joint had positive rounded g. Direct agreed with zero on 2,138 of those states and differed on 3,958. Joint changed the action on 283 of the 2,138 agreements. To reproduce the counts, filter the last vector of each blind `F` row by positive g and positive joint visits, then compare the direct, zero, and joint actions at the same indices. These counts describe states within fits. They give no estimate of the return gained by searching a state.

## Evidence

Each [summary](../../../../measurements/samples.md) (`summary.tsv`) row covers one task and one budget. The first two tests each require positive results against three references. Benefit compares joint with uniform, floor, and zero. Placement compares it with visits, gap, and random. Each needs a positive mean in both blind panels. The [paired table](../../../../measurements/samples.md) (`paired.tsv`) separates approximate normal and distribution-free lower bounds at a one-sided tail of 0.05/30. Only the latter together with the normal bound and both panel directions can meet the registered mean requirement. Other contrasts are descriptive. A deployment recommendation would also require both panel means within 1% of the severe threshold of pooled or higher, at no greater mean cost on either panel. Every setting failed this practical check.

The bounded check is demanding. Even with negligible variance, gains below about 0.00043 on the small lake, 0.000041 on the large lake, 2.13 on the cliff, and 0.098 on inventory cannot clear its lower bound. The [protocol](protocol.md#evidence-and-costs) derives these limits from the range of graph returns. A negative lower bound leaves the benefit unresolved. To show the effect of rare large differences, the paired table includes the mean after removing the graph with largest absolute change. No graph was dropped for the registered tests.

In the summary, `uniform` gives the search configuration used by joint and uniform. The `concentrated` column gives the configuration for tuned. The selections coincide on both lakes at 16 visits and on the cliff at both budgets. There joint and tuned are duplicate controls with identical actions. Their zero differences leave the normal bound undefined (`-`). The distribution-free formula still gives a negative lower bound. In these four comparisons `all_pass` covers the unconditional rate only. Both conditional denominators are empty and flagged as insufficient, so `risk_pass` is false.

For [risk](../../../../measurements/samples.md) (`risk.tsv`), the third test requires a severe loss rate below 5% separately against uniform and zero. The same number of severe losses uses three denominators. They are all graphs, graphs with any action difference, and graphs with a difference reachable from reset. Even under a perfect sample at least 125 graphs must contribute to a denominator, with at least one per panel. The conditional rates can be much higher than the unconditional ones. The paired table identifies each worst loss by panel and zero-based graph index. `gains` in the risk table counts severe losses in the reverse direction.

The reachable denominator counts each graph once if a differing action is reachable under either policy. Take a positive-probability path to such an action and stop at the first disagreement. Both policies take identical actions up to that state and hence can both reach it. Later differences may be reachable under only one policy. A separate traversal stopping each path at its first disagreement reproduced all 110 reachable counts for joint.

## Severe Losses

A severe loss is a drop in the deployed start return exceeding 0.02 on the small lake, 0.002 on the large lake, 5 on the cliff, or 0.05 on either inventory task. The table gives the number of severe losses for joint, the number of changed maps, and the number of reachable changed maps. Each row uses 1,024 independent fits. The last column gives upper limits among reachable changes against zero and uniform in that order.

| Task | Visits per State | Against Zero | Against Uniform | Upper Limits |
| --- | ---: | ---: | ---: | ---: |
| Small lake | 8 | 66 / 686 / 686 | 5 / 564 / 532 | 13.36%, 2.93% |
| Small lake | 16 | 72 / 771 / 765 | 19 / 502 / 474 | 12.91%, 7.40% |
| Cliff | 8 | 0 / 1,011 / 1,011 | 0 / 997 / 997 | 0.63%, 0.64% |
| Cliff | 16 | 0 / 1,009 / 1,009 | 0 / 713 / 706 | 0.63%, 0.90% |
| Inventory | 8 | 116 / 1,007 / 995 | 56 / 1,024 / 996 | 14.93%, 8.10% |
| Inventory | 16 | 94 / 1,024 / 1,001 | 24 / 1,017 / 805 | 12.40%, 5.19% |
| Large lake | 8 | 45 / 1,019 / 1,019 | 0 / 1,011 / 981 | 6.64%, 0.65% |
| Large lake | 16 | 50 / 1,021 / 1,020 | 1 / 990 / 976 | 7.22%, 0.88% |
| Changed demand | 8 | 191 / 1,000 / 964 | 124 / 1,023 / 886 | 23.82%, 17.72% |
| Changed demand | 16 | 148 / 1,013 / 942 | 40 / 1,017 / 612 | 19.46%, 10.00% |

Only the cliff cleared all risk requirements. Its `risk=1` in the summary concerns the probability across fits of losing more than 5 in expected discounted return relative to each reference. A single fall costs 100. This test neither estimates nor bounds the probability of a fall during an episode. On original inventory at 16 visits, comparing joint against uniform gives a 4.12% upper bound among all changed maps. Removing unreachable changes raises the bound to 5.19%. The observed rate remained below 5%. With changed demand, the observed rate itself rose from 3.93% to 6.54%.

The pooled empirical solution also carries risk. Against zero it lost severely on 72 of 1,013 reachable changes under original demand and 110 of 976 under changed demand. It gained that much on 167 and 308 respectively. These comparisons are descriptive and repeat across budgets because the policies themselves are unchanged.

Two cases at eight visits illustrate different mechanisms. In blind A, changed demand, graph 169, joint ordered 19 units at reset and returned 3.21890. Zero ordered 23 and returned 3.68554. In blind B, small lake, graph 491, both chose left at reset. Joint changed the actions at two reachable states and returned 0.02953 against 0.06882. Graph indices start at zero. For an individual case locate the `G` row by panel, task, and index. In its `D` rows the seventh field gives deployed return and subsequent entries give action, visits, recurrent rows, depth, admitted mask, and visited mask in live-state order.

## Cost Accounting

[Collection costs](../../../../measurements/samples.md) (`collection.tsv`) cover every configuration tried, including validation losers. Selection used 4,718,592 observations and 4,718,592 visits. The matching totals arise from this particular grid. The blind panels drew 76,480,512 transitions and spent 32,956,416 visits. Each graph contributed a zero policy, a pooled policy, and ten policies at each average budget. Direct used no tree. The other nine ran separately even when two selected configurations coincided.

[Per-policy costs](../../../../measurements/samples.md) (`metrics.tsv`) share the measured forecast fitting time among deployments that require both forecasts. A paid policy adds model construction, allocation, and all searches including readout, depth and mask checks, and tree release. Each searched state costs one initial row. Skipped states still incur forecast work. The pooled control pays for fitting the pooled transition model and its own solve. Its lack of model calls does not make it costless. Reported deployment costs exclude the common transition draws, copying the already fitted zero and pooled actions into output records, true graph scoring, independent checks, transport, and file operations. The table describes initial policy construction. After construction each step takes one action lookup.

Across blind graphs the nine paid methods used 1,809,408 initial and 29,023,749 recurrent model rows. The gap of 3,932,667 between visits and recurrent rows includes terminal and depth-limited reuse. Each graph paid for the actual sweeps of the shared fitted models once during collection. Across the two processes the recorded stages totaled 21.71 seconds for forecasting, 0.21 seconds for model construction, 10.89 seconds for the pooled solves, 2.90 seconds for scheduling, and 29.67 seconds for execution. Generating the transitions took another 0.20 seconds. The 65.58 seconds sum measured stages across two concurrent processes. Their time intervals overlap, so this sum can exceed the remote wall time.

The table reports mean total model rows and mean policy construction time in microseconds per graph. Zero and pooled use no search model rows. Compared with zero, uniform added 97 to 723 microseconds per graph. Pooled saved 174 to 4,311 microseconds by fitting and solving one model.

| Task | Visits per State | Uniform Rows | Joint Rows | Zero Time | Uniform Time | Random Time | Joint Time | Pooled Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small lake | 8 | 98.48 | 80.20 | 394.9 | 492.2 | 481.0 | 502.4 | 221.1 |
| Small lake | 16 | 173.73 | 161.42 | 394.9 | 554.7 | 556.1 | 579.1 | 221.1 |
| Cliff | 8 | 332.31 | 157.90 | 1,719.5 | 1,989.6 | 1,900.6 | 1,984.0 | 876.9 |
| Cliff | 16 | 477.92 | 310.88 | 1,719.5 | 2,133.1 | 2,049.9 | 2,131.4 | 876.9 |
| Inventory | 8 | 216 | 198 | 8,396.2 | 8,735.5 | 8,712.7 | 8,747.4 | 4,180.0 |
| Inventory | 16 | 408 | 396 | 8,396.2 | 8,921.7 | 8,888.8 | 8,924.7 | 4,180.0 |
| Large lake | 8 | 475.20 | 413.43 | 2,211.5 | 2,618.3 | 2,575.5 | 2,700.2 | 1,193.7 |
| Large lake | 16 | 854.28 | 805.48 | 2,211.5 | 2,934.2 | 2,953.0 | 3,068.2 | 1,193.7 |
| Changed demand | 8 | 216 | 198 | 8,476.4 | 8,820.4 | 8,789.6 | 8,820.3 | 4,165.7 |
| Changed demand | 16 | 408 | 396 | 8,476.4 | 9,008.6 | 8,972.6 | 8,999.8 | 4,165.7 |

Joint and random used identical model row counts on all inventory graphs. On the grids they matched in only 22 to 193 of 1,024 graphs per setting. Joint cost 21.4 to 124.7 microseconds more than random in all ten means. On the cliff at eight visits and depth two, joint used less than half the rows of uniform. Calculating visitation absorbed much of the search saving. The remaining mean difference of 5.6 microseconds is small compared with timing variation. Even with identical plans and actions, joint took 4.0 microseconds less than tuned in panel A and 6.5 more in panel B.

Development and validation used one pinned x86-64 Linux CPU with glibc 2.44. Both blind processes ran together in a four-vCPU Linux guest with glibc 2.39. It used [HW8](../../../../measurements/hardware.md). Panel A used processor 2 and panel B used processor 3. No other experiment used the guest concurrently. Physical host traffic was unknown. The remote job took 56.7 seconds including unpacking, both runs, compression, verification, and packaging. This excludes transfers. Differences in setup and processor sharing limit timing comparisons to each collection environment.

A single Rust 1.101.0 optimized binary produced all panels. Its SHA-256 was `1a1ec96be2d2b0d4f67d2f597b4b7f9fa6f6739547d430a88e1bcc7ff06a4b7e`. A clean native rebuild took 75 seconds. Its output matched all deterministic fields of twenty synthetic jobs. The separate synthetic tests use different seeds and add no evaluation evidence.

## Reproduction

Use the registered checkout with dependencies available in the offline Cargo cache. Run from the repository root. The [source inventory](source.sha256) binds both Rust crates, the worker, the Python checks, the [protocol](protocol.md), and [four commitments](../../../../measurements/samples.md) (`commitments.json`) to their measured bytes. The [salts](../../../../measurements/samples.md) (`seeds.json`) were kept locally until both blind panels finished. This is a local commitment without an independent custodian or timestamp.

Run ordinary tests without any measurements.

```sh
study=crates/bench/compare/compute/width/occupancy
sha256sum --check --quiet "$study/source.sha256"
python3 -BS "$study/test_occupancy.py"
mkdir -p archives/lab
work=$(mktemp -d archives/lab/occupancy.XXXXXXXX)
python3 -BS "$study/build.py" --work "$work" --check
```

For full archive review, point `records` to the restored directory containing exactly the four compressed panels. This command verifies source and record hashes, reconstructs all draws, rebuilds both grid selections, checks each policy and timing entry, and regenerates the tables. Use one worker on a restricted machine.

```sh
python3 -BS "$study/review.py" --records "$records" --workers 2
```

Fresh collection requires no measurements. Set `cpu` to a processor available to the current process. Use the same executable throughout. The two blind commands can instead run on separate pinned CPUs. Confirm both complete before reading or compressing either result.

```sh
set -eu
cpu=0
python3 -BS "$study/build.py" --work "$work"
mkdir "$work/tune" "$work/new"
for p in dev validation
do
    python3 -BS "$study/review.py" --jobs "$p" > "$work/$p.jobs"
    taskset -c "$cpu" "$work/occupancy-run" < "$work/$p.jobs" > "$work/$p.tsv"
    gzip -n -5 -c "$work/$p.tsv" > "$work/tune/$p.tsv.gz"
done
python3 -BS "$study/review.py" --records "$work/tune" --select > "$work/selected.tsv"
cmp "$work/selected.tsv" "$study/selected.tsv"
for p in blind-a blind-b
do
    python3 -BS "$study/review.py" --jobs "$p" > "$work/$p.jobs"
    taskset -c "$cpu" "$work/occupancy-run" < "$work/$p.jobs" > "$work/$p.tsv"
done
for p in blind-a blind-b
do
    gzip -n -5 -c "$work/$p.tsv" > "$work/new/$p.tsv.gz"
done
cp "$work/tune/"*.tsv.gz "$work/new/"
python3 -BS "$study/review.py" --fresh "$work/new" --workers 2
```

Each [deterministic signature](../../../../measurements/samples.md) (`decisions.tsv`) covers a complete panel. The four hashes alone cannot reconstruct individual actions. Fresh review checks them against newly collected panels while allowing new clocks. The independent Python evaluator reconstructs every empirical row from its seed. It verifies fitted greedy maps by solving their policy equations and testing Bellman optimality. It checks the recorded integer scores against independent estimates, then uses the recorded rounding to resolve near ties. Admission is checked within single-precision prior tolerance. It verifies budget arithmetic, schedule order, all action masks, and consistency of repeated searches. It does not reimplement tree routing. For every final policy it solves the transposed discounted system for occupancy and independently checks both the Rust return and the policy improvement identity.
