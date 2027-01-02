# Choosing Which Proposal to Check Next

**Using the results observed so far improved decision quality under uniform continuation in all eight registered comparisons.** At the two caps, Evidence gained 0.003231 and 0.005029 payoff per position over the recommendation after 32 visits. Using progress alone gave 0.002635 and 0.004530. The policies used identical model calls, search visits, and verification moves in each pool.

For this model and uniform continuation, the data favor Evidence when verification moves and calls determine the budget. The extra gain over a tuned quota amounted to about five payoff points per 10,000 decisions. The scheduler added 5.83 and 4.18 µs per position over Quota at the smaller and larger caps. A change in later play also exposed severe losses. Keep the general default unchanged pending direct latency tests and checks against other opponents.

## What the Scheduler Sees

Each pool has eight positions with 24 squares left. The same 16 coefficient regression evaluates leaves for all policies. A search plans 48 visits using Tracking, Standardized values, uniform priors, and no root noise. If the recommendation at 48 visits differs from the one at 32, verify the later action against the earlier one. Equal recommendations require no verification.

Each pair plays both moves to the end under uniform play, sharing the same random tape. Wins score 1, draws 0, and losses −1 for the original player. The [acceptance test](../verify/actions.py) needs positive average gain and a mixture statistic of at least 160. Check after 16, 32, 64, 128, and 256 cumulative pairs. Accept the first passing proposal for a position and stop checking it. Otherwise keep the earlier action. The [protocol](protocol.md) fixes these rules, the controls, and all decision thresholds.

**Evidence** ranks open proposals by estimated gain per additional move. Reconsider the order after each completed check. The [scheduler](priority.py) uses a table indexed by check number, a bin of observed results, and the balance still available. The bin uses the sum of paired payoff differences divided by the square root of the sum of their squares. An all zero history scores zero. The scheduler selects a batch size only through its choice of position. Each position has the same sequence of checks.

### A Decision After 16 Pairs

Suppose 7,000 moves remain. The scheduler estimates that it could reach 128 pairs on either a fresh candidate or the current candidate. A new candidate has index 4.88 in millionths of payoff per move. The table shows the competing values for the current one. Counts are the training proposals still open after the first check. The index uses the best estimated rate through any affordable checkpoint.

| Observed Score | Training Count | Index | Choice Against a Fresh Candidate |
| --- | ---: | ---: | --- |
| Below −1 | 465 | 0.90 | Switch |
| From −1 to below 0 | 842 | 2.32 | Switch |
| From 0 to below 1 | 1,003 | 5.24 | Continue |
| From 1 to below 2 | 545 | 16.28 | Continue |
| At least 2 | 82 | 55.59 | Continue |
| Stage alone | 2,937 | 5.53 | Continue |

Thus early discouraging results can move another candidate ahead. Ordering depends on the balance. The 53 move price per pair only estimates which checkpoints fit. Actual charges count every action and pass. If the balance expires within a batch, charge the remainder and discard the check. The scheduler never learns its paired results.

### Fitting and Controls

We regenerated 2,560 historical [verification](../verify/README.md) pools with 2,944 candidates. Every trajectory includes five complete verification batches and 1,024 independent uniform audit pairs. For training, count the gain if a proposal would have passed within a given horizon and zero otherwise. Charge the additional moves through that horizon or first passage. Use only histories still open at the decision point. Each bin borrows 32 observations at the stage average to limit noise from sparse data. In [trained.tsv](../../../../measurements/samples.md), bin −1 denotes the whole stage. The last two columns store the largest ratio through each horizon as a reduced fraction.

**Stage** uses the same training positions and gate but pools all observations at the same stage. Comparing Evidence with Stage tests the added value of using the observed score bin to order checks. Both still see the progress, remaining budget, initial gap, and previous gate decisions. The comparison includes any changes in how the chosen batches fit the budget. Both index policies break ties by the smaller absolute gap between the current recommendation and its best visited alternative after 32 visits, then by position order. **Slot** checks positions to closure in order. **Round** lets each open proposal take a turn before revisiting an earlier one. **Quota** checks each position through a tuned number of pairs, then finishes the survivors in the same order.

The [quota comparison](../../../../measurements/samples.md) (`selected.tsv`) used 2,048 other historical pools with 2,339 proposals. At both caps, 128 pairs won over 32, 64, and 256. **Sorted** repeats this tuning in order of increasing gap and also selected 128. Sorted and Stage had identical pool gains in exploratory replay on the [previous study](../slice/README.md). We therefore kept Sorted descriptive and chose Quota as the primary tuned opponent before new sampling. Historical observations informed design and power calculations. Only the new pools contribute to the tests.

## Fresh Panels

Each of two panels has 4,096 independent pools. The [paired tests](../../../../measurements/samples.md) (`paired.tsv`) use means over all eight positions in every pool, including pools where no action changed. The table reports Evidence minus each control in **millionths of payoff per decision**. Intervals are simultaneous two sided 95% normal intervals with Bonferroni correction over eight comparisons. The final column counts positive and negative pool differences. Other pools tied.

| Cap | Control | Panel A | Panel B | Mean | Interval | Positive / Negative |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | Stage | 533 | 658 | 595 | [434, 756] | 275 / 95 |
| 8,192 | Slot | 512 | 560 | 536 | [330, 742] | 378 / 197 |
| 8,192 | Round | 651 | 711 | 681 | [495, 867] | 436 / 133 |
| 8,192 | Quota | 495 | 560 | 527 | [322, 733] | 376 / 196 |
| 16,384 | Stage | 567 | 430 | 499 | [364, 633] | 376 / 150 |
| 16,384 | Slot | 999 | 822 | 910 | [701, 1,120] | 645 / 339 |
| 16,384 | Round | 591 | 397 | 494 | [370, 618] | 409 / 155 |
| 16,384 | Quota | 519 | 401 | 460 | [328, 593] | 384 / 160 |

All lower limits and both means in each row exceeded the registered margin of 100 millionths. Every contrast had positive variance and more than 32 unequal pool gains. These comparisons share observations. In particular, Slot and Quota chose different actions in only three pools at 8,192 moves and 891 at 16,384.

### How Often Did Evidence Matter?

There were 9,238 proposals on 65,536 fresh boards. No search stopped early. We saw 310 ties after rounding the initial scores and no missing estimates. In [overlap.tsv](../../../../measurements/samples.md), the columns count pools with **different** check sequences, actions, or uniform gains. Evidence and Stage differed in sequence in 1,722 and 2,363 pools, and in action in 371 and 527. The sequences for Stage and Sorted differed in 46 and 112 pools. Their final actions agreed everywhere at 8,192 moves and differed in one pool at 16,384. Sorted adds little independent information. The eight primary contrasts retain the planned correction despite the near duplication of Slot and Quota at the smaller cap. They are correlated tests on two panels.

The [bin counts](../../../../measurements/samples.md) (`bins.tsv`) describe the prefixes chosen for another check. For instance, after the first 16 pairs at the small cap, 1,442 scheduled checks had a score below −1. Only 789 of these checks finished. None passed. A score of at least 2 led to 257 checks. Of the 233 that finished, 57 passed. These groups depend on prior choices and the remaining balance.

A breakdown after collection compared the two index policies. At 8,192 moves, 296 switches unique to Evidence gained 45.97 points in total. The 94 unique to Stage gained 6.96. At 16,384, the corresponding counts and gains were 493 and 37.11 for Evidence and 73 and 4.41 for Stage. All other final actions agreed.

## What Counts as Harm?

Each proposal receives independent audits under three continuation rules. Only accepted switches contribute to gains or harm. The first 1,024 pairs determine the mean gain under each rule. Unchanged moves score zero gain. The main target is uniform play. **Edge** favors a legal square on the border and **Interior** favors any square off the border. Both players prefer a square from the indicated group whenever possible. These two new preferences enter only the offline audits. None of these outcomes establish optimal play.

A severe change lowers expected payoff by at least 0.25. If an audit interval of radius √(176 / n) still includes −0.25 after the first 1,024 pairs, continue through 4,096, 16,384, and 65,536 pairs as needed. Count both unresolved and certain cases as possible harm. A pool counts once if it contains at least one such switch.

In the [outcome table](../../../../measurements/samples.md) (`quality.tsv`), both upper limits must fall below 5%. One covers all 8,192 pools. The other uses only pools with switches. A low risk over all pools cannot compensate for a high conditional risk. The simultaneous risk allowance reserves 0.001 for the audit intervals and divides 0.049 across 72 one sided exact binomial limits. Payoff and risk are separate families, with joint error up to 10% under the stated assumptions. These checks address different questions from the false acceptance bound for a single proposal.

Why does adaptive ordering preserve the original protection? A severe proposal under uniform play has mean paired difference at most −0.25. Under independent pairs, each nonnegative factor of the mixture then has conditional mean at most one. Crossing 160 at any look has probability at most 1 / 160. The adaptive scheduler can only remove opportunities to accept a fixed proposal on its random tape. A union bound over at most eight proposals gives 5% for an online pool. Conditioning on a switch can raise that probability. The two other continuation laws also fall outside this argument.

| Cap | Rule | Evidence Gain | Stage Gain | Quota Gain | Certain Pools | Possible Pools | Upper Risk | Upper Risk Given Switch |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | Uniform | 0.003231 | 0.002635 | 0.002703 | 0 | 0 | 0.089% | 0.493% |
| 8,192 | Edge | 0.003808 | 0.003089 | 0.003219 | 4 | 16 | 0.407% | 2.245% |
| 8,192 | Interior | 0.002576 | 0.002125 | 0.002129 | 0 | 3 | 0.165% | 0.915% |
| 16,384 | Uniform | 0.005029 | 0.004530 | 0.004569 | 0 | 0 | 0.089% | 0.259% |
| 16,384 | Edge | 0.005972 | 0.005303 | 0.005358 | 14 | 57 | 1.042% | 3.028% |
| 16,384 | Interior | 0.003837 | 0.003537 | 0.003533 | 1 | 10 | 0.302% | 0.879% |

Risk columns refer to Evidence. It switched 1,493 actions in 1,476 pools and 3,010 actions in 2,810 pools. Both limits passed at both caps. Edge still produced more possible harm for Evidence than for Quota. At the larger cap Quota had 10 certain and 45 possible severe pools, with a 2.909% conditional upper limit. At the smaller cap the counts were 3 and 11. The descriptive differences leave relative safety under Edge unresolved. Only the uniform rule enters the gain tests or supports a recommendation.

One [failure](../../../../measurements/samples.md) (`cases.tsv`) illustrates why the continuation matters. At panel A, pool 2,876, position 4, changing 17 to 26 passed verification after 128 pairs with an estimated gain of 0.219. Its last independent estimates were −0.026 under uniform play, +0.098 under Interior, and **−0.423 under Edge**. Indices start at zero. The cases table selects the worst first audit and the first possible severe case when present. Another Edge switch at the large cap, panel B, pool 1,373, position 4, scored −0.475 after 16,384 pairs.

Even under uniform play there were losses. Among the initial audit pairs on Evidence switches, 203,993 and 448,883 wins became losses, while 306,598 and 608,432 losses became wins. The [outcome counts](../../../../measurements/samples.md) (`quality.tsv`) include draws. These transitions depend on pairing and do not measure the frequency of severe declines in expectation.

## Work and Time

Every method at each cap used **3,145,728 visits and 3,195,781 model calls**, with one row per call. The verification charges were 45,492,466 and 79,591,425 moves. Each order spent the smaller of the allowance and total demand through acceptance or exhaustion. The smaller cap interrupted a batch in 5,092 pools and the larger one in 2,439. The table includes the interrupted moves. Pair counts cover only completed checks.

The 32 visit recommendation is only a payoff reference. Each of the six policies adds 16 visits per position before paying for verification. Across the fresh panels, the prefix cost 2,097,152 visits and 2,160,673 calls. Continuing to 48 cost another 1,048,576 visits and 1,035,108 calls. The reported gains against that prefix do not deduct these costs.

| Cap | Method | Pairs | Interrupted Moves | Verification | Scheduling |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,192 | Evidence | 752,704 | 5,693,449 | 44.76 to 67.75 | 17.97 |
| 8,192 | Stage | 761,536 | 5,228,264 | 45.28 to 67.10 | 13.93 |
| 8,192 | Quota | 760,272 | 5,295,466 | 44.89 to 66.84 | 12.15 |
| 8,192 | Slot | 727,952 | 7,004,336 | 42.95 to 78.27 | 11.72 |
| 8,192 | Round | 721,552 | 7,342,135 | 42.60 to 70.11 | 13.41 |
| 16,384 | Evidence | 1,404,640 | 5,323,863 | 83.83 to 95.21 | 21.01 |
| 16,384 | Stage | 1,386,480 | 6,285,011 | 82.55 to 97.44 | 18.63 |
| 16,384 | Quota | 1,384,448 | 6,392,304 | 82.23 to 97.02 | 16.83 |
| 16,384 | Slot | 1,432,448 | 3,855,799 | 84.55 to 91.38 | 15.85 |
| 16,384 | Round | 1,365,744 | 7,381,374 | 81.25 to 97.02 | 16.97 |

Against Quota, Evidence lost 397,983 more moves to unfinished batches at the smaller cap and 1,068,441 fewer at the larger cap. Against Stage, it lost 465,185 more and 961,148 fewer respectively. The gain at the smaller cap came despite fewer complete pairs. At the larger cap a different mix of completed checks and less waste may both contribute.

The times above are microseconds per position from the [work ledger](../../../../measurements/samples.md) (`work.tsv`). Verification counts complete batches at the lower end and includes the entire interrupted batch at the upper end. Scheduling measures Python replay including lookups and acceptance decisions. Shared search took 114.68 µs per position including 7.34 µs for regression. Search averaged 87.10 µs on A and 142.25 µs on B. The 1.63 fold difference and overlapping time ranges limit any comparison of speed on this shared machine. The observed gain at matched visits, calls, and moves does not imply an advantage at equal latency.

### Training and Collection

Refitting the regression took 0.46 seconds and 8,205,813 moves. Building the index from historical labels took another 0.35 seconds. Regenerating those labels cost 998,682 model calls, 39,850,402 verification moves, and 159,400,943 audit moves. The quota selection set cost 799,035 calls, 31,659,397 verification moves, and 126,640,326 audit moves. The two historical audits alone used 286,041,269 moves. Reusing the stored table and quotas avoids this cost on a new deployment of the same model. Charging all 16 quota configurations separately gives 12,784,560 calls and 250,350,728 verification moves, with 1.41 seconds of replay.

The [physical collection](../../../../measurements/samples.md) (`collection.tsv`) shares trajectories across policies. Including training and tuning labels and both fresh panels, it covered 102,400 positions, 4,915,200 visits, 4,993,498 model calls, and 3,717,376 verification pairs costing 196,548,313 moves. Independent scoring used 351,866,880 pairs and 18,584,315,805 moves. On the fresh panels, Edge cost 7,278,850,476 audit moves and Interior cost 5,689,805,819. These diagnostics assess the same decisions under other preferences. No policy paid for online checks under either bias, so the study cannot estimate the benefit or cost of adapting to those opponents. The timing pilot separately used 256 positions, 12,506 model calls, 9,472 verification pairs, and 1,892,352 audit pairs in 6.90 seconds.

## Independent Checks

The initial collection and analysis took 937.88 seconds with two local CPU workers on [HW4](../../../../measurements/hardware.md), x86 Linux, Rust 1.101.0, and Python 3.15.3. Reading the earlier archive and regenerating the historical labels agreed on 142,290 rows after excluding clocks.

An independent board implementation regenerated all 102,400 positions and 131,072 regression samples. All 272 normal equation entries matched integer accumulation. Solving with exact fractions changed each coefficient by at most 2.1 × 10⁻¹⁶. For the first 16 proposals on each of the four sets, 575 batches containing 1,311,744 pairs matched on all nine outcome counts and moves. We also replayed four adverse cases with 345,088 additional pairs. The original worker reproduced 32 sampled positions per set except clocks.

A second reader used logarithms for the evidence gate, ordered event lists for the fixed controls, and SciPy 1.18.1 to check the numerical tests. All nine tables agreed, including 65 training rows, eight payoff intervals, and 72 upper risk limits. We also checked a separate copy of all records.

## Reproduction

For a fresh run, start at the repository root in a checkout path without spaces. Install Clippy and cache the locked Cargo dependencies first. The build runs offline. The [worker](slice.rs) reuses the earlier Othello model, search, and uniform games. This command rebuilds all historical training and tuning labels from public seeds. No archive or additional Python package is needed.

```sh
d=crates/bench/compare/compute/width/evidence
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/evidence.XXXXXXXX")
python3 -BS "$d/test_evidence.py"
python3 -BS "$d/build.py" --work "$w/build" --check
python3 -BS "$d/build.py" --work "$w/build"
python3 -BS "$d/review.py" --collect "$w/build" --workers 2 \
  --records "$w/records" --out "$w/results"
```

The [registration](../../../../measurements/samples.md) (`registration.json`) binds the protocol, [sources](source.sha256), worker, regression digest, and two seed commitments. The [second lock](../../../../measurements/samples.md) (`frozen.json`) binds the training and tuning records, table, and both quota choices before either blind panel. The seeds were local and no independent custodian held them. Use `--seeds "$d/seeds.json"` on the last command to repeat the positions. The collector supports one or two CPU workers. Executable digests and times can vary.

For offline verification, use the matching source snapshot and set `r` to the restored directory containing the twelve [records](records.sha256). The [reader](review.py) checks both locks, reconstructs legal moves and accounting, refits the index from the records, and compares every table using the stored clocks.

```sh
d=crates/bench/compare/compute/width/evidence
python3 -BS "$d/review.py" --records "$r"
```
