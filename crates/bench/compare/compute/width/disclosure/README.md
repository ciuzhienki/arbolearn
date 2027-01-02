# Can Future Batch Lengths Change the Next Check?

**The restricted dispatcher reproduced all 418,703 choices** in the [Evidence study](../evidence/README.md), including 214,890 with competing proposals and 45,186 interrupted checks. It had no access to future lengths, results, or audit scores. The [98,304 runs](../../../../measurements/samples.md) (`matches.tsv`) cover six policies, both move limits, and 8,192 pools. The same pools recur across policies and limits.

The archived inputs contain trajectories and aggregate results. We compared against a direct rerun of the frozen scheduler on those trajectories. There is no independent log of each original scheduling decision. These checks address the information needed to reproduce the published policies. They cannot establish behavior for arbitrary future implementations or inputs.

## What Can the Dispatcher See?

The [original reviewer](../evidence/review.py) hands the replay loop complete check sequences. It also computes total demand before replay. That total enters an assertion **after** the schedule runs. The [original selector](../evidence/priority.py) receives only open slots with their gap, progress and optional evidence bin, the rule and quota, the remaining balance, and a frozen table. Its planning price of 53 moves per pair is fixed.

We compared three executions under the [audit plan](protocol.md).

1. Run the frozen scheduler on complete records.
2. Run it with a [guard on each sequence](disclose.py). Availability comes from whether the proposed move changed between 32 and 48 visits. The frozen loop uses indexed reads. The guard checks these accesses and rejects a read before selection or from another slot. It cannot prevent other Python code from bypassing that interface. A partial batch provides only accounting fields to the replay loop.
3. Independently rank slots from the public gaps and [frozen ratios](../../../../measurements/samples.md) (`../evidence/trained.tsv`). The dispatcher commits to a slot and stage before receiving any information about its next check. A separate reader debits the moves. For a completed check it reports the charge and gate decision, adding a bin only for Evidence. It computes the gate independently by folding the nine paired outcomes into five payoff differences. On interruption it reports only that the budget is exhausted.

The [original reader](../evidence/ledger.py) parses full trajectories including audit rows. It recomputes the audit stopping rule from cumulative counts and retains the first and last audit samples. The independent dispatcher gets none of those records. The new reader separately checks the retained endpoint classifications and the first stopping decision. Intermediate audit parsing still relies on the original reader.

The [review](review.py) compares every attempted slot, stage, bin, competition flag, and acceptance or interruption, plus the final switched slots, paid moves, completed pairs, and clock bounds. The clock upper bound includes an entire interrupted batch for accounting. No clock enters a choice. The reviewer also checks published work, gains, and risk counts.

The [fixtures](test_disclosure.py) change future lengths, durations, and results at each stage while holding the observed prefix fixed. The choice up to and including the altered check must agree. After payment, different observations can change the order. With 850 moves left and batches costing 900 and 800, a reader that peeks could select the second slot while spending the same 850 moves as a reader starting with the first. The guard rejects the peek. An equal charge alone would miss it.

## What Changed Relative to Stage?

Both schedulers use the same balance, planning price, action gaps, and acceptance rule. Stage uses the historical ratios for a stage alone. Evidence also conditions on the bin of the latest completed check. The difference includes changes in lost work on interrupted batches. Slot, Round, and Quota do not price the remaining balance.

The [breakdown](../../../../measurements/samples.md) (`stage.tsv`) groups pools by the observed order of attempted checks, including interruptions. In pools with a different order, compare Evidence's completed pair count with Stage's. Each contribution divides that group's uniform payoff difference by **all** 65,536 positions. Units are millionths per position.

| Cap | Same Order | Fewer Pairs | Equal Pairs | More Pairs | Total Gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 6,470 pools | 511 pools | 1,208 pools | 3 pools | |
| Contribution | 0 | +276.1 | +324.8 | −5.7 | +595.3 |
| 16,384 | 5,829 pools | 112 pools | 1,532 pools | 719 pools | |
| Contribution | 0 | +133.7 | +104.7 | +260.5 | +498.9 |

At the lower limit Evidence completed 8,832 fewer pairs overall. At the higher limit it completed 18,160 more. The equal count groups show that a gain can coexist with the same amount of completed verification. These groups depend on how the schedules played out. They cannot isolate a causal effect of truncation or individual results. The original [paired intervals](../../../../measurements/samples.md) (`../evidence/paired.tsv`) apply to the totals.

## Does a Positive Mean Suffice?

This question is **exploratory**. The [original verification](../verify/README.md) also considered 64 visits. The available Evidence records cover only 32 visits extended to 48. No choice among the following readouts was fixed on independent data for this comparison.

- **Evidence** accepts at the first completed check with positive cumulative payoff difference and mixture statistic at least 160. It stops checking that proposal on acceptance or after 256 pairs.
- **Last** keeps exactly that scheduling and stopping process. Afterward it switches wherever the last completed cumulative mean was positive, including proposals that never passed the gate. With no completed check it keeps the original action. An interrupted check contributes no observation. This rule spends the same moves as Evidence in every pool. Using positive means to stop early would produce a different trace.
- **Mean** and **Fixed** each use a fixed target of 64, 128, or 256 pairs per proposal, processing slots in position order. Both pay to that target or until the move limit interrupts a check. Only completed targets can switch. Mean requires positive cumulative payoff. Fixed also requires the mixture statistic to reach 160 there. Each pair shares all moves and checks. Their order and expenditure can differ from Evidence.

The [mixture test](../verify/protocol.md#decision-rule) guards against expected losses of at least 0.25. A positive observed mean is a separate requirement. Neither condition establishes a positive true gain. If the true gain is at most −0.25 under uniform continuation, fresh independent verification pairs give probability at most 1/160 of ever crossing 160 for that proposal. With at most eight proposals the bound is 5% per pool for a fixed policy requiring the threshold. It gives no such limit conditional on switching or under Edge or Interior. For example, suppose a single pair gains two with probability 7/16 and loses two otherwise. The expectation is −0.25. Mean 64 would still switch with probability 12.86%, the binomial probability of at least 33 gains.

The [outcomes](../../../../measurements/samples.md) (`outcomes.tsv`) show uniform gain relative to keeping every original recommendation. A severe change costs at least 0.25 in expected payoff. We report pools with certain / possible severe loss, where possible includes certain and unresolved cases. Each count covers 8,192 pools. Edge prefers legal moves on the border. Interior prefers moves off the border. Both revert to uniform play when necessary.

| Cap | Readout | Paid Moves | Uniform Gain | Uniform | Edge | Interior |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | Evidence | 45,492,466 | 0.003231 | 0 / 0 | 4 / 16 | 0 / 3 |
| | Last | 45,492,466 | 0.004627 | 1 / 13 | 52 / 170 | 9 / 51 |
| | Mean 64 | 29,397,014 | 0.004425 | 2 / 17 | 59 / 209 | 16 / 65 |
| | Mean 128 | 42,803,724 | 0.003458 | 1 / 3 | 35 / 119 | 8 / 34 |
| | Mean 256 | 47,316,992 | 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 16,384 | Evidence | 79,591,425 | 0.005029 | 0 / 0 | 14 / 57 | 1 / 10 |
| | Last | 79,591,425 | 0.005586 | 1 / 2 | 35 / 140 | 5 / 34 |
| | Mean 64 | 31,251,616 | 0.004834 | 2 / 19 | 65 / 227 | 17 / 72 |
| | Mean 128 | 58,793,411 | 0.005030 | 1 / 5 | 50 / 183 | 8 / 47 |
| | Mean 256 | 85,606,693 | 0.003793 | 0 / 0 | 20 / 80 | 3 / 22 |

On the Evidence traces, Last increased uniform payoff by 0.001397 and 0.000557. Its paired standard errors were 0.000082 and 0.000051. It switched 3,903 and 4,365 positions against 1,493 and 3,010 for Evidence. Each cap had one pool with certain severe loss under uniform play. A check of the panel and pool indices found two distinct pools. Both budgets reuse the same underlying positions.

**At 8,192 moves**, Mean 64 gained an extra 0.001194 over Evidence per position under uniform play with paired standard error 0.000093. It spent 35.4% fewer moves in total. Actual charges agreed in only 3,299 of 8,192 pools. Uniform severe counts rose from 0 / 0 to 2 / 17. At the higher cap, Mean 64 trailed Evidence by 0.000195 with paired standard error 0.000068.

**At exactly matched expenditure**, the [paired differences](../../../../measurements/samples.md) (`differences.tsv`) compare Mean with Fixed. At the lower limit, Mean 64 gained 0.002600 over Fixed 64 with standard error 0.000107. Fixed 64 had 0 / 0 uniform cases. Both used 29,397,014 moves and charged identical amounts in every pool. At 128 pairs Mean gained 0.000818 and 0.001143 over Fixed at identical charges. At the higher limit Mean 128 and Evidence had nearly equal estimated uniform payoff. Their panel differences had opposite signs. Only 3,646 pools cost them the same number of moves. Edge severe counts rose from 14 / 57 with Evidence to 50 / 183 with Mean 128. At 8,192 moves neither readout could reach 256 pairs in any slot. The least expensive complete 256 pair proposal cost 13,442 moves.

**For risk among changed pools**, count each pool once even with several severe switches. Divide by `changed` for the fraction among pools with a switch. At 8,192 moves the possible Edge losses affected 16/1,476 such pools for Evidence (1.08%), 170/3,407 for Last (4.99%), and 209/3,495 for Mean 64 (5.98%). Under uniform play Mean 64 had 17/3,495 (0.49%). These are descriptive fractions. They do not give a per-switch risk or an upper confidence limit.

These are estimates under specified continuation rules, with no solver labels. Each switch uses the first 1,024 pairs from an [independent audit](../evidence/protocol.md#independent-outcomes-and-risk) for gain. The final audit classifies severe losses. Unchanged positions contribute zero. Paired standard errors use pools as the units. The same audits support every readout. The comparisons cannot support choosing a target in advance, and the original mixture guarantee does not apply to Mean or Last.

## Reproduction

From the repository root run the fixtures without an archive.

```sh
check=crates/bench/compare/compute/width/disclosure
python3 -BS "$check/test_disclosure.py"
```

For the complete replay set `records` to the directory containing the [twelve original files](../evidence/records.sha256) from the [Evidence reproduction](../evidence/README.md#reproduction). Use the recorded source tree and Python 3.11 or newer. The replay verifies the archive and the relevant original modules. It uses the stored legal move masks. The original reviewer independently reconstructs the boards.

```sh
python3 -BS "$check/review.py" --records "$records"
```

The additional audit reads the records in place. It requires no fitting, search, or new samples. Single worker replays took 37 to 70 seconds on a shared x86_64 Linux host using Python 3.12 and 3.15. A separate pass reconstructing the boards produced identical summary tables. A separate scan of the text records confirmed the counts and gains for all 42 supplementary outcome rows. All four tables must match byte for byte.
