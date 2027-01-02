# When Should Verification Take Turns?

**The preferred order changed with the budget.** In two new blind panels, checking the smallest gaps first beat taking turns at 8,192 moves per pool. Taking turns beat that same order at 16,384. The four methods used exactly the same number of visits, model calls, and verification moves in every pool at each cap.

Between Gap and Round, the data favor Gap at the smaller cap and Round at the larger one. Choosing by cap gained just **0.000155 payoff per decision** over the tuned serial order with equal weight on the two caps. Keep the general default unchanged. At 8,192, Slot scored 0.000044 higher than Gap in the blind sample. The protocol included Slot in tuning and did not test Gap for superiority over Slot. Choosing a default would require a direct test against Slot, other continuation policies, and measurements of actual latency.

## What a Check Buys

A pool contains eight independent Othello positions with 24 empty squares. Each search uses a common regression model, uniform priors, and a 48 visit plan with no root noise. Compare the recommendation after 32 visits with the final recommendation from that same graph. If they differ, the later move becomes the sole proposal. The [protocol](protocol.md) fixes all choices before collection.

Each verification pair plays out both moves to the end under uniform play. Count both first moves and all passes. Check for acceptance after 16, 32, 64, 128, and 256 cumulative pairs. The [test](../verify/actions.py) needs positive average gain and a mixture statistic of at least 160. A proposal closes on acceptance or at 256 pairs. A pool stops at its move cap or when all proposals close. Only an accepted proposal changes a decision.

**Round** gives each open proposal one batch per turn in position order. **Slot** finishes one proposal before starting the next. **Gap** and **Wide** also finish one at a time, ordered by increasing and decreasing absolute difference between the 32 visit recommendation and the best visited alternative. The score uses the original side to move. Ties favor the earlier position.

At both caps [selection](../../../../measurements/samples.md) (`selected.tsv`) chose Gap as the tuned serial policy. In 256 development pools Gap and Slot advanced at 8,192, and Wide and Gap advanced at 16,384. Gap beat the other finalist in 256 further validation pools at each cap. Wide had higher validation gain at the smaller cap but had already dropped out. No blind score entered selection.

Independent games estimate payoff under uniform continuation. We assign one point for a win, zero for a draw, and minus one for a loss. Score every switch against its 32 visit action using the first 1,024 paired games. Unchanged decisions contribute zero. This estimates performance under one continuation policy. It leaves optimal play and other model fits open.

## Blind Tests

Each panel has 8,192 pools. The [paired tests](../../../../measurements/samples.md) (`paired.tsv`) count all 16,384 pool means with equal weight. Gains and intervals below use **millionths of payoff per decision**. The four simultaneous two sided 95% normal intervals use Bonferroni correction. All four contrasts passed the requirements of positive panel means, a positive lower limit, nonzero variance, and at least 32 unequal pools.

| Contrast | Panel A | Panel B | Mean | Interval | Unequal Pools |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gap minus Round at 8,192 | 63.9 | 301.8 | 182.9 | [46.1, 319.6] | 1,161 |
| Round minus Gap at 16,384 | 423.6 | 196.0 | 309.8 | [174.9, 444.7] | 1,875 |
| Sum of those differences | 487.5 | 497.8 | 492.6 | [343.2, 642.1] | 2,384 |
| Choosing by cap minus tuned serial | 211.8 | 98.0 | 154.9 | [87.5, 222.3] | 1,875 |

The first three tests establish the reversal for this model and uniform continuation. The smaller cap showed a weak signal on panel A. The mean of 63.9 was smaller than its standard error of 77.6, while panel B gave 301.8 with standard error 77.2. The protocol requires matching directions on the panels and tests the pooled effect.

Gap minus Round correlated at 0.394 across caps on the same pools. The third test uses the paired difference between budgets. Selection chose Gap twice. The last contrast therefore equals half the second in every pool, all of its gain comes from the larger cap, and its standardized statistic is identical. We retained all four terms in the correction. The last row supplies no independent confirmation.

Of 131,072 blind positions, 18,599 had a proposal. Across the [online pools](../../../../measurements/samples.md) (`opportunity.tsv`), 4,733 had no proposal, 6,495 had one, and 5,156 had competing proposals. The cap constrained 10,206 and 4,859 pools respectively. Of those, 5,131 and 4,859 had competing proposals. Gap and Round picked different actions in 1,164 and 1,877 pools. Their scores differed in just 7.1% and 11.4% of all pools. Each of those narrower groups is descriptive.

| Cap | Order | Gain per Decision | Switches | Pools with Switches | Upper Risk in Those Pools |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,192 | Slot | 0.002853 | 2,669 | 2,635 | 0.235% |
| 8,192 | Gap | 0.002808 | 2,670 | 2,638 | 0.235% |
| 8,192 | Wide | 0.002757 | 2,570 | 2,537 | 0.244% |
| 8,192 | Round | 0.002625 | 2,128 | 2,095 | 0.295% |
| 16,384 | Slot | 0.004214 | 5,471 | 5,181 | 0.119% |
| 16,384 | Gap | 0.004278 | 5,522 | 5,209 | 0.119% |
| 16,384 | Wide | 0.004151 | 5,429 | 5,132 | 0.121% |
| 16,384 | Round | 0.004588 | 5,104 | 4,831 | 0.128% |

A breakdown after collection compares actions unique to each of Gap and Round within that pair of policies. At 8,192 moves, 884 switches unique to Gap gained 0.1154 each on average. The 342 unique to Round gained 0.2281 each. Gap gained more in total. At 16,384 moves, Gap again switched more often, with 1,303 unique switches averaging 0.0652. Round gained 0.1419 each on 885 unique switches and gained more in total. Round beat Gap in 920 pools and lost in 955 at the higher cap. The size of the gains mattered.

The check counts help explain this pattern. At the smaller cap, 824 of those 884 Gap switches passed at 128 pairs. All 342 Round switches passed by 64. At the larger cap, 1,101 of those 1,303 Gap switches waited for 256 pairs. All 885 Round switches passed by 128. Pools with exactly two proposals contributed 87.7% of the net advantage for Round at the larger cap. These observations suggest testing how to choose between another check and starting a new proposal.

## Severe Declines

A severe switch loses at least 0.25 in **expected** payoff against the original move. An independent audit starts at 1,024 pairs. If the interval of radius √(176 / n) still touches −0.25, continue through 4,096, 16,384, and 65,536 pairs as needed. At that point count unresolved outcomes as possible harm. Only the initial 1,024 pairs enter mean payoff. The simultaneous Hoeffding error allowance is below 0.001.

A pool is at risk if any switch is severe. The columns `low` and `high` in [quality.tsv](../../../../measurements/samples.md) both give upper limits. The first covers all pools and the second covers only pools with switches. Each uses a one sided exact binomial interval with error 0.049 / 24. Both must fall below 5%. Even zero events would require at least 121 pools in each denominator. The conditional risk applies to a pool with at least one switch, even if that pool changes several actions. The evidence rule instead controls false acceptance for a single proposal. Payoff and risk have separate error budgets, so a joint claim can have error up to 10%.

Every policy passed both limits. The four primary orders had zero certain or unresolved severe switches. Their upper limits over all pools were 0.038%. They still made mistakes. In the [worst initial case](../../../../measurements/samples.md) (`cases.tsv`) for both recommended orders, panel B, pool 377, slot 1, the verification mean for changing from square 0 to 63 reached +0.1328 at 128 pairs and the proposal passed. The independent audit gave −0.1992 at 1,024 pairs and −0.1809 at 65,536. Indices start at zero.

In all initial audit pairs for Gap switches at 8,192, 357,020 wins became losses and 535,268 losses became wins. The corresponding counts for Round at 16,384 were 734,262 and 1,025,537. The outcome table also counts moves to and from draws. These counts depend on sharing random tapes within pairs. A lost game alone cannot establish a severe decrease in expected payoff.

## Equal Work

In each pool, the proposal and the games for every candidate are fixed in advance. All four orders spend the smaller of the cap and the total demand through acceptance or exhaustion. An unfinished batch consumes the balance and reveals no evidence. All 10,206 and 4,859 constrained pools ended inside a batch.

Every blind order used 6,291,456 visits and 6,392,273 actual model calls at each cap, with one row per call. No search stopped early. There were 621 tied estimates after rounding and no missing estimates. Verification used 91,425,407 and 159,666,641 played moves, or 68.1% and 59.5% of the respective allowances. These totals include the unfinished moves below. A completed pair enters the ledger only if its entire batch finishes.

| Cap | Order | Pairs in Complete Checks | Unfinished Moves | Verification | Replay |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,192 | Slot | 1,464,752 | 13,982,883 | 21.50 to 38.94 | 3.73 |
| 8,192 | Gap | 1,465,248 | 13,957,747 | 21.48 to 38.90 | 3.54 |
| 8,192 | Wide | 1,463,872 | 14,027,340 | 21.49 to 39.05 | 3.36 |
| 8,192 | Round | 1,451,344 | 14,691,408 | 21.32 to 34.96 | 3.76 |
| 16,384 | Slot | 2,871,552 | 7,843,332 | 42.11 to 45.64 | 4.52 |
| 16,384 | Gap | 2,870,784 | 7,886,833 | 42.06 to 45.58 | 4.53 |
| 16,384 | Wide | 2,876,320 | 7,589,873 | 42.17 to 45.57 | 4.48 |
| 16,384 | Round | 2,741,616 | 14,715,109 | 40.21 to 47.98 | 4.75 |

The [work ledger](../../../../measurements/samples.md) (`work.tsv`) reports clocks per stage. Times above are microseconds per position. Search averaged another 59.05 µs, including 3.76 µs for regression. The worker timed whole batches. The lower time counts only complete batches. The upper time includes the whole interrupted batch. The local Python replay clock covers ordering and decisions on stored records. The remote worker measured search and games. At 16,384, Round spent 1.87 times as many moves on incomplete batches as Gap and completed 4.5% fewer pairs in full batches. The verification time ranges overlap. These clocks give descriptive bounds and cannot establish equal latency or faster decisions.

## Proposing a Rival Directly

On every eighth blind pool, the Rival policy takes the best visited alternative after 32 visits and checks in Gap order. Its [comparison](../../../../measurements/samples.md) (`quality.tsv`) with Gap on the same 2,048 pools is descriptive. Rival proposed a switch in all 16,384 positions. The extended search proposed 2,269. We reused 1,484 common candidates and their games.

| Cap | Method | Model Calls | Verification Moves | Gain | Switches |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,192 | Gap subset | 799,050 | 11,439,907 | 0.002534 | 311 |
| 8,192 | Rival | 540,196 | 16,777,216 | 0.002417 | 395 |
| 16,384 | Gap subset | 799,050 | 19,934,532 | 0.003957 | 661 |
| 16,384 | Rival | 540,196 | 33,554,432 | 0.004079 | 908 |

Rival saved 32.4% of model calls and spent 46.7% and 68.3% more moves. Its only unresolved severe switch was at the larger cap on panel A, pool 2,904, slot 4. Changing 58 to 62 passed at 32 pairs with mean +0.59375 and scored −0.2056 at 65,536 independent pairs. The interval still included −0.25. The upper limits including this case were 0.411% over all subset pools and 1.016% among the 827 that switched.

## Collection and Independent Checks

The local machine [HW4](../../../../measurements/hardware.md) ran the fit, serial tuning, and table reconstruction. We used Rust 1.101.0, Zig 0.17.1, and Python 3.15.3 on x86 Linux. Each blind panel ran on two dedicated cores of a four-core [HW8](../../../../measurements/hardware.md) guest with glibc 2.39. Collection and packaging took 573.48 seconds for both panels together.

A second board implementation regenerated all 135,168 positions and the 131,072 training samples. Integer arithmetic reproduced all 272 normal equation entries. Solving with exact fractions changed the 16 coefficients by at most 2.1 × 10⁻¹⁶. We checked the first 16 proposals on each of the four sets and the first 16 additional direct proposals on each blind panel. Across those 96 candidates, 704 batches with 1,290,240 pairs matched all nine outcome counts and move totals. Rerunning the worker on 32 positions per set reproduced every field except clocks.

A separate reader sorted checks by position and stage and evaluated the evidence rule with logarithms. It used SciPy 1.18.1 to verify the intervals. All seven tables matched, including the 24 risk limits. We also replayed both cases discussed above with the second board implementation. An additional 7,000 synthetic schedules agreed on permissions to switch, steps, partial charges, completed looks, pair counts, and timing bounds. We also checked a separate copy of all records.

The [collection ledger](../../../../measurements/samples.md) (`collection.tsv`) includes development, validation, and both blind panels. The [worker](slice.rs) collected 135,168 distinct positions, 6,488,064 visits, 6,592,043 model calls, and 8,731,648 verification pairs covering 461,620,268 moves. Independent scoring took 582,227,968 pairs and 30,780,311,537 moves. Each trajectory served multiple policies. Charging all six serial configurations separately on both selection sets gives 1,198,620 model calls and 24,087,612 verification moves. These counts overlap collection. Refitting the model used another 8,205,813 moves and took 0.87 seconds.

The [registration](../../../../measurements/samples.md) (`registration.json`) binds 338 [source files](source.sha256), the worker, the protocol, the prior coefficient digest, and four seed commitments. The [selection lock](../../../../measurements/samples.md) (`frozen.json`) binds the registration, fit, selection sets, and selected methods before either blind panel. We held the seeds locally. We did not inspect the blind results during collection.

For a fresh run, use a checkout path without spaces. Start at the repository root with the locked dependencies in the local Cargo cache and Clippy installed.

```sh
d=crates/bench/compare/compute/width/slice
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/slice.XXXXXXXX")
python3 -BS "$d/test_slice.py"
python3 -BS "$d/compile.py" --work "$w/build" --check
python3 -BS "$d/compile.py" --work "$w/build"
python3 -BS "$d/review.py" --collect "$w/build" --workers 2 \
  --records "$w/records" --out "$w/results"
```

Add `--seeds "$d/seeds.json"` to the last command to reuse the positions. The worker supports one or two CPU processes. We added `--portable` to the release build to link with Zig for x86 Linux and glibc 2.31. A local build can use the default linker. Executable digests and clocks may vary.

To check the [archived run](records.sha256), use the matching source snapshot. Set `r` to the restored directory containing its eleven records. The [reader](review.py) verifies both locks, checks the model, board paths, legal moves, and work counts, and rebuilds all tables with saved clocks.

```sh
d=crates/bench/compare/compute/width/slice
python3 -BS "$d/review.py" --records "$r"
```
