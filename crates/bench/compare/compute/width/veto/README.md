# When to Veto a Switch Using a Past Game

**Two earlier choices helped when both players kept the same preference.** Among 49,152 pools of eight Othello positions, a paid recheck reduced clearly severe declines under border preference from 181 pools to 12. Always simulating border preference achieved the same 12. With the registered −0.10 cutoff for both policies, the cue's advantage over that fixed rule appeared under uniform play, where it gained another 0.0000982 per decision.

That protection had a price. Compared with keeping the first accepted switch, the cue retained 97.75% of the uniform gain and used 15.86% more moves for verification and history alone. All policies used the same model calls. Exchanging the history cues to simulate a change in preference raised clear severe declines from 12 to 129 pools. **The five tests support the cue in these two stable scenarios at the registered cutoff.** We make no general deployment recommendation. Public search defaults stay unchanged.

## What Can Be Learned from One Earlier Game?

Take a position in Othello with 24 empty squares and at least two legal placements. Search for 32 visits, record the recommendation, then continue the same graph to 48 visits. Each pool contains eight positions. All methods use the same fitted regression, Tracking, Standardized values, uniform priors, and no root noise.

When the recommendations differ, use [Evidence](../evidence/README.md) with a shared allowance of 16,384 moves per pool. That scheduler checks the proposed replacement under uniform play. A positive average difference and a mixture statistic of at least 160 at a scheduled check accept a switch. Every veto in this study restores the original 32 visit action. Positions without an accepted proposal keep their original actions. Their paired gains are exactly zero.

Consider two rules for play after the action.

- **Uniform** picks a legal move uniformly.
- **Edge** prefers legal squares in the outermost rows and columns. It samples uniformly within that set and falls back to all legal moves if necessary.

Both players follow the same rule and pass when forced. We measure a single decision by expected payoff under that continuation, with 1 for a win, 0 for a draw, and −1 for a loss. Each random choice uses a 64 bit remainder, giving a probability error below 64 divided by 2⁶⁴. There is no exact solver here. A border preference need not be stronger play. A single biased opponent against a different player would give a different target.

The same board and original verification appear under both rules. Neither identifies which rule will follow. The [original threshold](../verify/README.md) bounds the probability of accepting an individual severely harmful proposal under uniform continuation. Its numerical guarantee does not cover other rules or risk conditional on switching. Taking a subset of accepted proposals preserves the original unconditional protection on Uniform, regardless of how that subset is chosen.

## What Each Veto Sees

A service supplies a game from the same population for each nonempty pool. It starts at the initial board, with new random numbers, and runs through 24 moves or two consecutive passes. At the first two turns with both border and interior moves available, record whether a border move was chosen. Cue predicts Edge only when both turns occur and both choose the border. This bit is the only history input to the decision. The tested setting supplies a stable rule before and after the decision.

| Method | Additional Decision |
| --- | --- |
| Base | Keep every accepted switch |
| Tight | Keep it if the mixture was at least 640 at its first acceptance |
| Uniform | Recheck with four Uniform blocks |
| Edge | Recheck with four Edge blocks |
| Split | Alternate Uniform and Edge for two blocks each |
| Adaptive | Try Uniform and Edge once each. Give both remaining blocks to the lower mean and favor Uniform on ties |
| Cue | Use four blocks under the predicted rule |
| Shuffle | Apply Cue after randomly reassigning the two bits within each pool |
| Swap | Apply Cue after exchanging the bits in every pool |

Shuffle and Swap are offline controls requiring the paired scenario. Only the bits move. Histories of different lengths still participate in the same permutation. We charge every recheck policy for its own scenario's prior and count both priors in physical collection. The [policy](policy.py) sees no law label. Swap models a change of preference, with exactly the same boards and accepted proposals.

A block costs exactly 1,024 moves. For each pair we play both actions through the end with the same random tape, charging the initial moves and all passes. Discard the final incomplete pair without transferring any balance. A recheck uses four blocks and keeps the proposal if the pooled average difference over complete pairs strictly exceeds −0.10. A pair has the same weight regardless of its block. Equal block numbers under the same rule reuse the same observations across methods.

## Development and Costs Before Testing

The [prior study](../evidence/README.md) spent 998,682 model calls, 39,850,402 verification moves, and 159,400,943 audit moves to rebuild its historical labels. We read its [65 frozen ratios](../../../../measurements/samples.md) (`../evidence/trained.tsv`) directly. This run regenerated the 16 coefficient model from 131,072 examples with a total of 8,205,813 moves.

We used the earlier 8,192 pools for development. Their 3,010 switches in 2,810 pools cost another 24,657,920 simulated moves to check under both rules. Pilot histories reused a seed within a pool and were regenerated for each candidate. That cost 144,422 moves over 6,020 histories. We compared retention thresholds −0.15, −0.10, −0.05, and 0. We also tried allocating three of four blocks to the predicted rule. We chose −0.10 to balance retention under Uniform with a clear difference against Split on severe losses. The [protocol](protocol.md) records this choice and the development results. Split uses a fixed two plus two allocation. Edge spends all four blocks on Edge. Both use the same threshold chosen in development. Neither allocation received separate optimization. No new outcomes were used for tuning.

A throughput check on 1,024 separate pools used 399,472 model calls and 16,187,257 verification moves. It produced 369 accepted switches. Its requests cost 17,700 moves over 738 histories, 3,022,848 for rechecks, and 394,884,855 for audits. Request words started at 203,000,000, with stride 32 by position. Two histories ended early. This confirmed the need to permute only the predicted bit even if the two lengths differ.

After registration and before opening the new outcomes, we drew with replacement from the 8,192 development pools to retain dependence between the five tests. Among 100,000 draws of two panels of 24,576 pools, 92,597 passed all five tests. This planning diagnostic used shorter audits than the final study. It excluded the additional risk limits. The same pools helped choose the threshold, so the estimate can be optimistic. The [protocol](protocol.md) gives sensitivity to adverse votes and rules out extending the sample after inspection.

## Measuring Severe Harm

A switch is severe if its expected payoff declines by at least 0.25. Audits use fresh streams separate from proposals, histories, and rechecks. For the mean, use the first 1,024 pairs per accepted proposal and rule. Pool means always include all eight positions. The two rules share the same positions and count as separate scenarios.

For harm, use simultaneous intervals of radius √(200 / n) after 1,024 pairs, then after four times as many at each of five further looks. Stop when the interval excludes −0.25. A strict upper bound below the threshold makes the loss certain for this audit. A lower bound at or below the threshold makes it possible. Possible includes the unresolved cases at the last look. The total Hoeffding allowance for classification is below 0.001. This is a statistical classification under the specified simulator.

For each Edge comparison, count a favorable vote only if the control retained a certainly harmful action and Cue retained no possibly harmful action. Count an adverse vote if the control has no certain harm and Cue retained a possibly harmful action that the control dropped. All other pools count zero. This is the least favorable difference for Cue over joint resolutions of ambiguous labels. In particular, the same ambiguous action on both sides cannot produce an adverse vote by itself.

## How to Read the Tests

The [five registered comparisons](protocol.md) share a family error allowance of 0.049, giving 0.0098 per one sided test. A separate 0.001 covers errors in the audit labels. The first two comparisons use normal lower bounds on paired differences in pool means. Both panels and the combined lower bound must exceed the stated margin, with positive variance and at least 32 unequal gains. These intervals are approximate.

For each comparison of severe harm, require more favorable than adverse votes on both panels. Conditional on a nonzero vote, the one sided exact binomial test uses a null probability of one half. It pools both panels and must give a probability below 0.0098. We report the effective number of votes. The calculation sums integer binomial coefficients before division. An extremely small final probability can round to zero in double precision.

Separately, use possible harm to compute 36 one sided exact binomial upper limits across nine policies, two rules, and two denominators. Each receives 0.049 / 36. Each denominator must contain at least 129 pools to fall strictly below 5% even with zero events. The two error families have a combined nominal allowance of 10%. The normal approximation prevents a finite sample guarantee for the entire family. A recommendation requires all five primary comparisons, the four risk limits for Cue, and matched work among the seven recheck policies.

## Results on New Positions

We drew two panels of 24,576 pools each. The 393,216 positions had no repeats. Search produced 55,480 proposals and accepted 18,201 in 17,033 pools. The [quality table](../../../../measurements/samples.md) (`quality.tsv`) gives each method's average gain over keeping the 32 visit action everywhere. In the table below, gains are in millionths of payoff per decision. Harm counts are **certain / possible** pools out of 49,152. A pool counts once if any switch qualifies.

| Method | Uniform Gain | Switches | Harm | Edge Gain | Switches | Harm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 5,195.8 | 18,201 | 1 / 1 | 5,965.9 | 18,201 | 181 / 267 |
| Tight | 3,492.1 | 10,987 | 0 / 0 | 3,947.1 | 10,987 | 92 / 137 |
| Uniform | 5,083.1 | 16,124 | 0 / 0 | 5,805.0 | 16,124 | 135 / 201 |
| Edge | 4,980.8 | 15,719 | 0 / 0 | 6,432.5 | 15,719 | 12 / 23 |
| Split | 5,096.2 | 16,098 | 0 / 0 | 6,183.6 | 16,098 | 51 / 86 |
| Adaptive | 5,062.7 | 15,934 | 0 / 0 | 6,186.5 | 15,934 | 36 / 68 |
| Cue | 5,079.0 | 16,104 | 0 / 0 | 6,432.5 | 15,719 | 12 / 23 |
| Shuffle | 5,028.8 | 15,914 | 0 / 0 | 6,145.6 | 15,909 | 63 / 94 |
| Swap | 4,980.8 | 15,719 | 0 / 0 | 5,831.3 | 16,104 | 129 / 192 |

All five comparisons passed. The first [two tests](../../../../measurements/samples.md) (`means.tsv`) concern uniform continuation. They use the same millionths as above.

| Cue Minus | A | B | Mean | Lower Limit | Required | Unequal Pools |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | −113.27 | −120.33 | −116.80 | −138.07 | −300 | 2,078 |
| Edge | 103.58 | 92.91 | 98.25 | 66.31 | 0 | 3,344 |

Base cost less and had higher measured uniform gain. Its comparison tests a tolerance. At −0.10, always using Edge protected against border preference but lost more of the uniform gain. Uniform and Split rechecks also had higher uniform point estimates than Cue by 4.1 and 17.2 millionths respectively. No registered test checks whether Cue beats either policy on Uniform or stays within a specified margin of it.

A [retrospective analysis](../preference/README.md) used the original development pools to tune Cue and fixed Edge separately for the same average payoff objective. Both chose −0.15. Cue then gained 71.93 millionths over fixed Edge on Uniform. With equally common populations and symmetric history mismatches, Cue's estimated mean advantage disappeared at 13.63% mismatches, compared with 14.05% at the original shared cutoff. Changing only fixed Edge to −0.15 put the original Cue 1.21 millionths behind on Uniform. That stress test combines two different cutoffs with different uses of history. The following tests retain the registered −0.10 cutoff.

The other [three tests](../../../../measurements/samples.md) (`votes.tsv`) compare harm under border preference. Each panel lists favorable / adverse votes for Cue under the least favorable classification. The minimum difference divides the signed vote total by all 49,152 pools. The conditional tests use just the nonzero votes.

| Control | A | B | Effective Votes | Minimum Difference | Probability |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 70 / 0 | 55 / 3 | 128 | 0.2482% | 1.03 × 10⁻³³ |
| Split | 23 / 3 | 21 / 4 | 51 | 0.0753% | 6.06 × 10⁻⁸ |
| Shuffle | 29 / 0 | 23 / 2 | 54 | 0.1017% | 8.25 × 10⁻¹⁴ |

[History classification](../../../../measurements/samples.md) (`cues.tsv`) was easy. Of the 17,033 histories per scenario, 611 Uniform games predicted Edge and just one Edge game predicted Uniform. A separate count of eligible turns explains the near perfect recognition of Edge. Five Uniform histories and just one Edge history had fewer than two turns with both types of move. The Edge rule must choose the border at every such turn. That one prediction mistake left the decision unchanged. Under Edge the fixed Edge recheck and Cue chose identical actions on every position. Under Uniform the cue's mistakes changed 136 decisions from those of the Uniform recheck. The cue values differed in 16,421 pairs. Shuffle exchanged them in 8,514 pairs including pairs with equal values. All 22 pairs with unequal history lengths participated.

The upper limits for Cue on Uniform were 0.0134% over all pools and 0.0436% over the 15,130 pools with a retained switch. On Edge the corresponding limits were 0.0841% and 0.2791% over all pools and the 14,813 with a retained switch. All nine methods cleared the 5% limits on both rules. Even Base reached 0.6502% overall and 1.8743% among switches on Edge. The 5% screen cannot distinguish the methods in these samples. Evidence for fewer severe changes comes from the paired comparisons.

**Adaptive is a useful alternative when history is unavailable.** With the same four blocks it held severe Edge declines to 36 certain and 68 possible pools, versus 12 and 23 for Cue under a stable preference. Its uniform gain was 5,062.7 millionths. Because it ignores history, the policy would keep its decisions when the prior changes and can omit its cost. These comparisons are descriptive. We did not register a paired test against Adaptive.

### Where It Failed

Even correct identification leaves uncertainty about the proposed move. Of Cue's 23 possible severe Edge pools, 12 were certain and 11 remained unresolved. In the [case list](../../../../measurements/samples.md) (`cases.tsv`), B pool 7,856 slot 1 changed square 38 to 53. The Edge estimate was −0.4023 at 1,024 pairs and −0.3885 at 16,384. B pool 11,764 slot 7 changed 0 to 56. It remained unresolved at −0.2423 after 1,048,576 pairs. Indices start at zero.

The worst initial loss for Cue under Uniform was −0.2578 in A pool 11,740 slot 6. The estimate reached −0.1980 after 262,144 pairs, clearing the severe threshold. A mean decline can still matter. Under Edge, Cue's initial pairs included 1,841,025 wins becoming losses and 3,073,017 losses becoming wins. These counts describe paired games on a common random tape. Severe harm concerns an expected loss from one decision.

Cue relies on recognition of two specified simulators. Swap's 129 certain and 192 possible severe Edge pools show how readily a change in behavior can defeat that recognition. We did not test intermediate preferences, partial observations of the board, or competition against an optimizing opponent.

## What the Recheck Costs

The original 32 visit decision costs 12,582,912 visits and 12,965,005 model calls over all positions. Continuing each graph for 16 more visits costs another 6,291,456 visits and 6,210,641 calls. We summed both checkpoints from the raw search rows. Simply taking that final recommendation would use 18,874,368 visits and 19,175,646 model calls and no simulated games outside search. All nine policies pay that same search bill. We did not audit proposals outside the first accepted set, so the unchecked extension has no payoff estimate here. No search stopped at a proof. On top of search, the shared first verification spent 472,731,616 moves, including 31,278,411 lost to an interrupted batch in 14,512 pools. It completed 8,349,552 pairs. Base and Tight stop there.

Every paid recheck used 74,551,296 additional moves under either rule. A separate prior cost 408,687 moves on Uniform or 408,719 on Edge. The totals were 547,691,599 and 547,691,631 moves respectively. Within each scenario the seven paid methods spent identical moves in every pool. A method that ignores the cue could omit the history, reducing the total to 547,282,912 moves. These move counts exclude model evaluations and offline scoring. We did not compare spending the extra work on deeper search or additional first checks. Neither a total cost advantage nor superiority at equal runtime follows.

Cue finished 1,383,158 more pairs under Uniform and 1,382,430 under Edge. The discarded partial pairs cost 1,435,707 and 1,699,025 moves, respectively. Equal move counts allow different numbers of complete pairs.

The [work ledger](../../../../measurements/samples.md) (`work.tsv`) separates timings from charges. Search averaged 129.84 microseconds per position including 8.34 for regression. Initial verification took 91.92 to 104.11 microseconds depending on whether the whole interrupted batch was omitted or charged. Python replay of the first scheduler took 19.84. Cue's extra simulations took 15.41 under Uniform and 16.67 under Edge. This is about 8.2% more simulation time on Edge at the same move count. Its prior took 0.28 and 0.16, and the extra decision took about 0.70. The latter clock covers applying the veto and assembling retained actions. It excludes advance calculation of the Tight flag and preparation of the permutation. The stages used different machines. These descriptive timings cannot establish equal latency.

[Physical collection](../../../../measurements/samples.md) (`collection.tsv`) shared observations. It generated all five checks for every proposal, at a cost of 750,918,948 moves. It also generated 34,066 histories and all 145,608 recheck blocks under both simulators. They cost 817,406 and 149,102,592 moves respectively. Independent scoring used 81,712,128 Uniform pairs and 335,419,392 Edge pairs. These 417,131,520 pairs cost 21,997,763,133 moves. Two Uniform audits and 175 Edge audits needed the final look. They never entered online decisions.

The first stage used two local CPU workers on [HW4](../../../../measurements/hardware.md). It took 170 seconds including registration, refitting, generating all five verification batches for every proposal, replaying the scheduler, and freezing the requests. We used x86 Linux, Rust 1.101.0, Zig 0.17.1, and Python 3.15.3. The build targeted x86-64 with glibc 2.31 and stripped symbols. All four lists used one pinned CPU each on [HW11](../../../../measurements/hardware.md) with glibc 2.39. Only synthetic job numbers, a stripped executable, and checksums went to that host.

All four task lists and the stripped worker matched the frozen hashes. The lists included 4,505, 4,522, 4,645, and 4,529 original switches. Both lists from each panel ran concurrently with the other panel. The four workers took about 526, 438, 438, and 492 seconds respectively. The remote command including checks and packaging took 527.76 seconds. There were no retries. We checked both the returned archive digest and its four payload digests before releasing the machine.

## Independent Checks

An independent board implementation replayed all 393,216 original draws and all 14,202,880 initial verification pairs. It matched 277,400 batches on all nine paired outcome counts and 750,918,948 moves. Repeating the search worker on 384 sampled positions reproduced all fields except clocks. Separate integer accumulation reproduced the 272 entries of the training system exactly. Rational elimination changed the fitted coefficients by at most 2.1 × 10⁻¹⁶.

The same independent board implementation replayed all 34,066 histories and 145,608 recheck blocks. For every accepted proposal and both continuation rules it checked the first 1,024 audit pairs. It also checked all subsequent looks for every 509th proposal starting at zero in each task list. All 37,711,872 audited pairs in this check agreed on moves and the nine outcome counts.

An independent reader calculated evidence with sums of logarithms and enumerated every possible completion of unresolved labels in each pool. It regenerated all four task digests, checked the five tests and 36 upper limits with SciPy 1.18.1, and matched all seven aggregate tables including 37 case rows. A separate copy of all ten records passed the complete offline replay.

## Reproduction

Start at the repository root in a checkout path without spaces with Clippy installed and the locked Cargo dependencies cached. The [worker](slice.rs) uses the existing regression and search implementation. A fresh run works offline with the public rank table and ordinary Python.

```sh
d=crates/bench/compare/compute/width/veto
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/veto.XXXXXXXX")
python3 -BS "$d/test_veto.py"
python3 -BS "$d/build.py" --work "$w/build" --check
python3 -BS "$d/build.py" --work "$w/build"
python3 -BS "$d/review.py" --collect "$w/build" --workers 2 \
  --records "$w/records" --out "$w/results"
```

Add `--seeds "$d/seeds.json"` to the last command for the same positions. Timings and executable digests may vary. The [registration](../../../../measurements/samples.md) (`registration.json`) binds [sources](source.sha256), protocol, model, binary, and two seed commitments. The [second lock](../../../../measurements/samples.md) (`frozen.json`) binds the first decisions and four task lists before the independent audits. The commitments were local. No outside custodian held the seeds.

For a two machine run, add `--portable` to the build with Zig installed. Replace `--out "$w/results"` with `--export "$w/veto.tar.gz"`. This writes only a stripped worker, four lists of synthetic requests, and a checksum file. On the second machine, extract the bundle in an empty directory and run the following commands. Each input and output is independent.

```sh
sha256sum -c SHA256SUMS
for i in a0 a1 b0 b1
do
  ./veto < "$i.in" | gzip -n -2 > "$i.gz"
done
sha256sum a0.gz a1.gz b0.gz b1.gz > results.sha256
```

Return just the four compressed files and `results.sha256` in a fresh directory named `"$w/returned"` on the first machine. Finish with the following command.

```sh
python3 -BS "$d/review.py" --records "$w/records" \
  --receive "$w/returned" --out "$w/results"
```

To check the historical results, use the matching source snapshot and point `r` to the directory containing the ten restored [records](records.sha256). The [reader](review.py) checks both locks, replays board legality, reconstructs the original scheduling and all vetoes, and compares every aggregate with the stored clocks.

```sh
d=crates/bench/compare/compute/width/veto
python3 -BS "$d/review.py" --records "$r"
```
