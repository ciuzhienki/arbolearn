# The Most Visited Actions Can Still Include a Costly Move

**The full recommendation kept more of the short policy's gains than choosing the highest Q among visit leaders.** On Lake it kept about two thirds. On Cliff it kept less than one fifth. At 128 visits even the best of these three rules by mean return fell short of centered eight-visit play on all four grid panels.

## How Much Improvement Survived?

This [retrospective comparison](leaders-protocol.md) reuses all 1536 fits of the [chance experiment](README.md). On each completed tree, **Q** maximizes Q over visited actions. **Leaders** uses the same ranking among actions tied for the most visits. **Play** compares those leaders using the actual search score, including the prior and transformed Q.

Each row shows mean return from reset at 128 visits before and after centering. Losses count centered policies scoring below **centered eight-visit Play** by more than 1e−9 among all 256 fits. Every row uses the same short baseline within its panel.

On each fit where centering improved eight-visit Play, we credit the long policy up to that short gain. **Retained** compares centered long play to original short Play. **Matched** instead compares the two long policies in the same row. Each percentage divides total credit by the sum of positive short gains. The [formulas](leaders-protocol.md#share-one-measure-of-the-opportunity) cap each credit separately before averaging.

| Panel | Rule | Original | Centered | Losses | Retained | Matched |
|---|---|---:|---:|---:|---:|---:|
| Lake 9400 | Q | 0.04652 | 0.04731 | 140 | 54.6% | 12.7% |
| Lake 9400 | Leaders | 0.04826 | 0.04820 | 127 | 56.6% | 6.8% |
| Lake 9400 | Play | 0.05028 | 0.04962 | 97 | 66.0% | 5.4% |
| Lake 9401 | Q | 0.04802 | 0.04844 | 134 | 56.8% | 11.2% |
| Lake 9401 | Leaders | 0.04944 | 0.04940 | 119 | 60.0% | 6.3% |
| Lake 9401 | Play | 0.05093 | 0.05110 | 83 | 69.5% | 8.0% |
| Cliff 9400 | Q | −10.60835 | −10.58070 | 256 | 0.2% | 15.0% |
| Cliff 9400 | Leaders | −10.62319 | −10.60340 | 254 | 2.1% | 16.1% |
| Cliff 9400 | Play | −9.96854 | −9.96908 | 240 | 13.7% | 12.0% |
| Cliff 9401 | Q | −10.46283 | −10.46207 | 255 | 0.4% | 20.1% |
| Cliff 9401 | Leaders | −10.45376 | −10.45334 | 253 | 4.4% | 18.1% |
| Cliff 9401 | Play | −9.96788 | −9.96831 | 240 | 18.3% | 10.8% |

On **Lake 9401247**, Play improved from 0.04837 to 0.06383 with centering at eight visits. Both versions reached 0.06383 at 128. Play retained the whole gain but matched none of it. Conversely, beating a weak long control can earn matched credit even if both long scores trail the short baseline.

## Which Part of the Ranking Helped?

At 128 visits on the centered grids, restricting Q to visit leaders changed 2077 of 24,576 state decisions. Every change removed the original Q winner. None came solely from a shift in the numerical tie band. Using the search score among the leaders changed 1538 further decisions. The table gives mean changes in centered return with paired standard errors.

| Panel | Leaders − Q | Play − Leaders | Fits Improved / Harmed by Play vs Leaders |
|---|---:|---:|---:|
| Lake 9400 | +0.000896 ± 0.000287 | +0.001414 ± 0.000282 | 51 / 14 |
| Lake 9401 | +0.000958 ± 0.000299 | +0.001699 ± 0.000359 | 53 / 17 |
| Cliff 9400 | −0.022702 ± 0.054958 | +0.634327 ± 0.519229 | 226 / 13 |
| Cliff 9401 | +0.008737 ± 0.000934 | +0.485030 ± 0.474941 | 235 / 7 |

On **Cliff 9400033**, both up and left at the start tied for most visits. Leaders chose up and scored −141.99. Play chose left and scored −9.97. These are complete policies, so the difference includes later decisions. This fit alone contributed 0.516 of the 0.634 mean improvement over Leaders. The score comparison also hurt some fits, including a loss of 0.00746 on Cliff 9401096. These panels give no basis for replacing the production rule with either simpler ranking.

The [replay](leaders-protocol.md#reproduce) matched all 3072 original records and required no extra tree visits per readout. Centering preserved all Leaders decisions on the 512 Contracts controls. Their short gain is zero, so both percentages are undefined. The [fit index](../../../../crates/bench/measurements/index.md#budget-chance-cross) adds four Leaders scores to the original [cases](../../../../crates/bench/measurements/index.md#budget-chance-cross) by task, panel, and seed. The [summaries](../../../../crates/bench/measurements/samples.md) (`leaders-summary.csv`) include gains, downsides, worst seeds, and paired differences. The [decision counts](../../../../crates/bench/measurements/samples.md) (`leaders-work.csv`) include unreachable states.
