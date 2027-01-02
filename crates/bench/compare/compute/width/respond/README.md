# Does a Warning Improve a Search Decision?

**Stop at development.** Waiting for the [earlier alarm](../alarm/README.md) cost 0.00209 expected payoff per game against directly predicting the opponent's rule from the same history. The paired standard error was 0.00063. Both approaches spent the same model calls and simulation plies. Across the whole probe, including stress scenarios, observation, prediction, and simulation together took an estimated 648 milliseconds for Alarm and 622 for Direct. They chose different moves in 167 of 1,792 main games.

Alarm gained 0.00626 over a simple border cue and 0.00701 over a tuned fixed forecast. The selected fixed forecast trailed two alternatives on the probe. Alarm gained 0.00607 over Uniform and 0.00589 over Prior. The comparison with Direct isolates the effect of falling back to Uniform whenever this detector stays silent. We stopped at the [screen](../../../../measurements/samples.md) (`screen.tsv`), with nine of ten original checks and eight of eighteen additional [planning checks](../../../../measurements/samples.md) (`limits.tsv`) passing. There was no confirmatory run, post hoc selection, or change to search defaults.

## One Move from Public History

Play Othello from the standard position. Draw the opponent's seat and a hidden delay from zero to eight. Our player chooses uniformly except at one root. The opponent starts uniformly and changes after the assigned number of turns with at least two options. Forced moves count toward the opening. Make a single decision after the opponent's twentieth turn, at ply 39 or 40 of the history. After that decision, our player again chooses uniformly.

The main population gives uniform opponents weight one half. Six other rules each receive one twelfth. They prefer the border, prefer the interior, favor nearby friendly stones over enemy stones, play near the last placement, take the most discs, or use the neighbors rule half the time. The [protocol](protocol.md) specifies ties and probabilities. The online predictors see only the public trajectory, player identities, and derived boards and legal moves. They get no future observations or private random words.

Use the same [search](respond.rs) for every method. Sequential Halving runs for 32 visits with Tracking, Standardized values, uniform priors, zero noise, and the [previous regression](../verify/model.rs). Compare its recommendation with the other visited move of highest value for the player to move. Use the lowest square for ties. A finished game, forced action, solved root, or missing alternative contributes zero difference to every comparison. No games were replaced.

- **Raw** keeps the recommendation. All other methods compare the same two candidates.
- **Uniform** simulates uniform play. **Changed** draws from the six changes equally. **Prior** draws from the main population.
- **Tuned** uses the best of those three fixed forecasts. It chose Changed on a separate selection sample.
- **Cue** borrows the [two choices](../veto/README.md) idea. Predict border play if the first two opponent turns offering both interior and border moves exist and both choose the border. Otherwise use Uniform.
- **Direct** computes the likelihood of the opponent's actual choices under each rule, averaging over all nine change times. Predict from the posterior with the main population prior.
- **Alarm** uses Direct if the original Mix detector crossed 40 at any point in this history. Otherwise use Uniform.
- **Half** uses Direct only if the posterior probability of a change exceeds one half. Otherwise use Uniform.
- **Known** receives the true rule for the future. This privileged diagnostic still has simulation error.

The [predictions](rules.rs) use the probability mass of the observed move, including the small remainder bias from reducing a 64 bit word modulo a legal count. Weak preference averages the two move probabilities before multiplication. Forecast draws use the leading 53 bits of a fresh word. Within a pair we use the same rule and random tape for both moves. Corresponding pairs share their draws across methods. Choose the rival only on a strictly positive total advantage across complete pairs. An unfinished pair consumes its full remaining allowance and supplies no outcome. Long pairs can therefore be underrepresented near the budget limit.

## What the Warning Changed

The [selection](../../../../measurements/samples.md) (`selection.tsv`) used 64 fresh indices per familiar rule. The mean gains over Raw were 0.02107 for Uniform, 0.02334 for Changed, and 0.02133 for Prior. We [locked](../../../../measurements/samples.md) (`lock.json`) the chosen forecast and its tuning records before the probe. The probe used 256 further indices per rule. Each index contributes one weighted mean over the seven main games. Payoff is 1 for a win, 0 for a draw, and −1 for a loss, estimated from 1,024 independent paired continuations per active root under its actual future rule.

The [main gains](../../../../measurements/samples.md) (`quality.tsv`) are weighted by population. Switch counts are actual games out of 1,792. The last two columns give Alarm minus the listed method and the [paired standard error](../../../../measurements/samples.md) (`paired.tsv`) over 256 indices. Tuned and Changed refer to the same measured decisions.

| Method | Switches | Gain over Raw | Alarm Minus Method | Standard Error |
| --- | ---: | ---: | ---: | ---: |
| Raw | 0 | 0 | 0.01966 | 0.00231 |
| Uniform | 552 | 0.01360 | 0.00607 | 0.00088 |
| Changed and Tuned | 587 | 0.01265 | 0.00701 | 0.00163 |
| Prior | 555 | 0.01378 | 0.00589 | 0.00140 |
| Cue | 536 | 0.01340 | 0.00626 | 0.00091 |
| Direct | 571 | 0.02176 | −0.00209 | 0.00063 |
| Alarm | 570 | 0.01966 | 0 | 0 |
| Half | 572 | 0.02195 | −0.00229 | 0.00061 |
| Known | 577 | 0.02180 | −0.00214 | 0.00060 |

The original screen required Alarm to exceed Direct by 0.001. The observed range of the estimate plus and minus 1.96 paired standard errors was −0.00333 to −0.00086. On games where they disagreed, their weighted difference averaged −0.03634 with a descriptive range of −0.05815 to −0.01452. This conditions on the two choices and uses a ratio of weighted sums. The [paired table](../../../../measurements/samples.md) (`paired.tsv`) counts positive, tied, and negative **index averages** separately from the number of individual disagreements.

All 167 disagreements with Direct occurred on histories without a warning. Once a warning appeared, the forecasts and simulated outcomes were identical by construction. Two rules explain much of the difference. Among opponents taking the most discs, Alarm fired in only 17 of 256 games. It differed from Direct on 75 moves and lost 0.01934 per game. Under the weaker neighbors preference, Alarm fired 58 times, differed on 46 moves, and lost 0.00699 per game. In contrast, it fired on all 256 Near histories and matched Direct throughout.

Under uniform play, three of 256 histories produced a false warning. Alarm and Uniform still chose identical actions. The [observation counts](../../../../measurements/samples.md) (`observation.tsv`) keep all early stops. Of the 1,792 main games, five ended before the decision and fourteen offered fewer than two legal placements. There were no solved roots or missing rivals among the remaining games. Every opening had more opportunities than its assigned delay. No recorded warning preceded or coincided with the assigned change time.

The two predictors share a correctly specified main family up to tiny rounding and modulo differences. Under exact posterior averaging and unlimited simulation, choosing the better candidate by conditional expectation already maximizes the expected payoff in that model. The pilot could reveal finite simulation effects or differences under mismatch. It cannot establish a general penalty for detecting changes. Half also used a threshold and had the largest sampled main gain. A descriptive recount after the screen found that Half and Direct chose differently in only seven main games. Half gained 0.00020 over Direct with paired standard error 0.00014. That comparison cannot establish which method is better. The decision to stop applies to this warning rule with its uniform fallback.

## Severe Declines and Changes at the Decision

A severe point estimate drops by at least 0.25 from Raw. The simultaneous Hoeffding sensitivity radius across up to 2,752 candidate pairs was 0.30116. A drop is certain for this audit if its upper limit is at most −0.25. A straddling range is unresolved. Point estimates can fall in either group. An unchanged action has exactly zero difference.

In the main sample Alarm had seven severe point estimates over 570 switches and Direct had four over 571 switches. Their population weighted severe rates were 0.228% and 0.130% across all games, or 0.733% and 0.418% conditional on switching. Neither method had a certain severe drop on this sample. There were 278 unresolved switches under Alarm and 266 under Direct. Even the worst main drop under Alarm, an estimated 0.46973, had an upper payoff difference of −0.16857. The radius exceeds the severe threshold, so even an estimated difference of zero after switching is unresolved. Unchanged actions are known ties.

Two stress scenarios used 256 additional games each. Diagonal was the only preference outside the model. Reset used Near until this decision, then reverted to uniform play. The prefix cannot reveal that next change. Neither stress case influenced selection.

| Scenario | Method | Gain over Raw | Severe Estimates | Certain | Unresolved |
| --- | --- | ---: | ---: | ---: | ---: |
| Diagonal | Uniform | 0.00421 | 0 | 0 | 63 |
| Diagonal | Alarm | 0.00431 | 0 | 0 | 62 |
| Diagonal | Direct | 0.00317 | 1 | 0 | 65 |
| Reset | Uniform | 0.01398 | 0 | 0 | 47 |
| Reset | Alarm | 0 | 5 | 1 | 59 |
| Reset | Direct | 0 | 5 | 1 | 59 |

In Reset, Alarm, Direct, and Half switched on the same 92 games. Their positive and negative audit differences summed to zero. Alarm lost 0.01398 against Uniform, with paired standard error 0.00515. At [index 21](../../../../measurements/samples.md) (`cases.tsv`), the opponent's behavior changed after opportunity five. Alarm fired at ten. Switching from square 56 to square zero lost 0.80273 under the restored uniform policy.

Before sampling we added Half, paired uncertainty ranges, and absolute stress comparisons to the original development requirements. These [ranges](../../../../measurements/samples.md) (`limits.tsv`) use 1.96 standard errors on each side. Of the ten additional checks that failed, four were unresolved solely because the observations had zero paired variance. They concerned the Uniform gain on uniform games, the two Diagonal severe rate differences against Raw and Uniform, and the Reset severe rate difference against Direct. Three of five Diagonal checks passed. All five Reset checks failed. All ranges are planning diagnostics without joint error control. None of the reported results establishes safety or a match win rate.

## Costs

The regression fit used 131,072 examples and 8,205,813 moves. The tuning stage used 448 histories and 444 active roots. Trying all three fixed forecasts cost 5,403,213 simulated plies, of which 3,602,142 went to the two unselected options. The collector also ran the remaining five simulations on this stage. Its [actual totals](../../../../measurements/samples.md) (`collection.tsv`) across tuning and the probe include 88,463,808 simulated plies plus 128,764,384 independent audit plies. Each active root received an audit even if all methods agreed.

Across the 2,304 probe games each method pays for 90,932 opening plies, 73,024 search visits, and 75,037 model calls. Search can evaluate the root before the first visit. For each of the 2,282 active games, all comparison methods paid exactly 4,096 plies including history. This left 9,256,905 simulation plies per method in total. Inactive games paid for their observed opening only. Raw spent no additional simulation plies. Its comparison with Alarm measures the combined change in resources and decision rule.

The [work table](../../../../measurements/samples.md) (`work.tsv`) gives separate estimates for each method. The collector generated each opening and search once. It separately timed each opponent turn's extra enumeration and copying of the public legal list. History time excludes that preparation. A method using history is charged for the preparation and its own prediction. The collector always computed the posterior. For Alarm, the separate estimate charges posterior time only on histories where it fired. Half pays for the posterior and cutoff check on every history. The eight physical simulations rotated order by index. The following timings are descriptive totals in milliseconds on a shared host.

| Probe Method | Complete Pairs | Discarded Plies | Observation and Prediction | Simulation |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 200,587 | 54,772 | 0 | 472.06 |
| Changed | 199,558 | 50,803 | 0 | 652.05 |
| Prior | 200,104 | 51,483 | 0 | 561.39 |
| Cue | 200,583 | 54,781 | 7.25 | 472.81 |
| Direct | 199,750 | 51,451 | 39.47 | 582.67 |
| Alarm | 200,016 | 52,379 | 114.15 | 534.20 |
| Half | 199,765 | 51,363 | 39.54 | 578.68 |
| Known | 199,726 | 52,935 | 0 | 583.06 |

The shared probe history and search took 11.74 and 127.22 milliseconds. Alarm saved 48.47 milliseconds of simulation relative to Direct but added 74.68 milliseconds of observation and prediction. Together those stages cost 648.35 milliseconds for Alarm, 622.15 for Direct, 618.22 for Half, and 472.06 for Uniform. We made no comparison against extending search by an equivalent duration. The single worker's [collection times](../../../../measurements/samples.md) (`clocks.json`) were 2.44 and 11.58 seconds, including comparisons, audits, and compression. These exclude fitting and independent checks. The CPU was one [HW4](../../../../measurements/hardware.md) running Linux on x86.

## Reproduction

The [registration](../../../../measurements/samples.md) (`registration.json`) records the two public task digests, model, worker, and [sources](source.sha256). Both stages ran once. The [reader](review.py) checked all [seven archived files](records.sha256) from an independent backup. Its [scalar checker](checks.py) reproduced all 2,752 public paths and posteriors. For 86 active roots it also reproduced the first paired game for each of the eight forecasts and the first audit pair. A separate recount using fractions verified selection, paired estimates, severity counts, and planning limits from stored histograms.

To run the pilot again from a clean checkout, use a path without whitespace for both source and build directories. The compiler dependency reader splits paths on whitespace. Use the standard Python library and an offline Cargo cache. We built with Rust 1.101.0 and collected with Python 3.15.3. Backup verification also ran on Python 3.12.12.

```sh
d=crates/bench/compare/compute/width/respond
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/respond.XXXXXXXX")
python3 -BS "$d/test_respond.py"
python3 -BS "$d/compile.py" --work "$work/build" --check
python3 -BS "$d/compile.py" --work "$work/build"
python3 -BS "$d/review.py" --records "$work/records" \
  --collect "$work/build" --out "$work/tables" --workers 1
diff -u "$d/screen.tsv" "$work/tables/screen.tsv"
```

Timing, worker, and compressed file digests can vary. Use `scripts/test/compute respond` to check the historical run with the measurement archive installed. From the measured source tree with the archive restored separately, use `python3 -BS "$d/review.py" --records "$records"`.
