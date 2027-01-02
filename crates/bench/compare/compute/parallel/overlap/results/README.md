# Four Rollouts for a Delayed Decision

**Stop the proposed expensive predictor study.** With the same four trajectories, full conditioning on action counts could not clear the required gain of 0.005 over either of two simple covariance rules in this development screen. Where the simulator could generate outcomes directly from the difference of its two laws, most of the observed improvement came from that change in sampling. The study kept the existing search default. The independent main study did not run.

## What Was Tested

A controller chooses between two paid actions and follows a fixed 24-step correction routine. The [protocol](../protocol.md) specifies the available information, the penalties, the continuous model and the exact finite grid used here. All estimates use four terminal responses except Cheap, which considers the action prices alone. Each contrast uses the same common shift for the two actions. The independent scorer integrates the consequences of each selected action. The primary score is expected net return per decision. Higher is better.

The collection used 256 development blocks. Each had eight independent packets, one for each direction, tilt, and gate location. Each packet crossed two impulse scales, two forecasts, three forecast errors, and five prices. These 60 evaluations share inputs. There were 2,048 independent packets and 122,880 choices per method. Uncertainty here concerns random draws within this grid. There is no independent estimate of performance on new tasks, learned dynamics, or real neural predictors.

## Frozen Decision and Additional Evidence

**Passive access.** With independent labeled trajectories, I.All averages over the possible assignments of the four records to the two actions. I.T uses a centered covariance with a known second moment. I.U uses a moment from the same batch. For each comparator the screen bounded expected absolute true margin times the indicator of a different choice. Even if every different choice favored I.All, its expected gain could be no larger. The one-sided limits have simultaneous coverage of at least 95% across the 160 declared comparisons under the random stream assumption. They use the packet bounds and binary relative entropy calculation in the protocol.

| Control | Mean Net Gain | Different Choices | Weighted Disagreement | Upper Limit |
|---|---:|---:|---:|---:|
| I.Direct | 0.026325 | 23.3984% | 0.038210 | 0.047637961526 |
| I.Pair | 0.002325 | 8.2520% | 0.009725 | 0.015218538398 |
| I.T | −0.000363 | 1.0400% | 0.001301 | 0.003919483976 |
| I.U | −0.000481 | 1.0059% | 0.001304 | 0.003924196266 |

Either I.T or I.U sufficed to stop the passive proposal. Against I.T the full rule improved 594 choices and worsened 684. The worst regression was 0.522301. Against I.U it improved 510 and worsened 726 with the same worst regression. Small signed differences do not establish that either covariance method has higher expected return. The screen only rules out a sufficiently large gain for I.All.

**Active access.** The [frozen interval calculation](../boxes.md) already bounded expected gains over Mirror by 0.002176 for I.All and G.All and by 0.000504 for S.All and SG.All. The stratified design can also recover the full assignment calculation with at most two pair updates outside the two median bins. The protocol bounds the benefit of full enumeration over that cheaper control by 0.000027. These active results were retained for description. G.All also triggered development limits against G.T and G.U.

**After the source and key commitments.** An [additional deterministic bound](passive.md) was derived before collection. It limits the expected positive part of the paired I.All gain over I.T to 0.003986. An independent ordered-slot enumeration with a stepwise simulator reproduced all 20 favorable mass bounds. This calculation allows ties to favor either rule and discards losses. The development limit above bounds two-sided disagreement instead. The added calculation did not select the grid, alter the protocol, or determine the stopping decision.

## Observed Effects and Failures

| Rule | Net Return | Regret | Best Action Hit | Severe Error | Gate Probability |
|---|---:|---:|---:|---:|---:|
| Cheap | −0.394491 | 0.033575 | 0.700000 | 0.125000 | 0.031250 |
| I.Direct | −0.406673 | 0.045758 | 0.699707 | 0.145020 | 0.034370 |
| I.All | −0.380348 | 0.019433 | 0.806934 | 0.060352 | 0.035414 |
| I.T | −0.379985 | 0.019070 | 0.807666 | 0.059082 | 0.035399 |
| I.U | −0.379867 | 0.018952 | 0.808691 | 0.058447 | 0.035414 |
| I.Row | −0.378203 | 0.017288 | 0.821680 | 0.051611 | 0.034796 |
| C.Direct | −0.384591 | 0.023676 | 0.792773 | 0.072754 | 0.036019 |
| RI.Residual | −0.371514 | 0.010599 | 0.866064 | 0.024609 | 0.035493 |
| RS.Residual | −0.369024 | 0.008109 | 0.878174 | 0.016748 | 0.035909 |
| Mirror.Residual | −0.368721 | 0.007806 | 0.881006 | 0.015576 | 0.035963 |

The following observations are descriptive. The experiment gave no positive selection rule for the controls.

- **Changing the generator.** RI samples the normalized positive and negative parts of the difference of the two action laws. It gained 0.035159 over I.Direct. Stratifying those residual ranks in RS added 0.002490. Moving from RS to complementary paired ranks and shared pair shocks in Mirror added 0.000304. Sharing ordinary residual ranks and shocks without strata in RC lost 0.000674 against RI. The calibrated gap requires the total variation distance, exact residual sampling and a common continuation law given displacement. It gives no absolute action value. These capabilities are substantive assumptions even at the same number of terminal calls.
- **Failures.** Mirror improved 30,732 choices against I.Direct and worsened 8,454. Its worst regression was 0.437340. Under zero price with the edge gate, Mirror had regret 0.035919 at both impulse scales. I.T had 0.021039 without impulses and 0.021527 with them. For the central gate at zero price, every Mirror decision was correct as predicted. Mirror had mean regret 0.007806 over the grid. The exact value from [integrating the two strata](../mirror.py) is 0.007487.
- **Sensitivity.** I.Mid used the public forecast less half a unit as its fixed center. Its regret was 0.01467 with accurate forecasts and 0.02245 with nonzero forecast errors. I.All was invariant to these common shifts, with regret 0.01943. The theoretical mean squared error of I.Mid fell below the empirical I.All error in all 16 settings at zero error, none at −1/2 and five at +1/2. The impulse was modest. There is no strong-noise comparison.
- **Risk.** A severe error loses at least 1/8. On the 24 cells near a value tie, Mirror hit the best action only 24.8% of the time with mean regret 0.000080. On the 48 cells near the severe threshold, its severe error rate was zero. Gate cost enters return. The separate avoidable risk counts only additional gate exposure relative to the net optimum. Mirror increased raw gate probability by 0.001593 against I.Direct while reducing avoidable risk by 0.000047. Neither statistic guarantees safety.

## Tables

- [Methods](../../../../../measurements/samples.md) (`methods.tsv`) gives all 41 rules and logical costs per decision. The active flag means the method requires control of generation. Gate and impulse columns are integrated probabilities under the selected action. Within-cell score variance uses the number of blocks as divisor. The stored gap ceiling preserves every price decision.
- [Comparisons](../../../../../measurements/samples.md) (`comparisons.tsv`) contains the 12 passive and 148 active rows, with 12 intentional repeats. It also gives six candidate pairs and 40 comparisons with I.Direct. Blank limits mark descriptive pairs. Differences are candidate minus comparator. Only the development ceilings, printed upward, determine the sampled stopping decision.
- [Slices](../../../../../measurements/samples.md) (`slices.tsv`) gives regret, hit rate, and severe error rate by input. Each cell has 256 repetitions. Price is in eighths. Gate 1 is the edge gate. The error labels use twice the forecast error. Near and border mark distances at most 1/1024 from a tie and the severe threshold respectively.
- [Centers](../../../../../measurements/samples.md) (`centers.tsv`) gives the signed error intervals where the theoretical I.Mid error is below the empirical I.All error. These endpoints are descriptive. Other than limits and interval endpoints, table statistics show nine decimal places, or seven for slices.
- [Timing](../../../../../measurements/samples.md) (`timing.tsv`) sums elapsed intervals across the four workers per design. Work overlaps between workers. Each interval includes all the rules sharing that design and the common inputs. The clock cannot isolate one rule's latency.

## Collection and Verification Costs

Four AArch64 logical CPUs ran the collection on Linux with glibc 2.43 and Python 3.14.4. The processor model and other tenants were not recorded. A local x86-64 build used Rust 1.101.0, target `aarch64-unknown-linux-gnu` and the flags below plus `-C linker-flavor=gcc` and a wrapper invoking Zig 0.17.1 as `zig cc -target aarch64-linux-gnu.2.31`. The [development commitments](../development.sha256) bind the original binary, input key, and [source manifest](../source.sha256). The receipt fingerprint was recorded after collection.

The run generated 98,304 paths and 2,359,296 control steps. Each of four workers consumed 64 consecutive blocks from the same stream. The collector joined the shards in block order and checked their lengths and clocks. Collection took 33.195 ms inside the runner. The enclosing process measured 115.459 ms elapsed, 197.278 ms CPU time and 37,964 KiB peak resident memory. Elapsed generation and reduction summed over workers were 29.908 ms and 56.836 ms. The original offline report took 11.582 s including 5.400 s in the independent oracle. This verification added no draws. No GPU or learned inference was timed. Startup, contention, shared work and the short duration preclude a performance claim.

## Reproduce

Run from the repository root with Python 3.11 or later. The report was checked with Python 3.11.18. The [public reveal](../../../../../measurements/samples.md) (`reveal.txt`) is the hexadecimal encoding of the committed 32-byte development input. It has no use as an access credential. Use a fresh workspace.

```sh
set -eu
study=crates/bench/compare/compute/parallel/overlap
mkdir -p archives/lab
work=$(mktemp -d archives/lab/overlap.XXXXXXXX)
python3 -BS -m unittest discover -s "$study/results" -p test_report.py
```

### Check the Original Archive

Set `records` to the directory containing `run.json`, `scores.bin` and the four timing files. The [report program](report.py) uses the original [development reviewer](../review.py) to verify the receipt, regenerate the input, check all 983,040 stored scores and recompute the protocol decision. The receipt SHA-256 is `aa81eaf41763bc67f06dc41d4a812724c838ada216927425f8e95a9fc8dfd426`. The program requires a separate output directory and refuses to overwrite tables.

```sh
python3 -BS "$study/results/report.py" --records "$records" --output "$work/tables"
for table in methods comparisons slices centers timing
do
    cmp "$work/tables/$table.tsv" "$study/results/$table.tsv"
done
```

### Recompute from Source

Use Rust 1.91 or later. The optional replay argument checks the new binary and receipt while still requiring identical deterministic input and score hashes. Timing varies on a fresh collection. One worker suffices for reproduction.

```sh
python3 -BS - "$study/results/reveal.txt" "$work/key.bin" <<'PY'
from pathlib import Path
import sys
Path(sys.argv[2]).write_bytes(bytes.fromhex(Path(sys.argv[1]).read_text("ascii")))
PY
key_digest=$(awk '$2 == "key.bin" {print $1}' "$study/development.sha256")
python3 -BS "$study/inputs.py" dev "$work/key.bin" "$key_digest" > "$work/words.bin"
input_digest=$(sha256sum "$work/words.bin" | cut -d ' ' -f1)
rustc --edition 2021 -D warnings -C codegen-units=1 -C overflow-checks=yes -O "$study/main.rs" -o "$work/overlap"
python3 -BS "$study/collect.py" dev "$work/words.bin" "$input_digest" "$work/overlap" "$work/run" --jobs 1
python3 -BS "$study/results/report.py" --records "$work/run" --replay-executable "$work/overlap" --output "$work/fresh"
for table in methods comparisons slices centers
do
    cmp "$work/fresh/$table.tsv" "$study/results/$table.tsv"
done
```
