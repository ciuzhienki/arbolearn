# Choosing an Average With Fresh Training Observations

**Stop at the development screen.** Using subsequent training batches to choose between these two parameter averages gained 0.000069 over the tuned fixed average F. The [protocol](protocol.md) required more than 0.0005. Only [seven of nine requirements](../../../../measurements/samples.md) (`decision.tsv`) passed. Keep the fixed readout in place of this selector. There was no blind run.

## Returns at Unseen Starts

Each value below is the paired difference in expected discounted return between the fresh selector A and the indicated reference. S is stable. J changes all contexts together. L changes each separately. The main comparison weights S and J equally. The [return matrix](../../../../measurements/samples.md) (`matrix.tsv`) gives the levels, declines, severe losses, worst differences, and zero-based seed indices for each task, regime, budget, and set of starts. The [aggregate table](../../../../measurements/samples.md) (`overall.tsv`) includes both tasks separately.

| Reference | Balanced S and J | Paired Standard Error | S | J | L |
| --- | ---: | ---: | ---: | ---: | ---: |
| F, tuned fixed average | +0.000069 | 0.000099 | +0.000072 | +0.000067 | −0.000027 |
| B, complementary average | +0.000692 | 0.000493 | −0.000579 | +0.001964 | +0.001131 |
| Tuned single checkpoint | +0.010663 | 0.001304 | +0.011404 | +0.009923 | +0.010821 |
| Final checkpoint | +0.008978 | 0.000587 | +0.008578 | +0.009379 | +0.009865 |
| Uniform average | +0.003141 | 0.000508 | −0.001238 | +0.007520 | +0.006654 |
| H, older batches | +0.000050 | 0.000098 | +0.000110 | −0.000010 | +0.000131 |
| X, exchanged choices | −0.000129 | 0.000153 | +0.000098 | −0.000355 | +0.000326 |
| P, tuned empirical table | −0.000539 | 0.000550 | −0.001243 | +0.000165 | −0.000201 |
| Full empirical table | +0.002549 | 0.000631 | −0.005853 | +0.010951 | +0.010130 |

The difference from older batches H was +0.000050 with a standard error of 0.000098. The difference from exchanged choices X was −0.000129 with a standard error of 0.000153. These results establish neither a benefit from fresh evidence nor harm from matching choices to the same fit.

These estimates average the 24 interpolation starts equally. The two tasks each have 32 independent screening seeds. Each seed shares initialization and transition draws across regimes and uses the same trajectory at 336 and 672 updates. Evaluate differences within a seed, average over relevant budgets and regimes, then average disjoint adjacent pairs for X and every other comparison. Each task supplies 16 clusters. The standard error of the two-task mean combines their estimated variances as independent strata with equal weights. These are descriptive scales for this small screen. Some cell estimates depend on few switches. At 336 updates there were none in Reserve under J and only one in Dispatch under L. A zero standard error against F in the first cell reflects identical decisions. There are no significance or safety claims.

All loss counts in this paragraph and the safety check in `decision.tsv` concern unseen starts. The 256 dependent S and J outcomes include 16 declines against F. The worst was −0.009170 in Dispatch at 336 updates under J, index 25. L had eight declines in 128 outcomes, with a minimum of −0.009678 in Reserve at 336 updates, index 14. No decline against F reached 0.025 across all 384 outcomes, including L. Against P, Reserve under L at 336 updates lost 0.032837 at index 11. This was the only severe loss against P. A also lost at least 0.025 three times to the tuned single checkpoint and once to the final checkpoint.

At the observed starts, evaluated separately, A had no severe loss against F. It had one against P and one against the tuned single checkpoint.

## What the Comparison Measures

[Development](../../../../measurements/samples.md) (`selected.tsv`) used 32 separate seeds per task and only the 30 observed starts under S and J. The choices used exact development returns and were fixed before collecting the screen. At 336 updates both tasks selected an exponential moving average with coefficient 0.5. At 672 updates Dispatch selected all nine checkpoints equally and Reserve the last seven. B always used the last five. Maximizing positive paired gains favored a challenger with lower average return than F in every development cell. P selected four recent blocks at 336 and eight at 672 out of twelve. The same table using all observations offered a weaker comparison after changes.

The selection rule for B ignores the cost of choosing it incorrectly. For example, a candidate that gains 0.02 half the time and loses 0.02 otherwise scores 0.01 despite breaking even on average. It would beat one that always gains 0.005. The screen tests this particular way to choose a challenger.

A freezes both proxy policies before the last block. The proxy averages Q values already computed by training, using the first eight checkpoint weights normalized to sum to one. A final window of five thus contributes four checkpoints. A compares the two policies on the same subsequent 28 or 56 complete batches. It chooses B only if the paired mean gain exceeds one estimated standard error plus 1e−10. This is a heuristic. H uses the preceding block with exactly the same policies and threshold. Those observations helped form the proxies and can predate a change at the shorter budget. The difference between A and H also includes recency and exposure to the change. X keeps the switching frequency fixed within each cell by exchanging A's decisions across adjacent seeds while retaining each fit's own models.

Every action needs an observation at every training start in every batch. Both the action coverage and the simple forward transitions matter. The fresh observations give an unbiased comparison for the **frozen proxy policies at the training starts** under the sampling assumptions. That guarantee ends before deployment. The chosen parameter average includes the last checkpoint, which depends on the comparison observations. Further transfer to the unseen starts requires extra assumptions about variation between observed contexts.

## Where the Advantage Disappeared

The denominator for the balanced mean is 256 dependent outcomes from 32 seeds per task, two tasks, two budgets, and two regimes. Staying with F contributes zero. A chose B on 34 outcomes. At unseen starts the 16 gains, 16 declines, and two ties averaged +0.000523 per switch, or +0.000069 per outcome. A missed 101 other gains above 1e−10. Their median was 0.003094 and 93 were at least 0.0005. Choosing B only on the 117 gains would yield 0.004587 per switch, or 0.002097 per outcome. This is the maximum over F for this pair on the sampled starts. Always using B lost 0.000623 per outcome.

In 222 of those 256 outcomes A retained F, ruling out any loss against F by construction. The zero severe losses therefore provide little information about rare failures when the selector actually switches.

The [diagnostics](../../../../measurements/samples.md) (`diagnostic.tsv`) follow the same switching decisions through four offline evaluations. Each mean gain includes a zero for every decision to stay with F. The order changes count strict sign reversals in the exact B minus F difference across all 256 outcomes, allowing 1e−10 for ties.

| Compared Policies | Mean Gain Over F at That Stage | Reversals from Previous Stage |
| --- | ---: | ---: |
| Averaged Q values at observed starts | +0.000199 | N/A |
| Averaged parameters at the same prefix and starts | +0.000207 | 19 |
| Averaged parameters with the last checkpoint at observed starts | +0.000122 | 77 |
| Same final models at unseen starts | +0.000069 | 82 |

Among the 15,360 action comparisons for both candidates at observed starts, 168 changed between the two prefix constructions and 1,899 after adding the last checkpoint. Reversals can overlap. The records contain no evaluation of the prefix models at the unseen starts, so they cannot establish the benefit of dropping the final checkpoint.

A post hoc check replaces the noisy choice with the sign of the exact proxy return difference at the observed starts. The deployed models still include the last checkpoint. At unseen starts the resulting gain is 0.000865 per outcome or 0.002408 per switch, with 29 declines in 92 switches. Knowing the final models' exact difference at observed starts gives 0.001162 per outcome or 0.002586 per switch, with 38 declines in 115 switches. Both per-outcome means include all 256 outcomes. Neither source of exact information is available online. More precise scoring alone could still leave substantial transfer risk.

The exact proxy gain exceeds the 0.0005 target. This leaves open whether more informative observations could make fresh comparisons worthwhile. The failed screen applies to the sampled score, the one standard error threshold, and the chosen F and B.

## Computation and Checks

One worker on a shared x86-64 Linux machine with [HW4](../../../../measurements/hardware.md), Rust 1.101.0, and Python 3.15.3 completed the study in 25.52 seconds. Preparation took 2.36 seconds. Collecting 128 development fits took 5.09 seconds, with 0.39 seconds for verification and tuning. Collecting 192 screening fits took 6.88 seconds, with 10.71 seconds for verification.

[Component times](../../../../measurements/samples.md) (`costs.tsv`) are aggregate seconds inside the worker. Count `train` only at 672 updates because it includes the shorter budget, and omit `proxy` because training includes it. Count sample generation once per trajectory and the other columns at both budgets. These components total 3.190 seconds for development and 4.397 for screening. The collection clocks include another 1.902 and 2.484 seconds respectively. That remainder includes process startup, communication, compression, hashing, and steps without individual clocks. Their individual costs were not measured.

The screening clocks include 0.120 seconds for H and 0.013 for A. Both evaluate the same number of rows. H copies full batches into a growing buffer and revisits them later, while A computes a difference immediately and stores only that scalar. These clocks combine storage and scoring in a fixed execution order. Load and timing overhead limit comparisons.

All 320 fits together consumed 19,353,600 training observations, 6,451,200 online predictions, and 160,000 target predictions including cache initialization. The experiment paid for all nine checkpoint policies, seven averaged policies, and five table windows at both budgets. Including the two prefix parameter policies on the screen, evaluation cost 477,696 additional neural predictions. This includes 122,880 development predictions. The table fits aggregate rewards and successor counts, then perform 90 action backups per window and interpolate Q values for the 24 unseen starts on the screen.

A deployed selector requires no extra validation draws or neural predictions during training. It adds two 30-row policy evaluations per comparison batch, or 1,680 and 3,360 row backups at the two budgets. H does the same work on older observations. F skips these backups. Each neural method deploys one model and uses one forward pass per decision. A table can dispense with neural training and serve one lookup or interpolation. Its timing in this experiment covers all five candidates.

Two streams of 227 parameters and 90 training predictions each use 5,072 bytes of double precision values, before metadata. F alone needs 1,816 bytes for one parameter average. A also stores 60 action bytes and retains 28 or 56 differences for review. H buffers up to 56 batches, or 120,960 bytes of sample payload on this build. These sizes exclude allocation overhead and additional models and arrays kept for offline comparisons.

The reviewer replays all 32,256 old and fresh paired differences and checks every recorded return by forward and backward evaluation. A second run from the minimal sources with Python 3.11.18 reproduced the decisions and deterministic payloads. A separate check recomputed all development choices before reading screening data. An instrumented replay also matched all payloads. Every successor was at the next stage of the same context, so its row index exceeded the current one. Synthetic terminal rewards checked both one and two applications of the 0.95 discount. All 23,040 proxy action rows had finite scores, with maximum absolute value 1.751 rounded up. Casting scores to single precision changed no proxy action. The [accumulator](../average.rs) rejects inputs outside the finite single precision range. All seven fixed rules also produced finite proxy scores for all 256 sign patterns of eight inputs at the single precision limit.

## Reproduce

Use Python 3.11 or newer and Rust 1.95 or newer. Run ordinary checks from the repository root without archived measurements.

```sh
study=crates/bench/compare/compute/history/challenge
(cd "$study/.." && sha256sum --quiet -c challenge/source.sha256)
python3 -BS "$study/test_challenge.py"
python3 -BS "$study/pilot.py" --test
```

For full review set `records` to the directory containing the [four required files](records.sha256). Missing, additional, or altered files fail verification. For the post hoc check, the two signs come from the proxy gain and the final gain at observed starts respectively. Each row gives the mean over 256 outcomes, the mean per switch, the switch count, and the decline count.

```sh
python3 -BS "$study/review.py" --records "$records"
python3 -BS - "$study" "$records" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import pilot as p

folder = Path(sys.argv[2])
roots = p.roots()
dev, _ = p.decode(folder, "development", roots["development"], {})
selected, _ = p.tune(dev)
data, _ = p.decode(folder, "screen", roots["screen"], selected)
for use_proxy in (True, False):
    gains = []
    for (task, t, mode, _), (anchor, inside, _, diag) in data.items():
        if mode in ("S", "J"):
            f, b = p.pair(selected, task, t)
            difference = diag[0] if use_proxy else anchor[b] - anchor[f]
            if difference > p.EPS:
                gains.append(inside[b] - inside[f])
    print(sum(gains) / 256, sum(gains) / len(gains), len(gains), sum(x < -p.EPS for x in gains))
PY
```

To retrain both panels directly from source, use an empty directory. Clocks and compression can differ. The [payload checks](payload.sha256) cover the worker requests, actions, scores, and choices.

```sh
mkdir -p archives/lab
fresh=$(mktemp -d "$PWD/archives/lab/challenge.XXXXXXXX")
python3 -BS "$study/run.py" --records "$fresh"
python3 -BS "$study/review.py" --records "$fresh" --retrained
```
