# A Better Backup Can Still Lose to One Step

**Retain the initial prediction in the default search.** Dropping it helped some decisions after a change in dynamics. On 128 development maps, neither alternative cleared the requirement to gain at least 0.001 over both the default and a cheaper one-step lookahead in the same changed condition. We stopped before validation or blind evaluation. This is a screen in one task family.

## Returns on Changed Dynamics

The [protocol](protocol.md) uses a ring with two actions. Freeze a two-step predictor for stride one, then give all methods the same current transition model. In these results the stride doubles. The wet actuator reverses direction one quarter of the time in both regimes. The table gives mean regret of the first action under optimal continuation. Smaller is better. Each row uses the same 128 maps.

| Actuator | Visits | Prior Only | One Step | Live | Zero | Covered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dry | 8 | 0.06745 | 0.00849 | 0.00510 | 0.00413 | 0.00452 |
| Dry | 32 | 0.06745 | 0.00849 | 0.00162 | 0.00105 | 0.00080 |
| Wet | 8 | 0.03351 | 0.00245 | 0.01276 | 0.00620 | 0.00620 |
| Wet | 32 | 0.03351 | 0.00245 | 0.00302 | 0.00180 | 0.00176 |

Live uses the [native backup](../../../../../../docs/design/estimation.md), one vote for the initial prediction. Zero removes that vote as soon as an outgoing edge has a visit. Covered removes it when both edges have visits. All keep the first prediction at a leaf and the policy prior at every decision. The table uses fresh searches with each backup active throughout. On stride one, every tested weight played the same actions as Live. The [full matrix](../../../../measurements/samples.md) (`summary.tsv`) includes hits and results on the original trees. The files call Live `raw`. The [fixed grid](../../../../measurements/samples.md) (`grid.tsv`) ranks the five weights on development data alone. No weight reached independent selection.

The original [screen](../../../../measurements/samples.md) (`screen.tsv`) compared fixed-tree reads to Live. The wet eight-visit gain of 0.00655 justified testing new searches. After seeing the original development reads, we added the requirement to beat Step too. We set the stricter screen before computing fresh trees. The closest result was dry Zero at eight visits. Its gain over Live was 0.000964 with three wins and two losses, including a loss of 0.05859. A cutoff of 0.0009 would have let it through.

The [paired differences](../../../../measurements/samples.md) (`contrasts.tsv`) give positive gains for lower regret. They include normal intervals and exact binomial upper limits using the planned 224-way allocation of error probability. These are descriptive on development data. Sparse differences can make normal intervals misleading. Even with zero observed losses above 0.05, the upper limit is 6.36%, above the 2% criterion for the planned replication. The estimates do not establish equivalence or safety.

## Where the Extra Calls Go

**After examining the results, we found an exact explanation for the wet eight-visit case.** Each action gets four visits. One creates its afterstate with prediction A. Two visits take the success branch. One takes the reversed branch. The single extra expansion from the successful arrival tries its higher-prior action. That action's old afterstate prediction equals the old decision value by construction. Its residual is zero, and the deeper backup has the same value for every weight.

Let E be the exact expectation over the two arrivals, each using the arrival reward plus half its old decision value. This is Step. Conditioning on the covered outcomes now gives E itself. Hence the root action value for w votes is `(w A + 3 E) / (w + 3)`. Covered and Zero both give E. The two extra calls also have predictable effects on the scale. For each action take three differences from the original root estimate, using A and both arrival returns. Add two zeros across the root. The sum of the six squared differences divided by 16 gives the variance estimate used in the [standardized score](../../../../../../src/alloc/_noise.rs).

The [independent calculation](verify.py) checked all 256 wet map and stride pairs at eight visits for all six weights. It recovered every multiplier and action. The maximum Q discrepancy was 2^−53. Zero and Covered reproduced both Step values exactly. Step takes the larger Q. Search still adds the old log prior. In the changed condition it gained on three maps and lost on 15 relative to Step. Five losses exceeded 0.05, with a maximum of 0.08949. The [two-reward example](test_units.py) reproduces a loss above 0.05 with the same mechanism.

This identity requires the observed visit pattern, the matching decision and afterstate predictors, and the old greedy action receiving the first visit. At 32 wet visits with changed dynamics, Zero altered 89 trees and five choices relative to reading Zero from the original trees. The [decomposition](../../../../measurements/samples.md) (`paths.tsv`) first changes the values with the final scale of Live, then replaces that scale. Both earlier routing and value changes can affect the first difference. In the dry 32-visit case, the scale replacement alone reversed one Zero choice and cost 0.000244 in mean return.

## Cost and Reproduction

Direct uses one initial model row. Step needs three rows in dry conditions and seven in wet conditions, charging a separate afterstate and both arrival rows for each wet action. The worker computes this expectation directly from the table. A search uses nine or 33 rows. Step and eight-visit wet search both evaluate four arrivals. Step avoids the two deeper afterstate rows. Every replay keeps the original search cost and adds a pass over its visited edges.

The [collection ledger](../../../../measurements/samples.md) (`costs.tsv`) counts the first native run, a native repeat for parity, and six experimental runs including one vote. These used 8,192 initial rows and 163,840 recurrent rows with 118,975 arrivals. Each run rebuilt its predictor and computed Step separately. Preparation took 638,976 source outcome terms, and Step used 24,576 more. Seven diagnostic reads per tree include the check against `Rule::Visits`. Scoring uses another 56 sweeps on each of 512 target models, or 1,118,208 target outcome terms. No neural training or calibration is involved.

On [HW8](../../../../measurements/hardware.md) CPUs with Rust 1.101.0 and Python 3.12.3, the first native run took 0.190 seconds. The two isolated builds on another host took 55.964 seconds. Native parity and all fresh runs then took 0.770 seconds. These are single serial runs including output compression, with shared-host contention unknown. Upload and retrieval together took about 16 seconds per job. The exploratory scale check before development used a separate 64-map stream on [HW2](../../../../measurements/hardware.md) and did not enter either screen.

The [builder](build.py) checks [core sources](core.sha256), creates a temporary copy, and checks the [three changed files](generated.sha256) for the experimental build. Its second accumulation is for diagnosis. It assumes the small, finite, two-action task and supplies no production API. The original native worker had SHA-256 `51f1b50eaf17b4f17e79ee4b80f6235ea728a91d24fcb30f2b4b6b8f714522fe` for its Rust source. The [revised worker](worker.rs) rejects unknown modes and supports the variant. All 1,024 native records were byte-identical in both runs and the one-vote variant.

From the repository root run the ordinary data-free checks and reproduce the development panel in a new directory.

```sh
d=crates/bench/compare/compute/transfer/units
python3 -BS "$d/test_units.py"
mkdir -p archives/lab
work=$(mktemp -d archives/lab/units.XXXXXXXX)
python3 -BS "$d/build.py" --work "$work/build"
python3 -BS "$d/test_units.py" --worker "$work/build/native/worker"
salt=$(awk '$1=="develop" {print $2}' "$d/seeds.tsv")
python3 -BS "$d/search.py" develop "$salt" "$work/build" "$work/records"
python3 -BS "$d/review.py" --recompressed --records "$work/records"
```

The fresh check accepts new compression bytes and requires byte-identical [decompressed streams](streams.sha256). For the original `compute-units` attachment, restore its `crates/bench/compare/compute/transfer/units/records` directory and run `python3 -BS "$d/review.py" --records "$d/records"`. This also checks [compressed bytes](records.sha256). The reader independently reconstructs backups from each stored tree, verifies every final choice, and scores optimal continuation with integer arithmetic before conversion to floating point. It does not independently regenerate the allocation order under Tracking.

## Relation to Other Planners

[ReZero](https://arxiv.org/abs/2404.16364) reuses values during trajectory reanalysis. [ScaleZero](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4f45d2471a82b3d674f3957ef6170996-Abstract-Conference.html) trains world models across tasks. [State-conditioned action abstraction](https://arxiv.org/abs/2406.00614) learns which action components matter. Here the same site and local action labels are available within each pair. The experiment isolates reuse of a stale value given that correspondence.

The [mctx implementation](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/qtransforms.py) floors the range when normalizing completed values. Arbolearn's default instead floors an estimate of noise. Both introduce an absolute scale. The small native test changes units by powers of two. Its action changes at 2^−40 and returns after dividing by the known return bound. That last conversion is an arithmetic identity in this example and needs an available bound. It does not establish automatic calibration across tasks.
