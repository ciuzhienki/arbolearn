# Keeping a Constant Return Exact

**Adopt the numerical correction.** The search can eliminate the optimal action when a mean of three identical 0.3 returns becomes 0.29999999999999993. The [change](candidate.patch) preserves constant coordinates in decision backups and shared paths. It keeps visit weights, search parameters, and the arithmetic for finite, varying coordinates. A different vector can still contain a constant return for the player making the decision.

## Effect on Choices

In a [constructed decision](ties.md), adding the same amount to every payoff and estimate changed 180 of 1,024 root choices. The correction removed all 180 switches. Both versions still missed the optimal action at both scales in 407 draws. In a second example two optimal actions led to the same child. A shared return sometimes differed for the other player. Keeping the mover's coordinate exact prevented a loss of 1/8 in six settings.

These examples expose a mechanism. They give no estimate of its prevalence. In 384 ordinary games per architecture the two implementations [agreed](../../../../measurements/samples.md) (`changes.tsv`) on all 15,308 moves, final scores, and work. The two architectures also produced identical [decision digests](decisions.sha256), including the self-comparisons. In 3,072 model searches with a constant second coordinate, the original mean differed from 0.3 in 1,702 cases. The revision returned 0.3 every time. That player made no decisions in this diagnostic.

## Cost

The [protocol](protocol.md) compares four whole-game settings with uniform priors and zero leaf predictions. Each time ratio divides the new time by the old one. The primary value is the exponential of the median block log ratio across 16 blocks. The [limits](../../../../measurements/samples.md) (`timings.tsv`) use the fourth and thirteenth ordered values. The two payment cases have descriptive limits only.

| Target | Whole Games | Limits | Self-Comparison | Scalar Payment | Vector Payment |
| --- | ---: | ---: | ---: | ---: | ---: |
| AArch64 | 0.9981 | 0.9936 to 1.0035 | 1.0006 | 1.0131 | 1.0657 |
| x86-64 | 1.0030 | 0.9570 to 1.0318 | 0.9892 | 1.0053 | 1.1047 |

Both hosts met the [ordinary cost limits](../../../../measurements/samples.md) (`gates.tsv`). On x86-64 the extra coordinate crossed the diagnostic threshold. Its time ratio ranged from 1.0189 to 1.3352 by the same order statistics. The self-comparison for games on that machine ranged from 0.9477 to 1.1034. The machine spent 0.684 seconds waiting in the run queue. Interpret small differences cautiously.

A nonzero prediction can require a second scan of visited values if the rounded mean differs. A constant coordinate can require scanning the whole set. Zero predictions skip this work. The model case is useful for exposing that cost. It places no bound on cost in a deep tree with nonzero predictions at many nodes. Partly constant path vectors can also require extra storage. Neither timing case measures heavy use of path terminals. There is no evidence of a general speedup.

## Reproduction

Use the [measured source](../../../../measurements/README.md) for `compute-constant`. With the archive restored, `scripts/test/compute constant` checks both streams, including every legal move with a separate [game implementation](games.py). Each stream concatenates the 32 standard outputs in [plan order](plan.py). The [work table](../../../../measurements/samples.md) (`costs.tsv`) counts decisions once and sums time over both identical repeats. Game rows include the root prediction. Model cases count recurrent calls only.

To run on a fresh checkout with matching sources, choose a logical CPU available to your process. These commands need Rust, Git, Python 3.11 or newer, and a Linux host. The last command requires agreement on every recorded decision and work count. It prints new timing ratios. Use the [two examples](ties.md) with the same `out` directory.

~~~sh
d=crates/bench/compare/compute/width/constant
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/constant.XXXXXXXX")
out="$w/bin"
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
python3 -BS "$d/test_games.py"
python3 -BS "$d/test_cost.py"
python3 -BS "$d/build.py" --work "$out"
taskset -c "$cpu" python3 -BS "$d/plan.py" --worker "$out/collector" --records "$w/new"
python3 -BS "$d/review.py" --fresh "$w/new" --arch "$(uname -m)"
~~~
