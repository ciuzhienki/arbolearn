# Cost of an Averaged DQN Policy

**Averaging added 1.18% to the time through the first scores in the median block.** The [order statistic interval](protocol.md) ran from −7.18% to +7.65%. Its upper endpoint fell below the 10% planning tolerance on this run. Load on the shared CPU could correlate adjacent blocks and invalidate the nominal 97.99% coverage. This descriptive result cannot confirm the tolerance or a speed advantage. The largest slowdown through the first scores was 77.21% in pair 57, from 22.91 to 40.59 milliseconds.

The [example](../../../../../burn/examples/average.rs) keeps one running sum of 99 parameters, or 792 bytes in double precision. Each of nine exports also needs a temporary parameter vector. Storing all nine copies would take 7,128 bytes. These figures exclude the learner, device buffers, allocator overhead, and the temporary learner used to create a separate policy. Both deployed policies use one network per prediction. With `--last`, the ordinary training loop bypasses history allocation, exports, and averaging.

## Timings

We used a warmed process, seed 11, a 2 by 16 by 3 network, and 96 updates on the same four transitions. Timings exclude loading, initialization, batch preparation, and the pause and recovery at step 53 in the example. These results apply only to this fixed CPU workload.

The first two numeric columns give separate medians in microseconds across 64 fits per path. Each block contains two adjacent pairs in opposite orders. Divide their summed time with averaging by their summed time without it, then subtract one. The last column gives the median percentage change over 32 blocks. Its sign can differ from a ratio of the first two columns.

| Phase | Last | Averaged | Paired Change |
| --- | ---: | ---: | ---: |
| Training, including any accumulation | 25,588.07 | 25,521.84 | +1.02% |
| Creating the policy | 4.26 | 53.70 | +1,163.64% |
| First two-state batch | 17.42 | 15.67 | −9.98% |
| Training through the first batch | 25,611.04 | 25,594.46 | +1.18% |
| Later two-state batch | 7.24 | 7.21 | −1.58% |
| Total divided by 65 batches | 401.20 | 401.02 | +1.10% |

Building the averaged policy includes importing parameters and constructing a temporary DQN to take the snapshot. The two policy creation medians differ by 49.44 microseconds, about 0.19% of the reference median through the first scores. The training clock includes all nine exports and the accumulation. It cannot separate their costs. With just 99 parameters and much larger variations between blocks, this run gives little guidance on larger models. The original learner stayed alive for both paths. Updates, exports, and score reads returned data to the host. Synchronization and caching can shift work between phases. The later batch row measures prediction alone. The final row spreads training, policy creation, and prediction across all 65 batches.

The median interval does not bound total cost. Summing the 64 measured fits on each path gives 2.13029 seconds for Last and 2.12590 for Averaged through the first scores (−0.21%). Through all 65 batches per fit, the sums were 2.17092 and 2.16010 seconds (−0.50%). The latter two totals cover 12,288 updates and 8,320 prediction calls together. The eight warmup pairs added 0.96869 seconds in these phases. These sums give more weight to slow pairs than the block median does.

The [order and worst columns](../../../../measurements/samples.md) (`costs.tsv`) divide each individual averaged time by its paired reference time before subtracting one. The median change through the first scores was +2.23% with the reference first and +0.43% with the average first. The average reached the first scores sooner in 24 of 64 pairs. Two phases had large spikes. Policy creation rose from 5.386 to 2,930.524 microseconds in pair 8 (+54,310.03%). The 64 later batches took 470.834 versus 3,346.252 microseconds in pair 9 (+610.71%).

Pair numbers start at zero and include warmup. Pairs 8 and 9 were the first measured block. We kept both. The [summary](../../../../measurements/samples.md) (`costs.tsv`) includes the worst ratios. The pair numbers and the count of earlier finishes come from the raw measurements.

A separate rational calculation reproduced every timing field. The host ran Linux on [HW4](../../../../measurements/hardware.md) with Rust 1.101.0. The collector recorded a one-minute load average of 26.28 across 16 logical processors **before** invoking Cargo. Compilation and warmup could intervene. We have no load sample during measurement. The process shared the host without CPU affinity.

## Reproduce

Run from the repository root with cached Rust dependencies and Python 3.11 or newer. Ordinary tests require no measurement records. The [CPU tests](../../../../../burn/examples/average/tests.rs) compare a streaming sum to nine stored models, pause and resume at seven boundaries, compare subsequent updates across a target copy, and check a masked action with the highest unmasked score. The caller retains its history in memory alongside the serialized learner checkpoint.

```sh
study=crates/bench/compare/compute/system/average
python3 -BS "$study/test_review.py"
cargo test --offline --locked --release --manifest-path crates/burn/Cargo.toml --example average -- --test-threads=1
```

To verify the original timings, set `records` to the folder containing exactly the [two archived files](records.sha256). Add `--sources` to require all [measured inputs](source.sha256) locally. These cover the Cargo dependency list for the example, its tests, the package manifests, the Burn lockfile, and the measurement code and protocol.

```sh
python3 -BS "$study/review.py" --records "$records"
```

To check the extra totals and pair numbers directly, run the following after verifying the two files. The printed totals are in nanoseconds.

```sh
python3 -BS - "$records/pairs.tsv" <<'PYTHON'
import csv, sys
from fractions import Fraction

times = {}
with open(sys.argv[1]) as stream:
    for row in csv.DictReader(stream, delimiter="\t"):
        i, mode, train, policy, first, later = map(int, row.values())
        ready = train + policy + first
        times[i, mode] = policy, later, ready, ready + later

pairs = range(8, 72)
print(sum(times[i, 1][2] < times[i, 0][2] for i in pairs))
print(sum(times[i, m][3] for i in range(8) for m in (0, 1)))
for phase in range(4):
    print(max(pairs, key=lambda i: Fraction(times[i, 1][phase], times[i, 0][phase])))
    print([sum(times[i, m][phase] for i in pairs) for m in (0, 1)])
PYTHON
```

Collect a separate measurement from the frozen sources with no archive. The collector runs the ignored timing test in release mode and prints a fresh summary. The second command rechecks the new records. Different runs can have different timings.

```sh
mkdir -p archives/lab
fresh=$(mktemp -d "$PWD/archives/lab/average.XXXXXXXX")
python3 -BS "$study/review.py" --records "$fresh" --collect
python3 -BS "$study/review.py" --records "$fresh" --retrained --sources
```
