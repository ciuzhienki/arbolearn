# Freezing a Policy for Deployment

When you already have weights in memory, [`ScorePolicy::from_model`](../../../../../burn/src/_inference/policy.rs) can turn the imported network into a policy directly. The previous workaround built a temporary DQN, took a snapshot, and dropped the learner. On this CPU, the direct path saved about **7 to 8 microseconds through the first two-state batch** in the median pair. Every legal score, action, probability, and random stream matched. Callers with a live learner can continue using `Dqn::policy` to skip the import.

## Costs

The first two time columns are separate medians in microseconds for importing weights, freezing a policy, and obtaining the first scores combined. The next column gives the median paired time saved. Each row covers 32 measured fits, with both weight choices from the same training histories. Slower counts pairs where the direct path took longer.

| MLP | Weights | Temporary | Direct | Saved | Block Saving | Interval | Slower |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | Last | 22.26 | 14.59 | 7.67 | 35.24% | 24.64 to 42.39% | 0 |
| Small | Mean | 22.09 | 15.19 | 7.66 | 29.95% | 23.50 to 36.87% | 0 |
| Medium | Last | 32.61 | 25.24 | 7.37 | 21.31% | 14.28 to 28.22% | 1 |
| Medium | Mean | 32.14 | 25.08 | 7.13 | 20.13% | 14.06 to 28.67% | 2 |

The [protocol](protocol.md) pairs opposite orders in two-fit blocks. Savings divide the difference of block totals by the temporary total. The table shows the median saving and the third and fourteenth sorted values across 16 blocks. All four cells passed the 5% screen with positive lower endpoints and positive medians in both orders and halves. Correlation on the shared CPU could invalidate the nominal simultaneous coverage. On small means, median savings were 38.32% with the temporary path first and 16.78% with the direct path first. The result merits testing on another processor.

The worst reversal occurred on medium means at fit 27. The direct path took 47.395 microseconds against 31.875, a 48.69% increase. Freezing alone took 36.683 against 20.937. Keep the outlier in the [timings](../../../../measurements/samples.md) (`summary.tsv`). The `delta_us` column subtracts temporary time from direct time. Negative values indicate savings. Only `ready` has intervals.

| MLP | Weights | Import | Freeze | First | Later | Total per Batch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Small | Last | 1.70 / 1.67 | 15.78 / 8.89 | 4.47 / 4.09 | 2.63 / 2.58 | 3.79 / 3.30 |
| Small | Mean | 1.69 / 1.83 | 15.79 / 9.10 | 4.46 / 4.17 | 2.61 / 2.59 | 3.80 / 3.33 |
| Medium | Last | 6.25 / 6.21 | 21.09 / 14.07 | 5.32 / 4.89 | 3.42 / 3.38 | 5.14 / 4.72 |
| Medium | Mean | 6.03 / 6.18 | 20.94 / 13.85 | 5.19 / 4.84 | 3.41 / 3.38 | 5.15 / 4.69 |

Each entry gives the temporary and direct medians in microseconds. Later divides the cost of the next 16 batches by 16. Total per batch spreads deployment and all 17 predictions across those batches. The main difference was in freezing. Later batches showed about 1% median block savings, with individual slowdowns. Both paths run one identical model. This study gives little evidence for a sustained inference advantage.

## Preparation and Checks

The small model has widths 2, 16, and 3. The medium model has widths 32, 128, and 16. Both use the same four transitions with two legal actions per state. The [shared preparation](../../../../measurements/samples.md) (`receipt.tsv`) took 8.71 and 11.10 milliseconds at the median, including 96 updates and nine reads for the mean. The median deployment saving was less than 0.1% of this preparation time. These measurements isolate deployment. See the [earlier study](../average/README.md) for the cost of training with history.

The exported vectors occupy 792 and 50,304 bytes of double precision data. A single float32 parameter payload occupies 396 and 25,152 bytes. On this build the Rust objects for the MLP, learner, and policy occupy 328, 960, and 512 bytes inline. The direct path avoids constructing a target network and optimizer. Shared parameter storage and lazy optimizer state make these object sizes insufficient to estimate peak memory savings. Both paths validate the imported parameters.

Including warmups, the [reader](review.py) checked 144 pairs, each with 17 batches and two separate single-state queries per arm. It reconstructed eight exploratory decisions per arm from the single-state scores and verified the marginal probability and four stream words after every draw. Among the 1,024 measured decisions per arm, 116 selected the lower score. The comparisons cover these inputs and masks. Both paths share the network implementation. A separate run reproduced the full decision digest on the same host.

## Reproduction

The recorded run used Linux x86-64, [HW4](../../../../measurements/hardware.md), Rust 1.101.0, default CPU features, and one pinned CPU with niceness 15. It took 0.800 seconds of wall time and 0.754 CPU seconds in the worker, including warmups, checks, and writing the traces. Compilation and Python review are separate. Timings exclude cold process startup and disk loading.

Run the first command for ordinary tests using Python 3.11 or newer. The second requires the two [archived files](records.sha256) in `records`. Add `--sources` to check the [study](source.sha256) and [compiler](rust.sha256) inputs in the measured source tree.

```sh
g=crates/bench/compare/compute/system/deployment
python3 -BS "$g/test_review.py"
python3 -BS "$g/review.py" --records "$records"
```

To reproduce from source without archived measurements, use Linux with the locked Cargo dependencies cached. The [builder](build.py) links the [probe](worker.rs) against the release libraries of the averaging example. The last command checks the decision digest. A different backend or floating-point implementation can change it even when both paths agree locally.

```sh
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/deployment-repeat.XXXXXXXX")
python3 -BS "$g/build.py" "$w/build"
nice -n 15 python3 -BS "$g/review.py" --build "$w/build" --records "$w/records"
python3 -BS "$g/review.py" --records "$w/records" --retrained
```

To check the slowdown counts, worst pairs, and exploration count from the verified records, use the following command. It uses only the first arm by identifier for the decision count and keeps all measured fits.

```sh
python3 -BS - "$g" "$records" <<'PY'
import gzip
import struct
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import review

with gzip.open(Path(sys.argv[2]) / "trace.txt.gz", "rt") as f:
    text = f.read()
for cell, pairs in review.parse(text)[2].items():
    ready = [(x[3], y[3], i) for i, (_, x, y) in enumerate(pairs, 4)]
    print(cell, sum(y > x for x, y, _ in ready), max(ready, key=lambda r: r[1] / r[0]))

count = 0
for line in text.splitlines()[1:]:
    fields = line.split()
    if fields[0] == "F":
        measured = int(fields[1]) >= 4
    elif measured and fields[2] == "0":
        draws = bytes.fromhex(fields[-1])[576:]
        count += sum(r[1] == 0.125 for r in struct.iter_unpack(">Qd4Q", draws))
print(count)
PY
```
