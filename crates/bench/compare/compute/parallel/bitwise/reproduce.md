# Reproduce the Corrections

## Check the Schedule and the Records

The [sampling protocol](protocol.md) fixes the solver settings, stress requests, six new pages, test order, and latency gate. These tests need Python 3.11 or later and no observations.

```bash
q=crates/bench/compare/compute/parallel/bitwise
(cd "$q" && sha256sum --strict --quiet -c sources.sha256)
python3 -BS "$q/test_study.py"
```

Use `scripts/test/compute bitwise` for the full CPU audit with the [measurement cache](../../../../measurements/README.md). The [auditor](review.py) requires timing and device records. It checks the locked sources, identities of the requests, output and boundary digests, counter identities, and all seven published tables. A separate [archive check](../blocks/evidence.py) verifies the host fingerprints and the count of requests with a different Newton output. That observation is specific to the collected records. A new GPU run is a separate experiment.

## Check the Kernel Without a GPU

Use Linux, a C++17 compiler, and the [host setup](../blocks/reproduce.md). Start with a new work directory `w` and set `d` as in that guide. The simulator uses one host thread and a stack for each lane. Explicit fused operations remain in effect. Keep implicit contraction off.

```bash
q=crates/bench/compare/compute/parallel/bitwise
sed '/^#define ENTRY/,$d' "$d/kernel/block_sim.cpp" > "$w/host.hpp"
g++ -std=c++17 -O2 -ffp-contract=off -mfma -Wall -Wextra -Werror \
    -Wno-unknown-pragmas -I"$w" -I"$d/kernel" "$q/test_repair.cpp" -o "$w/test"
"$w/test"
```

## Repeat the Sampling and Timing

Use the same [hardware setup and host executables](../blocks/reproduce.md) with a new working directory. The hardware study used the same binaries as the earlier block study. The [key](../../../../measurements/samples.md) (`reveal.txt`) was drawn after the [source inventory](sources.sha256) was fixed. Check its local [commitment](commitment.sha256). The stress paths are taken directly from the earlier [exceptions](../../../../measurements/samples.md) (`../blocks/tables/exceptions.tsv`). The new paths become public with the key. Reusing them gives no new independent panel.

```bash
q=crates/bench/compare/compute/parallel/bitwise
python3 -BS - "$q/reveal.txt" "$w/key.bin" <<'PY'
import sys
from pathlib import Path

with Path(sys.argv[2]).open("xb") as output:
    output.write(bytes.fromhex(Path(sys.argv[1]).read_text()))
PY
cp "$q/sources.sha256" "$w/"
(cd "$w" && sha256sum --strict --quiet -c -) < "$q/commitment.sha256"
export CUDA_CACHE_PATH="$w/jit"
mkdir -p "$CUDA_CACHE_PATH"
nice -n 15 taskset -c 5 python3 -BS "$q/study.py" "$w" "$w/records" "$w/key.bin"
python3 -BS "$q/review.py" --records "$w/records" --output "$w/tables"
```

Require identical device outputs within each run. The printed summaries and [latency comparisons](README.md) depend on hardware, clock state, contention, and measurement order. Only the chronological device path tests the speed hypothesis. Host transfers, groups of calls, and stress paths have descriptive results.
