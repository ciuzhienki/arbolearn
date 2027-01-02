# Reproduce the Resident Step

## Offline Checks

Start at the repository root with Python 3.11 or later. The ordinary tests use only its standard library and project sources. The checks cover polynomial moments, permutation weights, signed coordinates, layout bounds, repeated tickets, incorrect archives, and timing order.

```bash
p=crates/bench/compare/compute/parallel
d="$p/gradients/device"
(cd "$d" && sha256sum --strict --quiet -c sources.sha256)
python3 -BS "$d/test_device.py"
python3 -BS "$d/test_review.py"
```

For the actual CUDA source on a CPU, use the [existing block simulator](../../blocks/kernel/block_sim.cpp) on a little-endian, 64-bit Linux host with a C++17 compiler. Keep its scheduling code above the dispatch table. The simulator shares just that machinery with the older recurrence. The two builds select the original and pooled ticket layouts. Reuse the same binaries for timing.

```bash
mkdir -p archives/lab
w=$(mktemp -d archives/lab/ticket.XXXXXXXX)
k="$p/blocks/kernel"
sed '/^#define ENTRY/,$d' "$k/block_sim.cpp" > "$w/host.hpp"
flags=(-std=c++17 -O3 -ffp-contract=off -fPIC -shared -Wall -Wextra -Werror
       -Wno-unknown-pragmas -I"$w" -I"$k")
g++ "${flags[@]}" "$d/host.cpp" -o "$w/host.so"
g++ "${flags[@]}" -DPOOLED_TICKETS "$d/host.cpp" -o "$w/pool.so"
python3 -BS "$d/capture.py" cpu --library "$w/host.so"
python3 -BS "$d/capture.py" cpu --library "$w/pool.so" --pooled
```

## Check the Measurement Archive

Use the [measurement cache](../../../../../measurements/README.md). Set `records` to the parent study's record directory and `resident` to the subdirectory with `fixed/`, `pooled/`, and `compatibility.json`. Use a new working directory `w` as above. This audit needs neither the teacher network nor a compiler or accelerator.

```bash
python3 -BS "$p/gradients/records.py" --records "$records" --group validation \
    --device "$w/device.jsonl"
python3 -BS "$d/review.py" --records "$resident" --validation "$w/device.jsonl"
```

The [review](review.py) requires all seven files in the [record inventory](records.sha256). It rebuilds the input arrays, checks all distinct outputs against the independent [host equations](packets.py), and verifies request order, buffer counts, timing groups, and the five tables. It checks the archived outputs of the original host path against the compatibility record. The record includes earlier and later digests of nine input sets and their CPU results before hardware collection. It does not include a second copy of the previous executable. Absolute times cannot be recomputed from output arrays alone.

## Repeat on a GPU

Use the [same Linux driver interface](../../blocks/kernel/runtime.py), an NVIDIA GPU with compute capability at least 7.0, `libnvrtc.so.12`, and `nvidia-smi`. Select the first GPU for both the CUDA driver and the sensor. The original process ran with two permitted logical CPUs and a nice value of 15. The host implementation uses one thread. Choose an available CPU pair and an idle GPU. The optional validation file comes from the previous command. Omit that option from both collections and the review to run a purely synthetic comparison.

```bash
export CUDA_CACHE_PATH="$w/jit"
mkdir "$CUDA_CACHE_PATH" "$w/new"
extra=()
if test -f "$w/device.jsonl"; then
    extra=(--validation "$w/device.jsonl")
fi
nice -n 15 taskset -c 10,11 python3 -BS "$d/capture.py" gpu --library "$w/host.so" \
    --records "$w/new/fixed" "${extra[@]}"
nice -n 15 taskset -c 10,11 python3 -BS "$d/capture.py" gpu --library "$w/pool.so" \
    --pooled --records "$w/new/pooled" "${extra[@]}"
python3 -BS "$d/review.py" --records "$w/new" --output "$w/tables" "${extra[@]}"
```

Giving a new output directory recomputes the tables for a new collection. It skips matching the historical archive and its timings. Each individual call ends with one explicit synchronization. The grouped timer synchronizes after three calls. Host delivery also includes synchronous memory transfers. Output checks run after each set, so they cannot detect an omitted intermediate write that a later call repairs.
