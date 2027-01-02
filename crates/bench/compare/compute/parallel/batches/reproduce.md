# Reproducing the Level Screen

See the [protocol](protocol.md) for the model, clocks, and decision rules. Use Python 3.11 or later and a Rust compiler supporting edition 2024. The CPU checks in the protocol need no CUDA installation, package download, recorded graphs, or full sweep.

## One Request

The arguments to `worker` are the method, hexadecimal key, number of roots, width, horizon, and variant. The program generates the graph and writes a summary on standard output and canonical arrays in its working directory. Use a new empty directory for each request.

```sh
d=crates/bench/compare/compute/parallel/batches
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/batches.XXXXXXXX")
python3 -BS "$d/build.py" --work "$w/cpu"
mkdir "$w/sample"
(cd "$w/sample" && "$w/cpu/worker" pack3 135724681234abcd 7 65 3 base)
```

Choose `pack3` for all three rules, `pack1` for max, `full` for an exact exhaustive scan, or `points` for an exact scan using inventory breakpoints. Device methods are `joint64`, `sep64`, `joint32`, `sep32`, `max64`, and `max32`. The [schedule](panels.py) defines the method order and the variants `base`, `mirror`, `shift`, and `split`.

## Collecting a New Screen

Use Linux with one available CUDA GPU, a 32-lane warp, the GNU `stdbuf` command, `setpriv`, `taskset`, and a compatible driver with `nvidia-smi`. Supply a local rustc response file as for the [level evaluator](../levels/README.md). The builder checks the hashes of the packed solver, input layout, and corrected kernel. The [registration](capture.py) records the compiler and the hashes of the staged Rust modules, executable, response file, schedule, and source files. Use a new local lock and output location for a reproduction. The original registration and records remain unchanged.

Start from the repository root after running the development checks. Set `CPU` and `MONITOR` to logical processors on different cores, and `RSP` to the local response file. Keep an exclusive device window with a shared compiler cache.

```sh
python3 -BS "$d/build.py" --work "$w/cuda" --deps "$RSP"
python3 -BS "$d/capture.py" freeze --work "$w/cuda" --lock "$w/lock.json"
mkdir "$w/jit"
export CUDA_CACHE_PATH="$w/jit" CUDA_CACHE_DISABLE=0
taskset -c "$MONITOR" nice -n 15 python3 -BS "$d/capture.py" run --worker-cpu "$CPU" \
  --work "$w/cuda" --lock "$w/lock.json" --record --records "$w/records"
python3 -BS "$d/review.py" --records "$w/records" --lock "$w/lock.json" --out "$w/tables"
```

Each started process contributes a journal entry before launch. On failure keep the partial journal, diagnostics, and private request directory. Never fill an incomplete run with results from another collection.

## Checking Saved Evidence

Run `review.py --records DIR` for offline verification of the registered records. It checks the complete journal, build identity, source hashes, work counts, value and policy error summaries, sampled losses, timing boundaries, and cross-method digests. It rejects missing work and recorded failures. Offline review cannot independently reconstruct an entire device report from the samples.

For an independent comparison of every retained numerical digest of one request, rebuild the same method and redirect it to a new directory. Use the inputs in its journal entry. For example, zero-based process zero uses the development graph. On a machine with the same device stack, run the following commands using the paths from the collection example.

```sh
mkdir "$w/rebuilt"
(cd "$w/rebuilt" && "$w/cuda/worker" sep64 135724681234abcd 7 65 3 base)
python3 -BS "$d/review.py" --records "$w/records" --lock "$w/lock.json" \
  --index 0 --rebuilt "$w/rebuilt"
```

The [writer](evidence.rs) defines the bytes in every digest. Input files store the boundaries and all graph rows. Each root record holds the value bits and two physical slot indices. The full report stores the values, action scores, policies, best slots, and mode slots. Direct solvers instead store the integer value and slot of each decision state. The recorded root samples use physical target quantities, so a reversed menu can be compared directly with its original order. Regenerating arrays does not recreate historical timing observations.

## Compact Tables

Use `python3 -BS crates/bench/compare/compute/parallel/batches/brief.py --records DIR` to verify the four compact tables against the registered data. This runs the complete offline review first. For a fresh collection, pass the new `--lock FILE` and an unused `--out DIR` to retain its summaries separately.

The service table lists one row per base shape and instance. Each method's column ending in `_ns` gives the retained median. Its column ending in `_first_ns` gives setup plus the first completed service. The two cost columns report inclusive use ranges starting at use three. In the error table, each group includes all root requests, counting overlaps across shapes. The columns ending in `all_states` count changes over all decision states. Maximum errors and worst losses are maxima within each group. Other counts and losses are sums.
