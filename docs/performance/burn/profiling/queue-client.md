# Where a CubeCL Launch Waits

**The 32-slot queue reproduced a delay of about 3 ms on one CPU.** Removing an extra shared reference saved 160 nanoseconds across 31 submissions on that CPU. The saving disappeared by the time the caller received the result. We kept the released runtime.

This checks one explanation for the [original HW5 slowdown](../../burn.md#why-the-original-run-was-so-slow) on a Linux AArch64 host without a GPU. The [earlier queue test](../../../../crates/bench/compare/cubecl/README.md) sends counted tasks. This [experiment](../../../../crates/bench/compare/cubecl/launch-cost.patch) goes through `Client::launch`, kernel bindings, and CubeCL's own `DummyServer`. Each addition reads the previous result and writes to the other buffer. One host read checks that the chain added exactly one per launch.

## Does the Logger Affect Completion?

With profiling off, CubeCL 0.11.4 still clones an `Arc` to the server utilities for each kernel. The candidate takes a logger reference only when counting executions. It leaves queue capacity and waiting unchanged.

Before timing, we chose 31 ordinary launches and two intervals. **Issue** ends when the last launch returns. **End** includes the blocking read. With 31 launches, the read takes the last slot and releases the work, so the issue interval isolates the producer. Both tables report elapsed time in microseconds.

| CPUs | Interval | Stock | Candidate | Median Ratio | P95 Ratio | Faster Medians |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Issue | 3.280 | 3.120 | 0.951 | 0.947 | 12/12 |
| 1 | End | 42.281 | 43.441 | 1.027 | 1.034 | 2/12 |
| 2 | Issue | 8.220 | 8.720 | 1.049 | 1.042 | 5/12 |
| 2 | End | 63.100 | 64.441 | 1.032 | 1.030 | 1/12 |

The [process pairs](../../../../crates/bench/measurements/index.md#burn-profiling) retain both builds in nanoseconds. Each time column gives the median of 12 process medians. For each ratio, divide candidate time by stock time **within each pair**, then take the median. P95 uses each process's nearest-rank P95. Throughput uses `n * samples * 1e9 / total_ns`, where the total sums end times. At 31 launches the candidate delivered 97.69% of stock throughput on one CPU and 97.35% on two.

## Which Call Waits?

At 32 launches the **read** can wait for a free slot. At 33 the **producer** can encounter the same wait inside the timer. The following medians cover ordinary submission. The last column uses the same paired ratio as above.

| CPUs | Launches | Stock Issue | Stock End | Candidate End | End Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 3.40 | 2,883.42 | 2,877.38 | 0.998 |
| 1 | 33 | 2,872.26 | 2,878.92 | 2,873.30 | 0.998 |
| 1 | 255 | 20,897.41 | 20,939.25 | 20,937.95 | 1.000 |
| 2 | 32 | 8.64 | 63.06 | 64.92 | 1.026 |
| 2 | 33 | 8.88 | 64.38 | 66.56 | 1.035 |
| 2 | 255 | 290.10 | 383.02 | 405.44 | 1.055 |

With two CPUs and 255 launches, all 12 pairs favored stock on both median and P95 completion. The same-thread control (`exclusive=1`) also favored stock in 11 of 12 completion medians. Its issue interval includes execution on the service thread. On one CPU, stock completion in this control took 42.98 µs at 32 launches and 44.08 µs at 33.

The experiment used one host and one binary per build. Reversing order balances which build runs first. It leaves CPU placement within the allowed set, clock changes, and differences in code layout as possible influences. These measurements locate a queue stall. They cannot quantify a CUDA training gain or attribute the two-CPU regression to reference counting alone.

## Earlier Queue Handoffs in Training

The stall at task 33 suggested a training test. Would handing off pending Adam work sooner help? **Keep ordinary submission.** A partial queue filled with no-ops can make the producer wait for the service to swap buffers.

[HW5](../../../../crates/bench/measurements/hardware.md) and two logical CPUs ran Double DQN on lake with seed 41, 17 rows, 31 hidden units, and target copies every eight updates. Each fresh fit kept learner state across five groups of seven updates on resident batches. A used ordinary submission. B called `DeviceHandle::flush_queue` between updates within each group, 30 times per fit. Both kept all staging checks, graph acknowledgements, and one loss read per group.

Each [screen](../../../../crates/bench/measurements/index.md#burn-profiling) ran ABAB then BABA. Each letter started a fresh worker for 48 warmups, 73 timed fits, and a separate weight check. Inputs, final reported losses, Q values, and final online and target weights agreed across all 16 workers.

| Fits Longer Than 50 Milliseconds | A | B |
| --- | ---: | ---: |
| With probe | 0/292 | 59/292 |
| Without probe | 0/292 | 8/292 |

A pilot suggested the 50 ms cutoff. The probe timed the first target projection at all 17,520 handoff points and logged one line per group inside the timer. In each B worker, output allocation accounted for **82% to 97%** of the mean delay above ordinary fits. Divide `extra_alloc_ms` by `extra_fit_ms` within each row. These compare fits above the cutoff with the rest. The interval includes layout and host submission.

With the probe off in the same binary (`252ececf182a`), all eight slow fits came from the first BABA worker. Its timed fits took 506 ms longer in total than the following A. Caller CPU time rose by 470 ms and service runnable wait by 497 ms. The counters overlap and include protocol work. The [script](../../../../crates/bench/compare/cubecl/queue_first.py) selects the one active `DSD-` thread from the matched rows. The original separate service field was empty.

This pattern fits queue backpressure. The samples cannot identify a spin loop or isolate a GPU allocation. The probe, scheduling, and changing GPU clocks could affect the frequency. Fits within a worker share those conditions.

Repeat in a disposable [CUDA checkout](../../../../crates/bench/compare/cubecl/README.md#use-the-public-cuda-service-with-unmodified-dependencies) on Linux. The [diagnostic patch](../../../../crates/bench/compare/cubecl/queue-first.patch) requires `cube-lt`. The original run sampled SM clocks every 50 ms without a timing gate.

```sh
bench=crates/bench/compare/cubecl
git apply "$bench/queue-first.patch"
features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan
cargo build --manifest-path crates/burn/Cargo.toml --example q_control --release --locked \
  --no-default-features --features "$features"
python3 -BS "$bench/queue_first.py" "${CARGO_TARGET_DIR:-burn/target}/release/examples/q_control"
```

## Reproduce

Use Bash and Python 3. Start at the repository root with `src` set to the directory containing pristine `cubecl-server-0.11.4` and `cubecl-runtime-0.11.4` crate sources. The two builds share the same ignored diagnostic. Only the candidate selects the edited runtime. Use a temporary directory outside a Git work tree.

```bash
set -eu
work=$(mktemp -d)
patch_file="$PWD/crates/bench/compare/cubecl/launch-cost.patch"
cp -R "$src/cubecl-server-0.11.4" "$work/stock"
cp -R "$src/cubecl-runtime-0.11.4" "$work/runtime"
cp crates/burn/Cargo.lock "$work/stock/"
cd "$work"
git apply "$patch_file"
cp -R stock patched
printf '\n[patch.crates-io]\ncubecl-runtime = { path = "../runtime" }\n' >> patched/Cargo.toml
export CARGO_TARGET_DIR="$work/target"
for name in stock patched
do
    cargo tree --manifest-path "$name/Cargo.toml" -i cubecl-runtime --depth 0
    cargo test --manifest-path "$name/Cargo.toml" --release --test integration_test \
        --no-run --message-format=json > "$name.json"
done
```

The run used Rust 1.100.1. Both release binaries passed 48 integration tests with the timer ignored. The short SHA-256 identifiers were `1062a6a0e8ca` and `8f4243ebebd0`. Check that both trees report 0.11.4. Cargo may resolve extra test dependencies in the temporary lockfiles.

Use CPUs available to the process. We chose CPU 2 alone and CPUs 1 and 2 together. Run this in the same temporary directory.

```python
import json
import subprocess

bins = {}
for name in ("stock", "patched"):
    with open(f"{name}.json") as file:
        [exe] = [
            r["executable"] for r in map(json.loads, file)
            if r.get("executable") and r["target"]["name"] == "integration_test"
        ]
    subprocess.run([exe, "--test-threads=1"], check=True)
    bins[name] = exe
assert bins["stock"] != bins["patched"]

orders = ("1s 1p 2p 2s", "2s 2p 1p 1s", "1p 1s 2s 2p", "2p 2s 1s 1p")
for pair, order in enumerate(orders * 3):
    for cpus, variant in order.split():
        name = "stock" if variant == "s" else "patched"
        mask = "2" if cpus == "1" else "1,2"
        command = ["taskset", "-c", mask, bins[name], "--ignored", "--exact",
                   "unprofiled_launch_cost", "--nocapture", "--test-threads=1"]
        text = subprocess.check_output(command, text=True)
        rows = [s.split("launch_cost ")[1] for s in text.splitlines() if "launch_cost " in s]
        assert len(rows) == 8
        for row in rows:
            print(f"pair={pair} phase={name}", row)
```

Each process alternates ordinary and exclusive submission after preparing the kernels, bindings, and input buffers outside the timers. Each mode skips 16 warmup rounds per length and measures 1,025 rounds at 31 launches or 129 at the other lengths. The eight rows from one process share a runner. The CSV pairs them by CPU count, length, and mode. `first` records which build ran first at that CPU count.
