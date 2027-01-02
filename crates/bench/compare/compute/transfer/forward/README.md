# Checking Changed Successors in State Order

Keep synchronous value iteration as it stands. A single byte per state was enough to skip unchanged backups. The check saved time on the two target cases, but **Replace at four sweeps was 9.1% slower**. Every paired observation there exceeded the allowed 5% slowdown. This [screen](protocol.md) stopped on one x86-64 host.

## When a Backup Can Be Skipped

The [candidate](forward.rs) sees the same fixed legal slots, rule, and cached priors throughout one solve. At the first sweep it evaluates every state. After an accepted sweep it compares each new value with the old one by its binary64 bits, including the sign of zero. Later sweeps inspect all legal actions until one successor has changed. Even a losing action could become the first maximizer. Checking zero-discount outcomes too may cause an unnecessary backup.

With no changed successor the previous successful backup has identical inputs. Its result is the current value and its residual contribution is zero. Copy that value to the next vector and keep its action. A recomputed row can change action at a constant value. Its parents need only that value. An unchanged row can become active again on a later sweep.

The flags remain fixed during a sweep. Visiting rows in ascending order preserves the first error. The last residual check can still change the chosen actions or fail. Only an accepted sweep replaces the continuation and flags. The single-sweep limit uses the original solver. A change to every live value leads to a full pass without probes. Each solve starts afresh.

## Results

The [gates](../../../../measurements/samples.md) (`gates.tsv`) compare native time divided by candidate time, paired before summarizing. Larger than one favors the candidate. The limits below are the fourth and 21st ordered ratios among 24 pairs in a single process. Both required gains passed. One of 17 safeguards against losses failed. All 36 memory checks passed.

| Model | Limit | Live Backups, Native to Candidate | Outcome Probes | Median Ratio | Ordered Limits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lake8 | 4 | 265 to 88 | 2,226 | 2.078 | 2.051 to 2.100 |
| Lake8 | 4,096 | 14,151 to 13,570 | 15,566 | 1.014 | 0.994 to 1.027 |
| Service | 4,096 | 45,696 to 16,830 | 120,068 | 1.698 | 1.659 to 1.728 |
| Replace | 4 | 640 to 640 | 1,242 | 0.917 | 0.901 to 0.929 |
| Replace | 4,096 | 48,000 to 48,000 | 13,662 | 0.970 | 0.945 to 0.990 |
| Dense | 4 | 640 to 637 | 387 | 0.999 | 0.987 to 1.016 |
| Dense | 4,096 | 6,784 to 6,733 | 6,579 | 0.999 | 0.992 to 1.006 |
| Ring | 4,096 | 469,504 to 4,176 | 936,152 | 4.387 | 4.048 to 4.453 |

In Service only the most worn machine can be replaced. In Replace every wear level can return to the same changing state. At four sweeps the candidate checked 387 rows including terminals and still performed every backup. Median times per solve rose from 22.67 to 24.75 microseconds. The four order blocks gave paired median ratios from 0.913 to 0.920. Even the best individual ratio was 0.934. The fourth ratio cleared 0.9, but the median missed 1/1.05. In Dense, probes often ended immediately. The [reverse graph](../sweep/README.md) needed 135,192 extra bytes on that case. Here only 129 bytes were needed. The earlier and current clocks are from separate runs.

The [work counts](../../../../measurements/samples.md) (`costs.tsv`) include the final residual check. Probes count visited outcomes during dependency tests only. Checked rows include terminals and exclude full passes. The largest vector capacity was 513 bytes. The largest fraction of estimated table size was 0.964%. These charges exclude allocator overhead and common solver storage. Flag updates and all probes remain in the clock.

The [full timings](../../../../measurements/samples.md) (`timings.tsv`) include losses, individual ranges, and block medians. For example, on Mix8 at limit four the ratio was 0.975 with no savings in backups. The topological reference was faster on long chains and Retry. It can spend a separate budget in each cyclic component, stops differently, and does not return the complete greedy action vector. At short limits its continuation can differ. These deterministic tasks were known in advance. Repeated orders, code layout, and shared CPU load can affect times, including when the single-sweep path calls the same solver. The ordered limits are sensitivity checks on this host.

## Checks and Cost

The [builder](worker.py) reuses the frozen models, compiler, and solution adapters in a private copy. The native and candidate solvers share row arithmetic. The [Rust checks](../sweep/check.rs) test scheduling and stopping, including delayed changes, ties, signed zeros, duplicate successors, invalid arguments, overflow, and mixture rules. They cannot detect a bug common to both backups. The measured models also check solution bits and actions against the native solver. The [reader](review.py) matches their native outputs and common counters against the digest from both earlier CPUs. This check gives no Arm timing or Arm execution of the new code.

One process on a shared Linux x86-64 host ran at nice level 15 on logical CPU 9 of [HW4](../../../../measurements/hardware.md). The one-minute load averages before and after were 0.94 and 1.02. Building took 4.38 seconds. The worker took 12.30 seconds elapsed and 12.27 seconds of user CPU time, including warmups and checks. Each method timed 279,360 solves. The timed totals were 4.355 seconds for native, 2.966 for the candidate, and 4.868 for topological. The protocol assigns unequal call counts across models. These totals describe the experiment's cost.

## Reproduction

Use a `compute-forward` source export with the [locked inputs](source.sha256). Rust 1.101.0 compiled the learning and RL features at optimization level three with one code generation unit and abort on panic. The build used Python 3.15.3 and its standard library. Python 3.12.12 also reproduced the summaries. No seed or previous raw records are needed. Set `CPU` to an available logical CPU.

```sh
set -eu
d=crates/bench/compare/compute/transfer/forward
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/forward.XXXXXXXX")
python3 -BS "$d/../sweep/test_review.py"
python3 -BS "$d/test_review.py"
python3 -BS "$d/worker.py" --work "$w/build"
"$w/build/native" --check
mkdir "$w/records"
taskset -c "${CPU:-9}" nice -n 15 "$w/build/native" > "$w/records/native.tsv"
python3 -BS "$d/review.py" --records "$w/records" --fresh "$w/tables"
```

The tests and `--check` work offline without measurement files. A fresh run checks the deterministic columns and writes new timing and gate tables. To verify the original measurements restore `compute-forward` and run `python3 -BS "$d/review.py" --records "$d/records"`. This requires the complete [record](records.sha256) and reproduces all three tables, including the failed performance criterion.
