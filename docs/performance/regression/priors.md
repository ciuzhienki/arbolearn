# Small Probabilities in Root Policies

See the [single-precision CUDA probe](tilt.md) for a case where rounding changes a tie between two actions.

A positive prior can rescue an action whose exponential rounds to zero. With scores `[0, -750]`, priors `[1e-35, 1e35]`, and inverse temperature one, the second action has odds `exp(-750) × 1e70`. Rounding the exponential first used to give it zero probability. Its probability is about `1.90168496e-256`. A separate critic with payoffs `[0, 1e300]` therefore returns about `1.90168496e44`.

The [prior update](../../../src/root/_prior.rs), [sparse policy](../../../src/alloc/_gumbel/_policy.rs), [packet allocator](../../../src/alloc/_gumbel/_packet.rs), and [two-action choice](../../../src/alloc/_gumbel.rs) share the same scaling rule. Their model priors fit the positive `f32` range, or are zero. Wider inputs to the public API still use log weights.

## When to Rescale

The benchmark compared three builds in this order.

1. `control` multiplied the prior by the exponential of the centered score.
2. `direct` multiplied all factors by the same exact power of two, `2^512`. When a centered exponent `x` fell below `−1022 × ln(2)`, it evaluated `h = exp(x / 2)` and used `(2^512 × h) × h`.
3. `lifted` uses the same correction only when the range of scores on the positive support requires it. This is the selected implementation.

The normal calculation is safe when the smallest exponential is at least `2^-873`. Even a prior of `2^-149` then gives a product of at least `2^-1022`. The conditional path checks both ends of the score range during the existing scan. It keeps the original exponential on ordinary rows and can skip rewriting a whole column when the unseen actions already have the highest score.

For a probability large enough to round to a positive `f64`, the exponential must be at least `2^-1352`. The denominator contains the best score's prior of at least `2^-149`, the numerator's prior is below `2^128`, and half the smallest positive probability is `2^-1075`. The half exponent thus gives at least `2^-676`. With the common multiplier the numerator is at least `2^-712` and even a sum of `2^64` weights stays below `2^704`. The final division can still round a probability to zero. This bound rules out premature underflow in those intermediate products. It does not guarantee correct rounding at every boundary.

## Paired Measurements

The [recorded table](../../../crates/bench/measurements/index.md#regression-priors) contains 12 rounds of 54 cases per build and platform. It stores median and P95 times in nanoseconds. The summary below reports **candidate/control ratios**. Smaller latency ratios and larger throughput ratios are better. For each case we took the median of its 12 paired ratios, then the geometric mean across the cases in each group. The rate uses reciprocal median times within each pair. The cases carry equal weight regardless of call duration.

| Platform | Input | Cases | Build | Median | P95 | Rate |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| ARM64 | Normal and sharp | 36 | `direct` | 1.025 | 1.023 | 0.976 |
| ARM64 | Normal and sharp | 36 | `lifted` | 0.994 | 0.995 | 1.006 |
| ARM64 | Extreme tail | 18 | `direct` | 0.916 | 0.915 | 1.092 |
| ARM64 | Extreme tail | 18 | `lifted` | 0.909 | 0.911 | 1.100 |
| `x86_64` | Normal and sharp | 36 | `direct` | 1.018 | 1.008 | 0.985 |
| `x86_64` | Normal and sharp | 36 | `lifted` | 1.005 | 1.014 | 0.996 |
| `x86_64` | Extreme tail | 18 | `direct` | 0.908 | 0.903 | 1.101 |
| `x86_64` | Extreme tail | 18 | `lifted` | 0.941 | 0.930 | 1.064 |

**Small decisions lost time.** On ARM64 the conditional version took 6.2% longer for two-action packets on normal inputs and 5.8% longer on sharp inputs. The complete two-action search on normal inputs took 5.4% longer. Both latency statistics regressed in all 12 rounds for these three cases. At width 1,021 the dense calculation took about 4.8% less time on both input groups.

On x86-64 the same wide dense calls took 8.0% and 9.3% longer. Normal two-action search took 10.4% longer and P95 for sharp two-action search rose 16.6%. The control alone ranged from 8.1 to 13.2 microseconds for wide normal rows and from 2.0 to 4.2 microseconds for sharp two-action search. CPU pressure was higher on this host. The repeated measurements describe this run and cannot establish equivalence on other machines.

**Some extreme inputs also regressed.** With a low root prediction (`read_low`) on x86-64 at width 31, the median and P95 ratios were 2.321 and 2.119. Even the unconditional correction had a median ratio of 2.008. On ARM64 the largest slowdown for `lifted` was the same workload at width 1,021, with ratios of 1.189 and 1.201. In both cases `lifted` was slower on both metrics in all 12 rounds and matched the control's output fingerprint. A [follow-up experiment](prior-cost.md) isolated the cost of dividing very small weights and checked when the numerator can safely become zero.

## Workloads and Timing

The [Rust example](../../../crates/bench/examples/prior_extremes.rs) fixes widths at 2, 31, and 1,021. Normal rows use strength one. Sharp rows use 96 and reduce the last prior to `1e-4` before normalization. Tail rows use 750, a leading prior of `1e-35`, and scores of zero followed by negative ones. The shape names describe inputs. Whether a calculation needs the exceptional path depends on the scores and priors it actually reads.

| Case | Work per Call |
| --- | --- |
| `dense` | Write the improved policy to a reusable vector. |
| `critic` | Write the policy and evaluate a separate critic. The tail input pays `1e300` on the second action. |
| `sampled` | Read a sampled outcome with one visit per slot, its recorded probabilities, and the same update. Return a value and cost. |
| `packet` | Allocate eight visits over known edges with different counts. Reuse the allocator and output vector. |
| `read_high`, `read_low` | Read the improved policy from a fixed one-step tree, including output allocation. The root prediction is +100 or −100. The initial search covers the larger of two actions and the integer square root of the width. At width two only the high case runs because both actions have values. |
| `pair_search` | At width two, reset statistics and run 32 single visits on a cached binary root. The default search uses its own standardized scale. The three inputs change priors and payoffs. |

The initial check and calibration warm each case. Calibration doubles the call count until a block takes at least 0.5 ms or reaches `2^19` calls. Each process times 21 blocks at the resulting count. The median and P95 are the 11th and 20th sorted block means in nanoseconds per call. These figures exclude compilation, startup, input generation, and the first call. They describe warm throughput. They cannot estimate the P95 of individual requests or the cost of a first request.

Every case checks an output fingerprint before and after timing. The dense, critic, and sampled paths also compare policy fingerprints. The packet and search checks cover allocation and visit counts. All 12 rounds matched within each build. The two platforms matched for every build and case. The two corrected builds agreed throughout. Compared with the control, exactly ten fingerprints changed on each machine, all for tail inputs. They were the dense, critic, and sampled cases at every width, plus the two-action high prediction.

## Reproduce

Run the current benchmark and the focused checks from the repository root.

```sh
cargo build --offline --release -p arbolearn-bench --example prior_extremes
target/release/examples/prior_extremes > target/priors.csv
cargo test --offline --release --lib --no-default-features --features search -- \
  a_representable_tail_survives_before_the_critic_reads_it \
  both_unvisited_and_visited_tails_keep_the_same_mass
```

The three probes on standard error should report about `1.90168496e-256`, `4.94065646e-324`, and `7.09945017e-294`. The control returned zero in all three. The benchmark writes timings, call counts, rates, and fingerprints to standard output.

Compare the 54 fingerprints with the recorded `lifted` run. Both recorded platforms agreed, so one reference suffices. A mismatch calls for inspecting the inputs and outputs. Exact bits can depend on the math library.

```sh
python3 - <<'PY'
import csv

def key(row):
    return row["case"], row["width"], row["shape"]

with open("docs/performance/regression/priors.csv") as stream:
    expected = {key(r): r["fingerprint"] for r in csv.DictReader(stream)
                if r["build"] == "lifted" and r["platform"] == "aarch64"}
with open("target/priors.csv") as stream:
    actual = {key(r): r["fingerprint"] for r in csv.DictReader(stream)}
assert len(actual) == len(expected) == 54
assert actual == expected, sorted(k for k in expected if actual.get(k) != expected[k])
PY
```

The original comparison ran on 2026-12-26 UTC with Rust 1.100.1. We built each version once in an isolated copy of the `mcts` package with its default features. The temporary manifest ended before the development dependencies and declared an empty workspace. The build command was `cargo build --offline --release --example prior_extremes`. We disabled incremental compilation and left release settings and compiler flags at their defaults. The ARM64 build used two jobs on CPUs 0 and 1 at nice level 12. The x86-64 build used three jobs on CPUs 0, 1, and 2 at nice level 8.

All builds finished before the timing runs. Each run started a fresh process on CPU 2 at normal priority. With `C` for control, `D` for direct, and `L` for lifted, we ran `CDL LDC DLC CLD LCD DCL` twice per host. The checked-in example moved to `arbolearn-bench` and now propagates errors. For new comparisons, use that same example and build settings on both revisions. A change of package or compiler can affect absolute times.

Check the recorded fingerprints and recompute the summary with the Python standard library.

```sh
python3 - <<'PY'
import csv
from statistics import geometric_mean, median

with open("docs/performance/regression/priors.csv") as stream:
    rows = {(r["platform"], r["case"], r["width"], r["shape"], r["build"]): r
            for r in csv.DictReader(stream)}
assert len(rows) == 324
def fingerprint(key, build):
    return rows[key + (build,)]["fingerprint"]

for host in ("aarch64", "x86_64"):
    for tail in (False, True):
        group = [k[:4] for k in rows if k[0] == host and (k[3] == "tail") == tail and k[4] == "control"]
        assert all(fingerprint(k, "direct") == fingerprint(k, "lifted") for k in group)
        changed = sum(fingerprint(k, "control") != fingerprint(k, "lifted") for k in group)
        assert changed == (10 if tail else 0)
        for build in ("direct", "lifted"):
            values = []
            for metric, reverse in [("median_ns", False), ("p95_ns", False), ("median_ns", True)]:
                a, b = ("control", build) if reverse else (build, "control")
                ratios = [median(float(rows[k + (a,)][f"{metric}_{i}"]) /
                                 float(rows[k + (b,)][f"{metric}_{i}"]) for i in range(1, 13))
                          for k in group]
                values.append(f"{geometric_mean(ratios):.3f}")
            print(host, len(group), build, *values)
PY
```
