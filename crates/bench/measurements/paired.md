# Repeating CPU Studies with an Arm Host

Use the [collector](../../../scripts/bench/paired) from the repository root after preparing the [test data and Git history](README.md#test-data). Supply a trusted Linux host with an AArch64 CPU and noninteractive SSH. Set `ARM_HOST` to its SSH name. Both machines need Bash, Python, GNU tools including `taskset`, `tar` and `sha256sum`. The local Python needs tar extraction filters. Choose available logical CPUs. Some frozen programs choose their own affinity. These examples use CPU 4 on x86-64 and CPU 2 on AArch64.

```sh
CPU=4 ARM_CPU=2 scripts/bench/paired opening "$ARM_HOST"
CPU=4 ARM_CPU=2 scripts/bench/paired sweep "$ARM_HOST"
```

Each invocation restores and checks a fresh source tree. Only the prepared worker, inputs, and supporting files travel to the second machine. SHA-256 lists accompany the outgoing packet and the records. The worker uses a private temporary directory and removes it on shell exit. The local directory printed at startup keeps the build, packet, and results. Inspect the exit status before using any records. A failed worker can still return partial data.

Use Rust 1.101.0, the cached dependencies, the `aarch64-unknown-linux-gnu` target, Zig and `cargo-zigbuild` for the cross builds. [System](../compare/compute/system/reproduce.md) and its follow-ups also use the Burn sources. `opening` builds natively and requires `rustup` on the Arm host. With no matching installation it downloads a minimal 1.101.0 toolchain into the temporary directory. Install it beforehand to run without that download.

## What Repeated

The times below are rounded seconds for planning on [HW4 and HW1](hardware.md). Where builds and execution ran in stages the costs are separate. Some work overlapped other runs. Performance ratios use the study's observations. The checks preserve the original stopping rules, including cases with a successful process exit and an unsuccessful proposal.

| Study | Seconds | Outcome |
|---|---:|---|
| `sweep` | 129 | 36 paired solutions and 2,052 timing triples. Replace and Dense each missed a gate at four on both hosts |
| `portable` | 304 | Two probes and 16 runs. Twelve stable cells, no eligible candidate |
| `changes` | 73 + 15 | 90 preflight and 108 A checks. Both contracts failed A. B remained closed |
| `system` | 791 + 814 + 840 | Native calibration, cross build, completion, and checks on eight panels |
| `guarded` | 1,109 + 231 | 16,640 decisions agreed. The primary mixture against the fixed baseline remained unresolved on both hosts |
| `churn` | 464 + 167 | 84 fresh seeds after a separate failed registration |
| `clock` | 110 + 953 | All 16,384 pools and fixed work matched. The timing condition failed again |
| `opening` | 305 | New joined tables, including the switch and both game panels |

### Reading the Costs

For `system`, reference time divided by candidate time was 1.3874 to 1.9503 for 24 cursor comparisons. This range does not cover the other twelve references. For example, one x86-64 direct comparison gave 0.9380. For `guarded`, the corresponding mix ratios against static were 0.9755 on x86-64 and 0.9612 on Arm. There was one severe x86-64 slowdown. `churn` first stopped on CPU pressure in B after 968 s of staging and 104 s of execution. That closed the sequence. A separate registration generated and committed new seeds in the disposable copy before building. The ratio against the selected fixed arm was 1.0328 on Switch and 0.9419 on Unique. Keep the fixed choices available.

For `clock`, a [separate reader](../compare/compute/width/clock/fresh.py) evaluates the paired time gaps after the original reader checks every decision. The mean times were 184.26, 210.18, 213.45, and 225.97 µs for fixed 32, protected, fixed 36, and fixed 38. The protected method was faster than the lower endpoint of the intended 36 to 38 interval. Its [quality and severe-loss problems](../compare/compute/width/clock/README.md#three-reasons-the-claim-failed) persist on these same pools.

### Opening

The command collects Arm, x86 and switch observations, then runs the original reviewer on a separate joined copy. To stage them manually, use `python3 -BS scripts/measurements.py repeat opening --part arm --records DIRECTORY` on Arm. Collect `x86` and `switch` under the same layout on x86-64. After transferring the `arm` subdirectory, use `--part review`. Each collection needs its own unused subdirectory. Inspect `results/summary.tsv`, `matrix.tsv` and `costs.tsv`.

The table gives revised time divided by reference time for two collections on the same pair of machines. The first used the separate commands. An initial attempt at the combined launcher completed Arm then lost the local linker path. The repaired launcher inherited the build environment and collected both sides again. The incomplete run contributed no timings.

| Workload | Separate | Combined |
|---|---:|---:|
| x86-64 synthetic | 0.8352 | 0.8409 |
| x86-64 games | 0.9169 | 0.9120 |
| x86-64 switch | 0.9218 | 0.9095 |
| Arm synthetic | 0.8434 | 0.8449 |
| Arm matches | 0.9454 | 0.9417 |

Both same-library controls passed twice. The slowest x86-64 synthetic case was case 11 both times. Its ratio moved from 1.0155 to 1.0324, missing the [1.03 limit](../compare/compute/width/opening/review.py) on the second run. Keep this failure with the game results. Repetition on the same inputs tests stability under current conditions. It supplies no new task family.
