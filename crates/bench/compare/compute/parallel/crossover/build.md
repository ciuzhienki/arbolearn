# Reverse the Tracking Libraries

Use the [paired build](../tracking/build.md) in a restored study tree. Keep its two CUDA response files and their adjacent JSON records in the same trusted local cache. The [builder](build.py) verifies the three library digests, the argument list, the core dependency, and the recorded source roles. It checks the device tree before compiling a new library. Local response files contain paths and stay outside the archive.

Run from the repository root. Use the same private work directory `w` as the paired build.

```sh
p=crates/bench/compare/compute/parallel
python3 -BS "$p/crossover/build.py" --work "$w/ba" \
  --paired-rsp "$w/ab/paired.rsp" --identical-rsp "$w/aa/identical.rsp"
python3 -BS "$p/crossover/build.py" --work "$w/bb" \
  --paired-rsp "$w/ab/paired.rsp" --reverse-rsp "$w/ba/reverse.rsp"
"$w/ba/worker" --check < "$w/cells"
"$w/bb/worker" --check < "$w/cells"
```

A pair name records the source in each position. In clock rows `A` and `B` always denote physical positions. Position A imports `device_control` as `arbolearn_device`. Position B imports `arbolearn_device` as `device_variant`. The first command compiles the candidate once under the first name and keeps the second original library from the control pair. The second command links two existing candidate libraries. Both reuse the [same worker](../tracking/worker.rs), the same adapter, and the same compiler settings, including one code generation unit.

| Pair | Position A | Position B | Response File |
| --- | --- | --- | --- |
| AB | Original | Candidate | `ab/paired.rsp` |
| BA | Candidate | Original | `ba/reverse.rsp` |
| AA | Original | Original | `aa/identical.rsp` |
| BB | Candidate | Candidate | `bb/both.rsp` |

Remove `--check` to run on device zero with the [original input and output format](../tracking/build.md). A reversal changes the sign of a positional time ratio on a log scale when converting it to a fixed candidate versus original contrast. Identical pairs test position effects for each source. Swapping names cannot rule out interactions between code generation, prior device activity, and scheduling. Keep the two orders visible.
