# Reproduce the Othello Menu Check

## Offline Review

Use the frozen [source snapshot](source.sha256) and Python 3.11 or newer. The [archive](records.sha256) consists of 16 compressed outputs and one runtime record. Set `records` to that extracted directory. The [synthetic tests](test_study.py) can run separately. They exercise incomplete records, a passing trial, a missed primary gate, and unstable controls.

```sh
d=crates/bench/compare/compute/parallel/portable
sha256sum --quiet -c "$d/source.sha256"
python3 -BS "$d/test_study.py"
work=$(mktemp -d)
python3 -BS "$d/export.py" --records "$records" --out "$work/tables"
python3 -BS "$d/../startup.py" "$d" "$work/tables"
```

The [reader](study.py) checks the [registration](../../../../measurements/samples.md) (`started.json`), [binary records](../../../../measurements/samples.md) (`binaries.json`), [key commitments](../../../../measurements/samples.md) (`commitments.json`), [revealed keys](../../../../measurements/samples.md) (`reveals.json`), all raw files, and the sequence of jobs. It rebuilds the positions, expected support, and trial tables. Each table must match the checked copy byte for byte. The original planner source is part of the registration. Restore that snapshot for verification after any production change.

## Repeat the Timing

The original workstation used x86-64 Linux and Python 3.15.3. The target ran AArch64 Linux, [HW1](../../../../measurements/hardware.md), and Python 3.14.4. Use Rust 1.101.0 with the `aarch64-unknown-linux-gnu` standard library, GNU patch, and Zig 0.17.1. The [builder](prepare.py) targets glibc 2.31. Both CPU libraries reuse one core. The original library now has the physical name `arbolearn_device`. The candidate has `device_control`. Each executable links these two libraries in a different order.

The following example uses one Linux AArch64 host, starting at nice level zero. Select an available logical CPU. For a cross build, run only the two packet commands in parentheses on the target. Transfer the corresponding packet directory and return its `records` subdirectory each time. Do not transfer keys, library caches, or the source tree.

```sh
set -euo pipefail
d=crates/bench/compare/compute/parallel/portable
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/portable.XXXXXXXX")
python3 -BS "$d/prepare.py" libraries "$w/work"
python3 -BS "$d/prepare.py" link "$w/work"
python3 -BS "$d/study.py" probe "$w/work" "$w/check"
(cd "$w/check" && sha256sum -c packet.sha256 && taskset -c "${CPU:-2}" nice -n 15 python3 -BS runner.py probe)
python3 -BS "$d/study.py" fresh "$w/work" "$w/packet" "$w/check/records/runtime.json"
(cd "$w/packet" && sha256sum -c packet.sha256 && taskset -c "${CPU:-2}" nice -n 15 python3 -BS runner.py run)
python3 -BS "$d/study.py" review "$w/packet/records" --fresh "$w/tables"
```

The fresh mode requires the same [non-timing fingerprints](../../../../measurements/samples.md) (`checks.tsv`) and checks the new build identities. It writes tables to a new directory. A different compiler, CPU, or load can change timing outcomes. Investigate any difference in decisions or streams independently.

## Publication of the Original Trial

The original preflight at four public seeds passed in both link orders. Its [digests](../../../../measurements/samples.md) (`probe.tsv`) were bound to the registration before the single timed trial. The first publication command, `study.py finish RECORDS KEYS`, raised `TypeError` before opening the records. Its local argument parser shadows the global function named `finish`. The synthetic suite calls that function directly, so it missed the command-line error.

The frozen code and the 17 records were preserved. Publication called the original function directly and kept the exclusive output writes shown below. The regular `review` command then verified an independently extracted backup. Fresh mode on those same records produced identical tables. The timing trial ran once.

This is the recovery procedure for an unpublished registration only. Set `keys` to its private key file. Use the ordinary review commands above for this completed study.

```sh
python3 -BS - "$d" "$records" "$keys" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
import study

tables = study.finish(Path(sys.argv[2]), Path(sys.argv[3]))
for name, data in tables.items():
    with (study.HERE / name).open("xb") as output:
        output.write(data)
PY
```
