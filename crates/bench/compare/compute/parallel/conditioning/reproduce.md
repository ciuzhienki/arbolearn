# Replay Discovery Orders

Use the repository root. The [protocol](protocol.md), [key digests](commitments.sha256), and [scoring inventory](scoring.sha256) were fixed before collecting the five new batches. The [revealed keys](../../../../measurements/samples.md) (`reveal.txt`) follow validation, A0, A1, B0, and B1 in that order. The [loader](panels.py) copies the existing collector and its verified dependencies into a temporary directory with the new bindings. Evaluate [collection.sha256](collection.sha256) in that directory. The original board, gradient, and student studies keep their own inputs.

## No Archived Data

Use Python 3.11 or later with its standard library, GNU core utilities, and Rust with the 2024 edition. The first command runs all ordinary parallel tests. The remaining example is a focused substitute for just this directory.

```bash
scripts/test/parallel
d=crates/bench/compare/compute/parallel/conditioning
(
  set -eu
  w=$(mktemp -d)
  trap 'rm -rf -- "$w"' EXIT
  if [[ -d "$d/checks" ]]; then
    PYTHONPATH="$PWD/$d" python3 -BS -m unittest discover -s "$d/checks"
  fi
  for group in . exact cuts verification; do
    python3 -BS -m unittest discover -s "$d/$group"
  done
  for name in request reader cuts/check; do
    rustc --edition=2024 -Dwarnings -O -C overflow-checks=yes --test "$d/$name.rs" -o "$w/run"
    "$w/run" --test-threads=1
  done
)
```

[The ticket chain](verification/README.md) checks 118 orders with rational elimination. The two subset methods use positive recurrences and alternating sums respectively. [The Rust check](test_order.py) compares eight outputs on 138 generated packets. An additional Linux check sent the same generated input and a cross-compiled executable to an AArch64 CPU. It reproduced the x86-64 output byte for byte. This observation covers those examples only. No game data left the local host.

To reproduce that comparison, run this snippet on each target with Rust 1.101.0 and compare the digests. It uses no hardware measurements.

```bash
(
  cd crates/bench/compare/compute/parallel/conditioning
  python3 -BS - <<'PY'
import hashlib, subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from native import build, encode
from test_order import generated

with TemporaryDirectory() as folder:
    exe = Path(folder) / "reader"
    build(exe, flags=("-Cstrip=symbols",))
    data = "".join(encode(*case) + "\n" for case in generated()).encode()
    result = subprocess.check_output([exe], input=data)
    print(hashlib.sha256(data).hexdigest())
    print(hashlib.sha256(result).hexdigest())
PY
)
```

Expected input digest `c57427e19a1b00c8b860a23f237fc323c5cd937200209a1824f232bfd18200ac`. Expected output digest `1029c9a1ea2b37f69dd30d426e5a380a57415309500d51ae80775f9686a30476`.

## Offline Review

Import the candidate only when missing from the [cache](../../../../measurements/README.md). The group comprises five complete engine sessions and the compact reader clocks. An absent session fails the review. The [review entry](review.py) uses left-to-right addition only for the subset reference to preserve the historical Python 3.11 agreement table. Later runtimes can sum the same numbers differently. A direct Python 3.15 replay changed three maxima at the scale of 10⁻¹⁶. All other tables were identical.

```bash
python3 -EsB scripts/data fetch --group compute-conditioning
python3 -EsB scripts/data verify --group compute-conditioning
ARBOLEARN_REVIEW_JOBS=4 scripts/test/compute conditioning
```

The [opened-case review](checks/exceptions.py) also replays three selected extremes with rational arithmetic. The original [screen](../../../../measurements/samples.md) (`checks/exploration.tsv`), [order comparison](../../../../measurements/samples.md) (`order_screen.tsv`), and [scalar floor](../../../../measurements/samples.md) (`../gradients/bounded/floor.tsv`) use a separate earlier attachment. Run `scripts/test/compute gradients` with that group in the cache. The development script became `exploration.py` to avoid sharing a module name with the board engine. The development comparator counted every strict win. A difference of about 7 × 10⁻²¹ reversed one such count between Python and Rust. Preserve the earlier counts and use the predeclared tolerance on both new test panels.

## Fresh Service and Clocks

Use the [checkpoint and engine](../boards/reproduce.md#collect-a-new-run) with the same OpenCL configuration on one NVIDIA GPU. Set `KATAGO_MODEL` to the public b6c96 checkpoint. The measured run reused the matching tuning file from earlier calibration. Optionally set `KATAGO_TUNING` to an existing file for your board and hardware. Otherwise the launcher performs a new calibration. Check the CPU affinities in the [launcher](repeat.sh) first. The hardware run used cores 4 to 6 for the engine and core 5 for the host clocks at nice level 15.

```bash
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/discovery.XXXXXXXX")
ARBOLEARN_REVIEW_JOBS=4 bash crates/bench/compare/compute/parallel/conditioning/repeat.sh "$w"
```

Retain the entire new run under `$w`. Different devices, tuning, and timing can change the physical observations and the generated games. Read `$w/scores` for the resulting tables. Do not substitute fresh measurements into a historical archive.
