# Replaying Signed Pairs

Run from the repository root, with the Python standard library (3.11 or later) and rustc (measured with 1.101.0). Keep stream files outside Git. The [proof check](certificate.md#complete-verification) is separate. There is no model, GPU, or external data dependency. The short regression also runs in `scripts/test/parallel`.

```sh
set -eu
d=crates/bench/compare/compute/parallel/feedback/batch/coupled
python3 -BS "$d/test_coupled.py"
python3 -BS "$d/moments.py"
python3 -BS "$d/sparse.py"
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/joint.XXXXXXXX")
python3 -BS "$d/build.py" "$work/host"
python3 -BS "$d/streams.py" "$work/data"
"$work/host/check" <"$work/data/jobs" >"$work/data/rust"
python3 -BS "$d/streams.py" "$work/data" --check "$work/data/rust"
(cd "$work" && sha256sum host/sources.sha256 data/jobs data/expected data/rust)
```

Each record starts with the seed, K, floor, ceiling, and menu width. The arrays of prior counts, student scores, and teacher scores follow in slot order. In the answer every word is a little-endian u64. Read D, D menu indices, the four-word generator state, K ordered pairs of **paid** indices, a second state, the number of updates, that many triples (positive index, negative index, f64 bits of mass), then a third state. The [interpreter](interpret.py) handles individual ranks in order and checks the magnitude against exact fractions. The [Rust worker](check.rs) also tests rejected inputs, prior restoration, and an ordinary posterior finish.

For HW1 install the `aarch64-unknown-linux-gnu` Rust target and pass `--arm "$linker"` to the same build script with a new destination and a target linker. Run the second `check` binary there on the same `jobs` file and return stdout for `--check`. Both CPU results and `expected` had the last hash below.

| SHA-256 | Input |
|---|---|
| `cb66a94af513d04fbaac75cd4ca3db76b85fe0ac68ddb45d3568db1d3d2e08c4` | host/sources.sha256 |
| `61d8c3cbd56693ba0b737f18cb6bc647904ad8ebba656d642e17f1818e4896db` | data/jobs |
| `bf99f3a6299c9bcbd3e92c1784ff2441d325737103ec29ccdbf97b11db4f2ee4` | data/rust |

## Resource Cost

The two builds took 45.28 s together, up to 435 MiB RSS. On HW4 writing and checking the stream including the worker took 11.79 s. The replay on HW1 took 0.147 s for the worker and 9.40 s including transfer and comparison. A second interpreter pass including the exact relative error diagnostic took 12.06 s. The [moment substitution](moments.py) took 3.93 s. The [enumeration](sparse.py) with sign compression took 76.36 s and 72.56 s before and after lint cleanup. Both runs have the [same counts](README.md). These are verification costs, including file formats and test assertions.
