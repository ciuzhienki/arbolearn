# Recompute the Two Gradients

Use Python 3.11 or later and Rust 1.101.0, edition 2024. No package download, model, archived random inputs or device is needed. Run the short test also through `scripts/test/parallel`. Keep generated streams outside Git. The two test workers write headerless little-endian f64 in the packet order and report their errors to standard error.

```sh
set -eu
d=$PWD/crates/bench/compare/compute/parallel/feedback/batch
python3 -BS "$d/test_batch.py"
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/ordered.XXXXXXXX")
python3 -BS "$d/verify.py" --packets "$out/packets"
python3 -BS "$d/law.py"
python3 -BS "$d/check_order.py" --packets "$out/ordered"
python3 -BS "$d/guide/build.py" "$out/original" --previous
python3 -BS "$out/original/${d#"$PWD/"}"/stage.py "$out/host"
"$out/host/check" <"$out/packets" >"$out/pairs.out"
"$out/host/check" linear <"$out/ordered" >"$out/linear.out"
(cd "$out" && sha256sum packets ordered pairs.out linear.out host/inputs.sha256)
```

The export restores the pre-index Rust inventory in a new tree. To exercise current code instead, run the original command with `"$d/stage.py"`. After the index change the two output digests matched and the source digest changed. The original two workers read identical Rust sources. See the inventory for the SHA-256 of every input. The grid and arithmetic checks had the following SHA-256 values, in command order.

```text
b79dbe4a59324dd932638ece3bcba17b51d80d7a1482bff61cafc6b334ff2b12
1542a4c00f01ec463968b252061862107f45b60bc8d68d96aae424101c394144
46c88715ee7ff3281d385f8273441f3956d481b1f72f604978fb848d8140b6e0
e72cfda385c40fa460923e39e844bfb999a02d141c2b41fb004848f6b5bc5836
687e6dd8d26f4e52c891cc8779b5434463c6044c6f80d68b8140b4ccbc118e7f
```

To repeat across hosts, run the worker commands on each machine on the same two packet files and compare output bytes. For cross compilation install the `aarch64-unknown-linux-gnu` Rust target and use `stage.py "$out/arm" --arm "$linker"` with a target GCC driver. The original check used Zig CC targeting `aarch64-linux-gnu.2.31`, omitting the unsupported linker argument `-Wl,-O1`. Only the worker and two hashed input streams went to the other host. They were verified on receipt. Results returned with checksums.

Elapsed times on HW4 were 36.72 s for rational enumeration of the first grid, 93.01 s for the separate feature and interval check, and 176.24 s for the ordered grid. Combined user CPU time was about 287 s. The initial symmetric worker including compilation and execution took 22.51 s locally and 26.90 s with cross compilation and transfer. The combined worker took 30.17 s and 33.28 s respectively. Those are verification costs. The grids use small menus and stress integer boundaries. A comparison of throughput needs separate workloads.
