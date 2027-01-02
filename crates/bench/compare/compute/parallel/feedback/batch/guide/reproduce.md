# Reproduce the Integer Guide Comparisons

Use Python 3.11+ with the standard library, Git, and Rust 1.101.0 for the workers. The [application tests](../../../../../../../../tests/posterior_guide.rs) run under ordinary Cargo. The [standalone tests](verify.rs) enumerate all 97,656 length-zero through length-seven menus with counts from 0 through 4, all integer ranks, 128 bit lengths, and an adversarial prefix. They also check total skip counts. Keep all output in a new directory outside version control.

```sh
set -eu
d=$PWD/crates/bench/compare/compute/parallel/feedback/batch/guide
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/guide.XXXXXXXX")
cargo test --locked --offline --test posterior_guide --features search
rustc --edition=2024 -Dwarnings -O -Coverflow-checks=yes --test "$d/verify.rs" -o "$out/check"
"$out/check"
```

## Review Existing Records

The private lab directory for the [measured inputs](freeze.md) contains 18 records totaling 2,410,041 bytes in the [receipt](records.sha256). The [review](report.py) validates order, signatures, timing pairs and dimensions. It prints the pass criterion even for an unsuccessful timing result. The second calculation uses decimal arithmetic. The following commands also check the development comparisons and produce the full matrix.

```sh
records=$PWD/archives/lab/renew/guide
(cd "$records" && sha256sum --strict -c "$d/records.sha256")
python3 -BS "$d/lookup.py" "$records/lookup/x86.blocks" "$records/lookup/packet/records/arm"
for cpu in x86 arm; do
  python3 -BS "$d/report.py" development "$records/dev1/$cpu/blocks-pair"
done
old="$records/dev2"
python3 -BS "$d/boundary.py" "$old/x86/edges" --other "$old/arm/edge/records/edges"
python3 -BS "$d/boundary.py" "$old/arm/edge/records/edges" --other "$old/x86/edges"
for panel in validation a b; do
  p="$records/formal/$panel"
  python3 -BS "$d/report.py" "$panel" --seeds "$records/$panel.seed" >"$out/input"
  cmp "$out/input" "$p/arm/input"
  python3 -BS "$d/report.py" "$panel" "$p/local" --other "$p/arm/records/blocks"
  python3 -BS "$d/report.py" "$panel" "$p/arm/records/blocks" --other "$p/local"
  python3 -BS "$d/ranks.py" "$p/local" "$p/arm/records/blocks"
done
python3 -BS "$d/matrix.py" "$records/formal" >"$out/matrix"
```

### New Observations

The [builder](build.py) creates both libraries from this checkout. It restores the measured version in a copy, including the type inference used before the Rust 1.91 repair. Every Rust input is hashed. [ablations.py](ablations.py) also needs `rustfmt` and reproduces the earlier five-way builds. Use [these linker settings](../reproduce.md) with `--arm LINKER` on either builder to cross-compile. Hold one logical CPU fixed on each host (4 on HW4, 2 on HW1). Give both hosts the same files of decimal input seeds in the same order. Transfer only the workers and inputs and verify checksums at both ends.

```sh
python3 -BS "$d/build.py" "$out/current"
python3 -BS "$d/ablations.py" "$out/pilot"
rustc --edition=2024 -Dwarnings -O -Coverflow-checks=yes "$d/lookup.rs" \
  --extern arbolearn="$out/current/libbase.rlib" -o "$out/lookup"
cpu=4
taskset -c "$cpu" "$out/lookup" >"$out/lookup.blocks"
seq 41 44 | taskset -c "$cpu" "$out/pilot/pair" >"$out/pilot.blocks"
taskset -c "$cpu" "$out/current/pair" boundary >"$out/edges"
for panel in validation a b; do
  head -c 32 /dev/urandom >"$out/$panel.seed"
  sha256sum "$out/$panel.seed"
  mkdir -p "$out/formal/$panel/arm/records"
  python3 -BS "$d/report.py" "$panel" --fresh --seeds "$out/$panel.seed" >"$out/$panel.input"
done
```

Freeze these new inputs and the [analysis rule](plan.md) before timing. Run the next command for validation. Run it for A and B after passing validation. Store the second host's block output in `"$out/formal/$panel/arm/records/blocks"`. Use the review commands on the new files without testing the original record hashes or seed commitments.

```sh
panel=validation
taskset -c "$cpu" "$out/current/pair" <"$out/$panel.input" >"$out/formal/$panel/local"
```

The optional `python3 -B "$d/external.py" "$out/lookup.blocks"` comparison used NumPy 2.5.5 and SciPy 1.18.0. It checks against a second integer stream generator before calling the floating-point inverse. The lookup study took 54.2 s including builds and transfer, plus 8.3 s for this external check. Exploratory compilation of the ten libraries took 164.4 s elapsed. The first native link attempted before the last library was ready yielded no records. The two complete pilot runs took 37.9 and 31.8 s including the links and remote overhead. The cutover checks took 150.1 and 109.7 s. Validation, A and B overlapped across hosts and took 63.2, 193.6 and 191.5 s elapsed. Their execution times on HW1 were 38.7, 128.6 and 129.0 s.

### Earlier Learners

`python3 -BS "$d/build.py" "$out/before" --previous` exports the earlier Rust and feedback study inputs. Compile the learner or the conditional gradients from the exported tree to reproduce the inventories. Absolute source names can change worker binaries. For an exact comparison in the original checkout, passing `"--remap-path-prefix=$out/before=$PWD"` to both library and learner rustc invocations restored the original binary hash. Both gradient output files were byte-identical with or without the production guide on HW4.
