# Reproduce the Scored Draws

## Ordinary Checks

Use the repository root. The example needs no optional backend or research data.

```bash
cargo run --locked --offline --example posterior
cargo test --locked --offline --example posterior
cargo test --locked --offline --no-default-features --example posterior
scripts/test/parallel
```

The last command includes [the independent endpoint chain](oracle/README.md), [the pilot calculations](discovery/README.md), and a [comparison](crosscheck.py) to every branch mass on seven small menus. In the recorded check 614 retained words and 1,766 joint masses agreed exactly. On 271 orders the maximum absolute difference in conditional values was below 1.12 × 10⁻¹⁶. These tests re-create their fixtures.

## Read the Archive

Run `python3 -EsB scripts/data fetch --group compute-endpoints --requires` to import the three attachments. The [catalog](../../../../measurements/README.md) records the names. The earlier [Go scores](../conditioning/reproduce.md) and [Stations weights](../neural/training.md) are required for a numerical replay.

```bash
python3 -EsB scripts/data verify --group compute-endpoints --requires
scripts/test/compute endpoints
```

The reviewer [checks](receipts.py) every pass, reproduces all [four tables](../../../../measurements/samples.md) (`tables/matrix.tsv`), and runs the original 196 jobs. It checks every non-clock field against the recorded summaries, including the per-pass digest over value bits and scored draws. The worker checks all returned scores and all equalities on the same paths individually before saving the summaries. The archive does not contain a separate trace of every individual action.

Use the original Linux x86-64 floating-point environment for this strict replay. Different vector instructions, numerical libraries, and compilers may change low bits. The two architecture tests below cover the integer sampler with synthetic inputs and the separate linear backup. They do not cover trained network output on Arm.

## Collect Again

Start with the two earlier groups in the offline cache. To use freshly prepared files instead, supply the matching [network](../neural/training.md) and the [board records](../conditioning/reproduce.md) directly to `capture.py`. The original weights and input manifests are verified. A new model, new boards, or edited program need their own provenance and results.

```bash
set -euo pipefail
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/endpoints.XXXXXXXX")
echo "$w"
p=bench/compare/compute/parallel
python3 -BS scripts/measurements.py sources --study compute-endpoints --output "$w/source"
python3 -EsB scripts/data extract --group compute-conditioning --group compute-neural "$w/data"
cd "$w/source"
d=$p/endpoints
sha256sum --strict --quiet -c "$d/sources.sha256" "$d/library.sha256"
inputs=(--boards "$w/data/$p/conditioning/records" --weights "$w/data/$p/neural/records/stations.f32")
for part in validation tests; do
  options=()
  if [[ $part == tests ]]; then options+=(--tests); fi
  nice -n 15 taskset -c 4 python3 -BS "$d/capture.py" --records "$w/new" "${inputs[@]}" "${options[@]}"
done
python3 -BS "$d/review.py" --records "$w/new" --output "$w/results"
```

Change CPU 4 to one available logical CPU. Fresh timings belong in a new directory. The original worker used Rust 1.101.0, AVX2, FMA, one code generation unit, level 3 optimization, and overflow checks on [HW4](../../../../measurements/hardware.md). Python 3.11.18 generated the [schedule](experiment.py) and [statistics](analyze.py). The three [keys](../../../../measurements/samples.md) (`reveal.txt`) open the [precommitted digests](commitments.sha256) in validation, A, B order.

The purpose strings for block b are `map-{b}` and `order-{b}-{arm}`. Sort the four named workloads by ascending order key. Request tapes use `{tape}-{b}-{j}` with `j = 0` for warmup or `1` for measurement. Tape names are `online`, `loose`, and `boards`. Lookup shares the online tape. Full inputs comprise 49 map keys and 294 distinct tape keys. The validation block checks correctness only. The [loss intervals](../../../../measurements/samples.md) (`tables/accuracy.tsv`) restart `random.Random(20261231)` for each pair and use `choices(differences, k=24)` 8,192 times. A negative largest difference means every block improved.

## Check Two CPUs

Run this on each target in the measured source tree. The original AArch64 build used Zig 0.17.1 to link against GNU/Linux with glibc 2.31 as its target. Run the binary on the actual CPU. Compiler and linker changes can change the executable digest.

```bash
d=crates/bench/compare/compute/parallel/endpoints
out=$(mktemp -d)
flags=(--edition=2024 -Dwarnings -O -Coverflow-checks=yes -Cstrip=symbols)
rustc "${flags[@]}" --crate-name arbolearn --crate-type rlib src/lib.rs -o "$out/libarbolearn.rlib"
rustc "${flags[@]}" --extern "arbolearn=$out/libarbolearn.rlib" "$d/portable.rs" -o "$out/tester"
python3 -BS "$d/portable.py" --binary "$out/tester"
```

Both [receipts](../../../../measurements/samples.md) (`portable.tsv`) match the one archived output. The [test](portable.rs) generates 320 packets with up to 513 labels and 1,280 action draws. It compares the paid indices, endpoints, value bits, sampled actions, scores, and final RNG states. The inputs include prior sums and multipliers at the 64-bit limit. The local replay checks one architecture against the saved bytes.
