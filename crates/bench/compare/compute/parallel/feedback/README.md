# A Signed Label That Tracks the Student

For a fixed teacher, a finite action menu, and a student known **before** requesting scores, estimate the forward cross-entropy gradient in logits. Use the same paid lists as the [exact posterior sampler](../../../../../../examples/posterior/sampler.rs). The [pair correction](pairs.md) is unbiased in real arithmetic, needs no extra teacher calls, and has zero noise when the student agrees with the teacher. See the sharp uniform constants for [squared label error](sharp.md) and [bounded feature gradients](features.md). Use `student − label` as a gradient and detach the label. Negative entries make it unsuitable for choosing actions.

In the [sparse variant](batch/README.md), both roles can supply scores only on requested slots. [Fixed floors](fixed.md) have the same sharp constants for any K ≥ 2. A [balanced matching or triangle](graph.md) can reduce the number of interacting lists. A different [ordered kernel](batch/ordered.md) permits deterministic linear work at fixed score bounds. Use the [separate verification](batch/reproduce.md) for these prototypes.

With the [joint reply](batch/coupled/README.md), even K lists suffice for at most K backward slots, with both sharp constants. The [unsigned mass bound](batch/coupled/certificate.md) has two independent exact polynomial checks.

The [four-row training study](batch/coupled/learn/README.md) measures policy losses, actual move changes, and fit times on 256 new games. A separate [order-only gradient](batch/erase/README.md) gives a smaller interface for replaying derivatives from the same queries. Neither result warrants a new training default.

The [training study](training/results.md) found strong reductions in label error. No task passed both training screens. The [cost accounting](costs.md) includes query and cache sensitivity. Keep the existing examples and search defaults. See the [other estimators](proof.md), [learning assumptions](learning.md), [order integration](integration/orders.md), and [related work](training/related.md).

With [a single list](one.md), splitting at a stopping time and integrating [the discovery order](integration/one_order.md) gives a quadratic-time estimator. The best uniform constant on two actions is sharp. A separate [set estimator](integration/sets.md) integrates even the order at exponential cost. Use the latter for small-menu reference checks. With [neither normalizer](batch/single/README.md), one list still suffices for a sparse gradient. The general guarantee is weaker.

## Offline Mathematical Checks

From the repository root with Python 3.11 or newer, run the first command for the small ordinary test. The last three are slower exhaustive checks. None needs the training records, a model, or a network connection.

```sh
d=crates/bench/compare/compute/parallel/feedback
python3 -BS "$d/checks/test_oracle.py"
python3 -BS "$d/checks/test_one.py"
python3 -BS "$d/batch/test_batch.py"
python3 -BS "$d/checks/fixed.py"
python3 -BS "$d/oracle.py"
python3 -BS "$d/checks/sharp.py"
python3 -BS "$d/features.py"
```

The [small oracle](oracle.py) solves for absorption on complete tickets and compares the [independent recurrence](checks/independent.py). Forty menus cover 37,161 compressed histories. The [build](build.py) checks the Rust calculations against 120 packets with 2,688 coordinates. The maximum absolute difference was 4.45e−15 or less. The [joint-law enumeration](checks/sharp.py) checks the rational inequalities in 17,714 cases of two to four labels. It also approaches the lower bound from finite examples. The [feature check](features.py) covers 1,795 additional menus. For 1,539 of them it reconstructs both acceptance events on every discovery order before comparing moments. These checks complement the proofs.

### Repeat the Comparisons

The [protocol](protocol.md) fixes the selection rules and seed commitments. The local study attachment includes the revealed keys in `seeds.txt`. Keep them and the raw panels outside Git. These commands use the original local path. Set `keys` to the extracted seed file when using another location. The commands use Linux, `rustc` with the 2024 edition, Python, and the [Airfoil data](../../../representation/tabular/README.md). Supply a local path to the verified file or use the optional download below. The download obtains all three UCI inputs.

```sh
set -eu
d=$PWD/crates/bench/compare/compute/parallel/feedback
keys=$PWD/archives/lab/renew/feedback/seeds.txt
mkdir -p archives/lab
out=$(mktemp -d "$PWD/archives/lab/feedback.XXXXXXXX")
bash "$d/../../../representation/tabular/fetch.sh" "$out/uci"
air="$out/uci/airfoil_self_noise.dat"
python3 -BS "$d/batch/guide/build.py" "$out/original" --previous
python3 -BS "$out/original/${d#"$PWD/"}"/build.py "$out/v1"
while read -r panel seed; do
  printf '%s\n' "$seed" >"$out/$panel.seed"
  if test "$panel" = cost; then continue; fi
  python3 -BS "$d/schedule.py" "$out/panels" "$panel" \
    --worker "$out/v1/study" --airfoil "$air" --key "$out/$panel.seed" --jobs 2
done <"$keys"
python3 -BS "$d/review.py" "$out/panels" "$out/results"
python3 -BS "$d/timing.py" prepare "$out/panels" "$out/cost.seed" "$out/timing"
(cd "$out" && sha256sum --strict -c "$d/reference.sha256")
python3 -BS "$d/training/replay.py" "$out/panels" "$out/results/comparisons.tsv"
```

The review reconstructs every job and both selections. It exports the 42 paired tests and a separate table of methods, checkpoints, and metrics. The last two commands are strict checks on the original build inputs, selections, comparisons, timing schedule, and eight non-clock digests. [Replay](training/replay.py) recomputes intervals and decisions using exact rational arithmetic on the reported binary values. A different compiler or math library can change numerical fingerprints. Preserve any differences. An optional independent check with NumPy and SciPy refits by pivoted QR and evaluates each final learner.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B "$d/training/refit.py" "$out/panels" "$out/v1/study" "$air"
```

For a timing run choose one available logical CPU, hold it fixed, and keep the output directory new. To repeat on a second host, use the same jobs and Airfoil file and a native build there. The build also accepts `--arm LINKER` for a GNU-compatible AArch64 linker with the Rust Linux GNU target installed. Keep that executable, the jobs, and the verified input together on the worker. Return the raw rows to the original host for review.

```sh
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
t=$out/timing
taskset -c "$cpu" "$out/v1/study" "$air" <"$t/jobs" >"$t/native.tsv"
python3 -BS "$d/timing.py" review "$t/jobs" "$t/native.tsv" "$t/native"
```

### Provenance

The runs used Rust 1.101.0 and LLVM 23.1.8. The platforms were Linux on x86-64 for HW4 and `Neoverse N1` for HW1. The native executable had SHA-256 `01a3a6fa804b223a777af7fe8f848d8631412ac656f42882084bbea3b8aa8b49` and the Arm executable `c6024e460353fe9e1156b926f6490985f7663129ca208848927a94577375bb1f`. See [reference hashes](reference.sha256). The 26,250 timing rows on each host matched outside column 18, including warm-up and repeated answers.

The native build and development took 85.19 s, validation 23.08 s and both unseen panels 115.95 s, about 388.2 CPU seconds combined. The peak process RSS was 776,064 KiB during build and development, at most 29,048 KiB during validation and confirmation. The full review took 13.19 s. The QR check initially stopped at a text versus byte input error. Correcting the Python pipe made all 1,428 checks pass in 34.00 s without retraining. Raw panels, timing records, full build inventories and process logs stay in private scratch storage outside Git.
