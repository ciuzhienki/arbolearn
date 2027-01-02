# Reproduce the T4 Study

The [study summary](../README.md) distinguishes the historical measurements, new validation, and fresh process comparisons. The [accuracy experiment](../reproduce.md) has its own inputs. These are optional, separate from the normal offline tests.

## Review Recorded Results

Set `t4` to the local study archive. Each folder below contains an extracted `results` directory and the original receipt. Development uses `dev2/out.tgz`, validation `screen/out.tgz`, A `confirm-a/out.tgz`, C `recovery/receipts/records.tgz`, and its library diagnostic `aligned/receipts/records.tgz`. Keep the original filenames inside the archives. The [receipt list](../confirm_review.py) pins all the returned archives. The code accepts only direct regular members and rejects unexpected, modified, or missing records. The original A seed file became inaccessible following a restart. Its assignments and key digest are in the verified reports.

```sh
t=crates/bench/compare/training/turing
python3 -BS "$t/audit.py" "$t4" --aligned
python3 -BS "$t/confirm_review.py" "$t4/confirm-a/results" a --archive "$t4/confirm-a/out.tgz"
python3 -BS "$t/confirm_review.py" "$t4/recovery/results" c --archive "$t4/recovery/receipts/records.tgz"
python3 -BS "$t/confirm_review.py" "$t4/aligned/results" aligned --archive "$t4/aligned/receipts/records.tgz"
python3 -BS "$t/ranks.py" "$t4/confirm-a/results"
python3 -B "$t/reference.py" "$t4/screen/results/trace.json"
```

The last command needs NumPy. The other readers use the Python standard library. [audit.py](../audit.py) checks all measured steps, reported loss and legal score tolerances, decisions, loaded matrix library filenames, and input identities. It verifies the validation control choice. For the two confirmation samples and the diagnostic it compares the floating-point summaries with [a separate calculation](../ranks.py) using rational block ratios and high-precision roots. To review just the original experiment omit `--aligned`.

### Run a New Experiment

Use Rust 1.101.0, the locked Rust workspace for the learner, Python 3.13 in a fresh environment, and a CUDA driver supporting the [Python packages](../runtime.lock). Reserve four logical host CPUs and one T4 with 15 GiB. Keep both GPU workers on the same device and preserve two host CPUs per worker. The studies use fresh isolated build directories. Installing dependencies is a separate online step. Use the populated Cargo cache with `CARGO_NET_OFFLINE=true` for subsequent disconnected builds.

Run the following from the root of a [copy made before the crate split](../../../../measurements/README.md#test-data). Select one of `development`, `validation`, or `confirmation`. The [exporter](../stage.py) checks all required sources and restores the precise benchmark configuration in a new directory, leaving current library and test code in place. Save seed files privately and record their SHA-256 digests before running. Never reuse a validation seed for confirmation.

```bash
set -euo pipefail
t=crates/bench/compare/training/turing
phase=confirmation
trial=$(mktemp -d)
python -m pip install --only-binary=:all: -r "$t/runtime.lock"
python -BS "$t/stage.py" "$trial/tree" --phase "$phase"
head -c 32 /dev/urandom > "$trial/panel.seed"
sha256sum "$trial/panel.seed"
export CUDA_VISIBLE_DEVICES=0
case "$phase" in
    development) script=panel; extra=() ;;
    validation) script=screen; extra=(--key "$trial/panel.seed") ;;
    confirmation) script=confirm; extra=(--key "$trial/panel.seed") ;;
esac
repo=$PWD
(
    cd "$trial/tree"
    bash "$repo/$t/runtime.sh" "$trial/lib" python -B "$t/$script.py" \
        "$trial/results" "$trial/target" "${extra[@]}"
)
if [[ $phase == confirmation ]]; then
    python -BS "$t/confirm_review.py" "$trial/results" a --key "$trial/panel.seed" --fresh
    python -BS "$t/ranks.py" "$trial/results"
fi
```

For new results the reader's `a` label selects a panel name. `--fresh` bypasses the original seed commitment only. It still checks the measured seed hash, all assignments, binaries, order, and timing blocks. The read-only archive mode requires the exact original receipt. The original development and validation scripts include deliberate numerical stress cases. Inspect their [full verification](validation.md), including the expected failure with native powers.

### Libraries and Transfer

The [launcher](../runtime.sh) uses a private directory to resolve both generic names to the desired CUDA 12 files. Keep any required driver directories on the original loader path. It prints the two digests. Inspect `starts[].cuda_libs` in each measured task for the actual names. A matching major suffix cannot by itself guarantee equal library contents. Using the pinned packages without the aliases can reproduce the [mixed environment](../libraries.md) on a host that also provides unversioned CUDA 13 libraries.

For a transfer size limit use [capsule.py](../capsule.py) with a local source tarball for its pinned public commit. `create ARCHIVE TREE OVERLAY` emits the missing or modified files, and `restore ARCHIVE OVERLAY NEW_TREE` verifies every byte before use. The public tarball only compresses a transfer. It is unnecessary when the measured tree can be copied in full. When a job fails keep the completed measurements and logs in a private archive, and follow the [interruption policy](recovery.md).
