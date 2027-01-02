# Replaying the CPU Menu Study

## Source and Binary Checks

Start from the repository root in the recorded study snapshot. Use Python 3.11 or newer, the project Rust toolchain, a C linker, GNU patch, and a Linux host. The [unit tests](test_review.py) need only Python. They use public synthetic keys and clocks and require no archive.

```sh
m=crates/bench/compare/compute/parallel/menus
python3 -BS "$m/test_review.py"
mkdir -p archives/lab
w=$(mktemp -d archives/lab/menus.XXXXXXXX)
python3 -BS "$m/build.py" --work "$w/work"
python3 -BS "$m/capture.py" check "$w/work"
```

The [builder](build.py) uses `rustc` directly. It compiles the common core and two CPU libraries once and links the same program in opposite orders. The two device builds share compiler settings and use the same core. A fresh build avoids trusting an earlier response file that might omit compiler settings. Keep compiler argument files private. Their paths are unnecessary for a fresh build.

The [original](../../../../../device/src/planner/decisions.rs) and [candidate](menu.patch) share all code except the small change to the validated mask path, two comment edits, and a unit test. Check both device trees with the [same digest procedure](../tracking/build.py). The builder applies the patch to a private copy only.

| Input | SHA-256 |
| --- | --- |
| Original tree | `d012524a079c976861a094b12aba8e4c5c1739371e2861ae8b1b34d814b69493` |
| Candidate tree | `761389b810b275723f2026fab038e3ba92026a3c53319274d7f6e962b8d1a6df` |
| Patch | `ba6c34cda52ab30d12dc90ae921e31236e62c24c81537365a8ba030925e77111` |

### Functional Checks

The standalone `check` command verifies library and program identities, runs both programs on fixed tests, and compares each against the Python menu generator for seeds 0, 1, 11, and the largest unsigned 64-bit integer. It needs no registration files and collects no timing panels.

The two programs differ in which implementation the client calls first. The physical names stay fixed. That saves two library builds but does not separate source effects from the compiler's choice of code layout. Both programs must pass the same checks.

- Run the public planner on all 17 observation types with scalar and batch calls. Compare the planner against the explicit old complement in double precision. For single precision the planner normalizes labels again, so check one planner against the other and both against scalar replay. Include both ordinary and compensated backups.
- Reverse the observation order within each menu. Exercise recommended actions, policy sampling, and the first mode. Compare complete random states even when the sampled action agrees by chance. Check the expected number of random draws directly for deterministic play with and without noise.
- Test all-zero priors, a single legal action, terminal successors, and repeated decisions with a chance successor. Place adjacent large priors across a two-action cutoff. Include prior and weighted targets. Test an empty menu, duplicate slots, a missing slot, an invalid slot or state, and a terminal row in a batch. Require the failing row index and unchanged lane streams in both row orders. These cases include zero, tiny, and ordinary noise levels.
- Use `"$w/work/ab" --shapes 11` to print the support fingerprints for a public input. The [independent reconstruction](cases.py) reads the table seed, legal support, zero slot, and supplied action set. The probe hashes values in their original slot order. Cross-process fingerprints are compact checks. Each process compares complete outputs in memory.

## Collection and Review

Run a new registration only on a copy without existing registration files. The [protocol](protocol.md) defines the panel order and decision rules. Choose one available logical CPU and record any competing tasks. All children inherit that affinity and priority. The example uses CPU zero.

```sh
python3 -BS "$m/capture.py" freeze "$w/keys" --work "$w/work"
taskset -c 0 nice -n 15 python3 -BS "$m/capture.py" run "$w/work" "$w/records" --record --keys "$w/keys"
python3 -BS "$m/review.py" --records "$w/records" --out "$w/tables"
```

A complete set contains 16 compressed files and `runtime.json`. Keep raw records in a separate verified backup outside Git. Include the published key list, binary and source identities, small tables, and a group digest in the study snapshot. Never replace a failed process with a fresh run on the same keys. The exclusive `started.json` survives a failure. Keep `incomplete.json` and any partial streams private. They can contain diagnostics and local paths. For a completed registration copy all six new tables from `$w/tables` into the study directory without overwriting existing files. Run the offline check before registering the dataset.

For an offline check of existing results, set `records` to the extracted directory. The reader checks every raw digest, input, process identity, and time order. It rebuilds all summary tables and checks them byte for byte. It rejects incomplete input.

```sh
python3 -BS "$m/review.py" --records "$records"
```

For a timing repeat on the revealed inputs, use a new private build and fresh directories. The reader verifies the workload and the new binary roles. Timings can differ. The reader still requires identical decision, stream, and menu fingerprints to the registered `checks.tsv`. A difference on another target or compiler would need independent analysis.

```sh
taskset -c 0 nice -n 15 python3 -BS "$m/capture.py" run "$w/work" "$w/repeat"
python3 -BS "$m/review.py" --fresh --records "$w/repeat" --out "$w/recomputed"
```

The `work.tsv` fields through `visits` describe one original request. The `calls` column includes first calls, transition calls, controls, and main comparisons per library. The final column includes these calls plus an extra batch and all scalar replays for one process. The two orders receive identical requests. The `decision.tsv` visit totals include both. In `cases.tsv`, `speed` reports the raw timing threshold and `qualified` requires safety, stable controls, and a change in the menu path. The `runtime.tsv` table reports child CPU and elapsed time per process. The CPU ratio can reflect scheduling on a shared host. No process is excluded based on its ratio.
