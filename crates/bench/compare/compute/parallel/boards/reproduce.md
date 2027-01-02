# Check the Board Study

## Test the Code Offline

Use Python 3.11 or newer from the repository root. No board records, model, driver or network connection are needed. The tests cover integer rounding, illegal moves, legal moves with a rounded probability of zero, positional superko, replays, arm order, learning gates, missing data, and deliberate damage. The [independent oracle](oracle.md) uses a series enclosure, a second calculation of the budget and collision probabilities for the training label.

```sh
d=crates/bench/compare/compute/parallel/boards
(cd "$d" && sha256sum --strict --quiet -c source.sha256)
python3 -BS -m unittest discover -s "$d"
```

## Rebuild the Reported Tables

Use the local [measurement cache](../../../../measurements/README.md). A missing archive must fail. This review uses just Python and the committed reports. It does not start KataGo, contact the training service, or make a fresh timing comparison.

```sh
python3 -BS scripts/measurements.py run --group compute-boards -- scripts/test/compute boards
```

The [reviewer](review.py) expects four records. The compressed histories contain all legal masks, weights, model rates, and continuation draws. The compressed calls contain the roots, selected sets, scores, sampled moves, and clocks. The session record includes the service calibration, engine counters, and request ledger. The last file contains the device samples. Keep them together. To check a separate copy use `python3 -BS "$d/review.py" --records "$path"`. Four workers took 12.28 seconds and 41.04 CPU seconds for the first review. The default is one. In a separate check an independent implementation matched 4,741 summary fields. It excluded the importance comparator and its gate. The [importance tests](../drawset/snis.md#numerical-check) cover those numerical integrals separately. Dense at width one supplies the reference. Its comparison with itself is an accounting check.

Verify the [source list](source.sha256) and [development commitment](development.sha256) using the [disclosed key](../../../../measurements/samples.md) (`reveal.txt`). A private local copy of each digest existed before the first game. A hash binds these inputs together but cannot prove the time of this commitment. The original process completed on its first attempt.

## Collect a New Run

Check the [network terms](https://katagotraining.org/network_license/) before downloading. The public [training network](https://katagotraining.org/networks/) has 4,971,334 bytes. Its digest is in [positions.py](positions.py). Set `KATAGO_MODEL` to use a local copy without downloading. Use [KataGo 1.14.1](https://github.com/lightvector/KataGo/tree/v1.14.1) built with the OpenCL backend, a single visible NVIDIA device, the driver tools, and GNU core utilities. Control the CPU affinity and priority as in the [protocol](protocol.md). Keep the original records and all new measurements separate.

```sh
set -eu
d=crates/bench/compare/compute/parallel/boards
(cd "$d"; sha256sum --strict --quiet -c source.sha256)
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/boards.XXXXXXXX")
echo "$w"
m=kata1-b6c96-s115648256-d17228996.txt.gz
if [ -n "${KATAGO_MODEL:-}" ]; then cp "$KATAGO_MODEL" "$w/$m"; else curl --fail --location --proto '=https' -o "$w/$m" "https://media.katagotraining.org/uploaded/networks/models/kata1/$m"; fi
echo "178ea3ee8ad293b2e1b776e5dc553d980dd3907ad15930885767e03eda1dd733  $w/$m" | sha256sum -c -
python3 -BS -c 'from pathlib import Path; import sys; Path(sys.argv[2]).write_bytes(bytes.fromhex(Path(sys.argv[1]).read_text()))' "$d/reveal.txt" "$w/key.bin"
nice -n 15 taskset -c 4,5,6 python3 -BS "$d/calibrate.py" "$w/$m" "$w"
nice -n 15 taskset -c 4,5,6 python3 -BS "$d/screen.py" "$w/$m" "$w/key.bin" "$w"
python3 -BS "$d/review.py" --records "$w/records" --output "$w/tables"
```

KataGo conducts device tuning on the first run. Calibration compares five worker and batch settings using synthetic controls. The common choice came from minimum mean elapsed time and applied to all arms. A different machine can select another configuration. The tune, endpoint, GPU and driver can change the outputs and resulting histories. Reusing the key alone does not fix the states. Always compare the measured input and policy records before interpreting any difference in timing.

## Original Execution

The study used Linux x86-64, [HW4](../../../../measurements/hardware.md), three logical CPUs at nice 15, Python 3.11.18, HW4, driver 620.85.02 and OpenCL with FP16 disabled. No other project GPU work ran during the measurement. The machine was available for normal interactive use. There was no isolation from background load. The three arms shared one persistent engine process throughout the session.

| Input | SHA-256 |
| --- | --- |
| KataGo binary | `fdfc5531135dd86067200b93120f36ffb60bed31d945e8299367fa9ece2b8c79` |
| OpenCL tuning file | `6b63e3e0d7efebec46968ea0987b7517f6541796749bda53ff3c61e7a3b0dcad` |
| [Calibration](../../../../measurements/samples.md) (`tables/calibration.tsv`) record, stored as the profile in the session | `fb81a1687391ff9755884d4c16b9008584d54f00092ac7c11b63edcaaa9b4b2e` |

Cold tuning took about 34 seconds by engine timestamps. The two passes over the calibration grid took 28.60 seconds and 49.61 CPU seconds, with 46,240 neural rows. The widest configuration averaged 40.2 rows per physical batch but took 1.724 seconds for the six timed waves. The chosen configuration averaged 6.86 rows and took 1.424 seconds. Those batch sizes include the warm-ups. Calibration does not establish an optimum for sparse requests. A final separate synthetic check of the three paths used 3,354 rows and took 4.35 seconds. These are development charges, separate from the [original session](../../../../measurements/samples.md) (`tables/session.tsv`).

Collection took 29.90 seconds including Python startup and teardown. The session itself took 29.63 seconds and the engine used 61.45 CPU seconds. Another 0.334 seconds within the session fell outside the recorded launch, lead-in, generation, and service clocks. That remainder includes monitoring and shutdown. It billed 61,576 neural rows in 12,022 batches. Control and history generation together account for 3,580 requests. The three arms account for a further 27,208. The driver returned 138 samples with mean utilization 44.49% and peak observed memory 164 MiB. The GPU measurements are whole-device observations. The sampling interval can miss a transient peak. The child process memory figure is the largest individual high-water mark.
