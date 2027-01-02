# Scalar Repair

The [first trial](../protocol.md) improved latency after compilation. On the ordinary five-plane cold input, the median first call took 6.77 seconds against 4.76 seconds with the original path. A descriptive follow-up reproduced the added cost with higher host clocks. A separate development version that disabled staging during repair avoided much of this difference.

Keep the prediction and verification kernels unchanged. Retain the same backward repair, first unchanged boundary rule, low-word checks, independent skipping per lane, and memory budget. Use the original scalar step in the repair loop, with one load group of size one. The implementation [changes three files](../../../../../measurements/traces.patch). No additional setting or task classifier is permitted.

## Independent Replay

Use the [same driver](../driver/experiment.rs) and the complete [original protocol](../protocol.md). Freeze this amendment, the new revision, and both collectors. Commit a new 32-byte key digest before generating any inputs. Use the exact same statistical and numerical checks, including the comparison with the previous whole-lane replay. Treat the new test as a separate engineering decision after seeing startup times. The shape families and signal designs are shared. Flat and signed-zero checks can stay identical across seeds. Do not pool the trials or compare absolute times across power states.

## Startup

After the regular schedule, use [four case identifiers](collect_scalar.py) for additional cold calls. One edge and one full ordinary case per panel each get four pairs with alternating order. Rotate the cases each round. Keep the processes, cache directories, and first-call timer independent as in the original trial. Compare the median paired ratio over the eight full pairs against 1.10. Report the same comparison for the eight edge pairs and every individual case. Treat the 16 original cold calls as a separate descriptive check.

A material reproducible increase still requires diagnosis. Both the primary speed gate and correctness must hold for a default path. The full startup check specifically addresses the previously observed cost. Keep any hardware limitation and broad interval visible. A shared advantage across all GPUs, decisions, or discount settings is outside this protocol.
