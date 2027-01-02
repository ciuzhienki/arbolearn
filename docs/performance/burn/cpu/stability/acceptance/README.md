# Do Tighter Loss Bounds Improve Checkpoint Selection?

Keep the ordinary validation rule. A tighter bound led to 19 more beneficial rollbacks and no extra losses at the normal starting state. Lake missed the [planned significance threshold](protocol.md). All four extra Lake rollbacks reduced average return across live states.

Each of 768 new Double DQN runs supplied greedy policies before training and after 35, 128, and 512 updates. A simulator used 32 starts per earlier policy to pick a challenger to update 512. If the policies differed, both rules saw the same 128 fresh paired starts. The ordinary rule bounded a possible loss by the full range of returns. The proposed rule computed the largest loss possible from the starting state under shared disturbances.

## Change from Ordinary Validation

Shared and crossed columns give the mean change in discounted return from the normal start over 128 runs each. Shared runs used the same seed for data and model weights. Crossed runs exchanged weight seeds within each of 64 pairs. The sign tests count which pairs had more wins than losses. Holm's method adjusts the three task tests together.

| Task | Shared | Crossed | Extra Wins / Losses | Positive / Negative / Tied Pairs | Adjusted Probability |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lake | +0.000177 | +0.000882 | 4 / 0 | 4 / 0 / 60 | 0.125 |
| Cliff | 0 | 0 | 0 / 0 | 0 / 0 / 64 | 1 |
| Inventory | +0.071785 | +0.102635 | 15 / 0 | 14 / 0 / 50 | 0.000183 |

Pooling all three tasks gave 17 positive pairs, 47 ties, and a one-sided probability of 0.00000763. The plan also required adjusted probabilities at most 0.05 for both Lake and Inventory. No earlier Cliff checkpoint could improve on update 512.

## Where the Bound Fails to Transfer

Case numbers start at zero in the [trajectory table](../../../../../../crates/bench/measurements/index.md#burn-cpu-stability), excluding the header. The following comparisons use expected returns after fixing the choices.

* Lake cases 197, 209, 223, and 237 had zero maximum loss from the normal start. Each hurt six or seven of the eleven live states. Case 237 returned to update 35, gaining 0.04160 from the start and losing 0.39525 at state 13.
* Thirteen of the 15 extra Inventory rollbacks helped every live state. Case 536 reverted to initialization. The start gained 0.40058, the uniform mean lost 2.86535, and state 9 lost 9.02317. Starting in state 9 just 5% of the time would turn that gain into a loss of 0.07060.
* Both rules rejected real gains of 0.06950 in Lake 217 and 0.56576 in Inventory 585. In Lake 217 the tighter bound reduced evidence from 10.38 to 10.00, below the threshold of 20. Greater exposure amplifies losses too.

Both rules shared 47,767,254 simulator steps. Computing the tighter bound added 27,218 support evaluations and 33,770,496 Bellman edge visits. In this single Python run it took 8.33 CPU seconds alongside 17.65 for nomination and paired simulation. Repeating deterministic Cliff trajectories bought no new information. The bound requires complete disturbance support, identical time-indexed noise, and the specified start. An approximate model cannot establish it.

## Replay the Decisions

Run from the repository root with Python 3.10 or later. The selector reads only action maps, task names, and case numbers. The scorer joins exact returns after selection. The [audit](audit.py) checks the paired estimates and sign tests independently and evaluates the changed policies at every state.

```sh
src=docs/performance/burn/cpu/stability/acceptance
out=$(mktemp -d)
cp "$src"/*.py "$src/checksums.sha256" "$src/protocol.md" "$src/traj.csv" "$out"
(
    cd "$out"
    python3 -B -S panel.py strip traj.csv
    python3 -B -S trial.py
    python3 -B -S panel.py score traj.csv
    python3 -B -S audit.py
    sha256sum -c checksums.sha256
)
```

The [checksums](checksums.sha256) distinguish the original protocol and helpers from the archived copies. The archive edits the protocol for style, removes a pilot link, and omits unused pilot commands and functions. All parameters, decision criteria, and functions used for selection match the frozen run. The digests omit timing. Floating-point text can vary across platforms.

## Rebuild the Training Panel

In a disposable source copy, follow the [training instructions](../README.md#repeat-the-training-study) through building the patched CPU worker. The archived run used the executable identified in the [parent manifest](../../../../../../crates/bench/measurements/samples.md) (`../manifest.json`). Run the same driver with the pilot disabled and the 64 new adjacent seed pairs. The override affects only this process.

```sh
study=docs/performance/burn/cpu/stability
bin=crates/burn/target/release/examples/q_control
out=$(mktemp -d)
python3 -B -S - "$study" "$bin" > "$out/traj.csv" <<'PY'
import sys

sys.path.insert(0, sys.argv.pop(1))
import study

plan = study.design()
plan["pilot"] = []
plan["seeds"] = [[i, i + 1] for i in range(1460330, 1460458, 2)]
study.design = lambda: plan
study.main()
PY
```

Keep the rebuilt table separate. Different numerical reductions can change the chosen actions near a tie.
