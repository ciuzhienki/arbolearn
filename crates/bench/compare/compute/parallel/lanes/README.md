# Sharing One Primitive Transition

This is a private correctness prototype for [batched options](../../../../../../src/rl/options/_execute.rs). It asks whether different controllers can share a primitive simulation, then choose different actions again. The caller owns the simulator. No search, policy, or public interface changes.

## Motivation

The [option validation example](../../../../../../examples/options/adapt.rs) compares priorities using the same dynamics draws. A [related comparison](../../../options/selection/handoff/reuse/mod.rs) uses a [prefix executor](../../../options/selection/handoff/reuse/fork.rs) to follow identical choices until a split. [Sharing a complete suffix](../rejoin/README.md) requires the same future behavior. A single transition can agree in the middle of two different programs even when neither condition holds.

The example advances complete options through `OptionEnv`. Adapting that caller would require scheduling its decisions and aligning absolute primitive times. The prototype uses its underlying `Options` interface directly. The fixture uses a native slippery cliff and a small controller written for this test. It does not estimate how frequently the example could share steps.

## Contract

Use one batch callback as the whole reuse interval. The simulator explicitly certifies a shared scenario and the complete inputs to one deterministic transition. Include hidden state, dynamics version, position in time, random stream state and draw order, plus every dependency of the physical reply. An immutable map and the same simulator version can be common to the callback. The adapter checks action equality separately. Require exact keys and independent snapshots. Decline to certify independent draws, unknown states, external side effects, or unrepeatable computations. Bypass matching entirely for a known independent batch.

For each active request, advance the first matching simulator once. Give its complete next snapshot and reply to the other members. Keep the original lane indices and request order. Each lane separately applies its option limits, controller state, score correction, and risk evidence. Discard the batch and its simulator copies on error. The adapter must never be used to merge real interactions.

Equal starting snapshots and actions within a certified group give equal replies and next snapshots by determinism. Thus each lane receives the same input to its next private update as in direct execution. The existing executor performs those updates in the same order. Induction over primitive rounds gives the original commands, observations, and floating point operations even after a later split. This argument assumes identical controller inputs and interruption points. It does not make correlated draws independent or reduce the logical sample count.

## Fixed Checks

Use gamma 0.97, the native cliff reset cell 36, and environment seed 45. This seed was chosen for four straight moves before a slip. The controller remembers whether it went east on its first private draw. This decides east or west on move three. E, S, W, and N denote east, south, west, and north. East from reset costs 100 and returns to reset. South and west hit a wall for a cost of one. The last north moves to cell 24.

| Original Lane | Private Seed | Actions | Falls by Move | Stop |
| --- | --- | --- | --- | --- |
| 0 | 0 | `E E E N` | 1, 2, 3 | Finished |
| 1 | Primitive | `S` | None | Primitive |
| 2 | 2 | `S E W N` | 2 | Finished |
| 3 | 2 | `S E` | 2 | Truncated |

Compare direct execution, equal action prefixes, equal remaining programs, and one transition. For this fixture the two intermediate controls use the known programs only to certify equality, including the current action. They reproduce the physical step counts of prefix and suffix sharing at primitive resolution. Both still call every controller and propagate every primitive reply in order. The one-step rule cannot consult either program. At move two the shared fall counts as a repeat only for lane zero. In the scored check charge a separate penalty of 0.25 for each repeat. The final observation, stop, duration, controller memory, path evidence, reward, discount, task score, and final random stream must all match direct execution.

| Physical Steps | Move 1 | Move 2 | Move 3 | Move 4 | Total |
| --- | --- | --- | --- | --- | --- |
| Direct | 4 | 3 | 2 | 2 | 11 |
| Same prefix | 2 | 2 | 2 | 2 | 8 |
| Same remaining program | 4 | 3 | 2 | 1 | 10 |
| One step | 2 | 1 | 2 | 1 | 6 |

A combination restricted to identical prefixes or identical full suffixes still needs seven steps. At move two lane zero has a different past from lanes two and three and a different remaining program from each. Two transitions are therefore necessary on that move. Use the prefix grouping on the first three moves and the suffix grouping on the last to attain seven.

The deadline in lane three belongs to the executor and truncates its own copy after the second reply. A simulator that uses the deadline internally must include it in the key. Test independent draws, omitted hidden state, a shifted generator, loss of score corrections, and errors. Any difference in a certified execution rejects the adapter.

The [scored fixture](contract.rs) also passes a corrected inner score through two real sequence options. The first score is `-2^54`. The second holds `2^54` and a correction of one. Copying the complete continuation preserves the final unit on both lanes. Rounding it first leaves zero on both.

## Conditions for Further Work

These checks count transitions. They provide no timing estimate. The adapter scans previous representatives, copies states and replies, and keeps all controller queries. A cheap simulator can cost less than the comparison and copying. Keep this local to the experiment.

Before trying a public implementation, first find a real batched caller with explicitly shared draws and many repeated physical requests. Instrument unmodified input schedules on development data. Stop if fewer than 10% of calls remain avoidable beyond the better existing reuse method, or if scheduling changes the requested evidence. For any later timing trial freeze independent sessions, menus, budgets, seeds, and paired interval rules before measurement. Compare end-to-end cost with direct execution and the strongest applicable existing method, including controller calls, key construction, copies, allocation, memory, and the independent bypass. Require identical evidence on every lane and a paired upper time ratio below 0.90 against both before considering integration. Leave the general case unchanged.

## Offline Test

Run from the repository root. These tests need no measurement archive or training.

```bash
q=crates/bench/compare/compute/parallel/lanes
mkdir -p archives/lab
d=$(mktemp -d "$PWD/archives/lab/lanes.XXXXXXXX")
python3 -BS "$q/../rejoin/build.py" --work "$d" --prepare
rustc --edition=2024 -Dwarnings -L dependency="$d" \
  --extern arbolearn="$d/libarbolearn.rlib" \
  --extern arbolearn_envs="$d/libarbolearn_envs.rlib" \
  --test "$q/main.rs" -o "$d/unit"
"$d/unit" --test-threads=1
```
