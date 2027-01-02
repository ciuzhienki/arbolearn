# Replay a Fixed Policy

**CPU verification passed. GPU timing is pending.** One fixed model and policy drive 1, 8, or 32 trajectories of 2,048 steps each. Every step has two states, two actions, and two supplied integer draws. The [plan](plan.txt) gives the exact input format, the proof, and the proposed device comparison. The original kernel calls the plan `protocol.md`. Here it is preserved unchanged as `plan.txt`.

## What the Checks Establish

The [reference](wire.py) follows the state actually reached. The [parallel kernel](forward.cu) computes both possible next states first. Each step can preserve the incoming state, flip it, or set it to a constant. The most recent constant erases the earlier history. Counting the flips since that point recovers the next state. With no constant, start from the supplied state.

The [CPU implementation](host.cpp) handles 64 steps per machine word. It passed all 65,536 sequences of eight Boolean maps with both starting states. A separate [CPU simulator](simulate.cpp) ran all six kernel entry points. The host and simulator matched the reference byte for byte on [nine synthetic cases](check.py). The simulator also matched all four planes of compressed choices, including choices for states the path never reached.

The [output](packet.hpp) stores each state, action, and successor in one word, the chosen action's probability numerator in another, and the exact bits of the reward. The final successor is part of the last word of state data. The comparison covers 16 bytes per step, including the sign of zero. It does not compute the sum of rewards or add a terminal payoff.

## Reproduce on a CPU

Run from the repository root with Python 3.11 or later on a little-endian host. The [ordinary check](test_motion.py) uses the standard library and the adjacent [runtime definitions](../blocks/kernel/runtime.py). It needs no driver, compiler, downloaded observations, or saved executable.

```sh
d=crates/bench/compare/compute/parallel/motion
(cd "$d" && sha256sum --quiet --strict -c source.sha256)
python3 -BS "$d/test_motion.py"
```

The nine cases use simulated device memory. Four additional hand checks cover unchanged states, flips, periodic resets, and draws at the action threshold. A draw equal to the threshold chooses action zero. The checks cover the signed zero reward and every compressed choice. Expect the last line to read `checked four hand cases`.

For the optional binary comparison, use Linux on x86-64 with AVX2 and carry-less multiplication. The simulator uses Linux user contexts. The commands build in a temporary directory and remove both executables on exit.

```sh
(
    set -eu
    cd crates/bench/compare/compute/parallel/motion
    w=$(mktemp -d)
    trap 'rm -f "$w/host" "$w/simulate"; rmdir "$w"' EXIT
    flags="-std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror"
    g++ $flags -mavx2 -mpclmul host.cpp -o "$w/host"
    g++ $flags -Wno-unknown-pragmas simulate.cpp -o "$w/simulate"
    python3 -BS check.py "$w/host" "$w/simulate"
)
```

## Limits of the Evidence

The replay is exact for the supplied integer thresholds. Rounding a probability to the nearest multiple of $2^{-31}$ can remove a rare outcome. With independent uniform draws the bound on total variation over the entire trajectory is $2H / 2^{32}$ for $H = 2048$. An arbitrary fixed sequence of draws supports the byte comparison alone.

A new draw sequence requires new compressed choices. The [device comparison](device.py) charges both preparation and execution for the split control. It treats the version with adjacent trajectories at each time separately because it uses a different memory layout. At 32 trajectories the inputs and outputs total 1,687,808 bytes. The common allocation also reserves 32,768 bytes of temporary storage, even for paths that do not use it.

Simulation checks the computation on a CPU. Device synchronization, elapsed time, and the costs of transferring results to a host still need hardware measurements. This experiment gives no estimate of policy quality or training speed.
