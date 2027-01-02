# Four Independent Chains on One CPU Core

[Batch](four.rs) interleaves four backward recurrences at a time. It shares [the single-chain implementation](serial.rs) for validation, coefficient generation, the local reverse KL solve, cancellation checks on that solve, and scaled recovery. The CPU still visits successive times in reverse order. Independent chains can occupy separate SIMD lanes.

## Use

Import `serial.rs` as a module or compile it as a library. Keep `four.rs` next to it. For B chains of equal positive horizon H, provide B×H pairs of rows in chain order, then chronological order. State s at time t of chain i lives at `rows[i * h + t][s]`. Each terminal pair belongs to one chain.

```rust
use serial::{Arithmetic, Decision, Error, Row, four::Batch};

fn solve(rows: &[[Row; 2]], terminal: &[[f64; 2]], h: usize)
    -> Result<Vec<[Decision; 2]>, Error>
{
    let batch = Batch::new(rows, h)?;
    let mut out = vec![[Decision::default(); 2]; rows.len()];
    let mut paths = vec![Arithmetic::Prepared; terminal.len()];
    let work = batch.solve(terminal, &mut out, &mut paths)?;
    let retries = paths.iter().filter(|&&p| p == Arithmetic::RepeatedScaled).count();
    let paired_solves = h * (paths.len() + retries);
    eprintln!("{work:?} {paired_solves} paired solves, {} heap bytes", batch.bytes());
    Ok(out)
}
```

The returned table has exactly the input indexing. Each state includes action-one probability, raw value, signed action gap and score-greedy action. Discard the entire destination and reports on error. The batch borrows immutable rows and can solve again with different terminal pairs and reused output buffers.

## Work and Storage

- **Setup.** Pay for validation and scalar coefficient generation on each chain. For each complete group with four eligible models, transpose the coefficients into time, field, state and lane order, then release that group's separate coefficient arrays. Charge both preparation and transposition. No chain is reordered or repeated to fill a lane.
- **Execution.** `work.groups` counts complete groups run together. Short groups and groups containing a model outside the preparation range retain their individual solvers. An exceptional terminal in a packed group sends that group down the scalar route. Affected chains use scaled arithmetic. Eligible neighbors rebuild their scalar coefficients one at a time, counted in `work.rebuilt`. The next call can still use the packed group.
- **Recovery.** If cancellation is detected during a packed solve, finish the first pass and rerun only the flagged chains from their terminals with scaled arithmetic. Each `RepeatedScaled` path adds H paired state solves. Count scalar rebuilds separately from solves.
- **Delivery.** For each group a stack buffer holds up to 16 consecutive time steps. The solver transposes all four outputs back into the caller's chain order before returning. Include that work, all allocations and full result consumption in end-to-end comparisons. Keep first use separate from repeated solves with prepared coefficients. If identical inputs recur, account for caching the answer.

With 8-byte double alignment, input, resident prepared coefficients and output cost 96, 128 and 64 bytes per layer per eligible chain, as for single-chain induction. Four chains use one 512-byte coefficient record per layer. A group in preparation temporarily holds an additional 512H coefficient bytes. Exceptional terminal handling can temporarily allocate another 128H bytes for one neighbor. The output buffer on the stack uses 16 × 224 = 3,584 bytes, independent of H. This excludes other stack variables and compiler spills. `batch.bytes()` counts the heap capacities owned by the prepared batch, including its metadata. Account separately for the batch object, caller buffers, temporary allocations, and allocator overhead.

## Checks

From the repository root, use Python 3.11 or later and a Rust compiler supporting edition 2024.

```sh
cd crates/bench/compare/compute/parallel/chains
python3 -BS - <<'PY'
import subprocess
import tempfile
from pathlib import Path
import check

flags = ["rustc", "--edition=2024", "-Dwarnings", "-Copt-level=3", "-Ccodegen-units=1"]
with tempfile.TemporaryDirectory() as tmp:
    tests, driver = (Path(tmp) / name for name in ("tests", "driver"))
    subprocess.run([*flags, "--test", "test_four.rs", "-o", tests], check=True)
    subprocess.run([tests, "--test-threads=1"], check=True)
    subprocess.run([*flags, "test_four.rs", "-o", driver], check=True)
    check.check(driver)
PY
```

[The tests](test_four.rs) compare all three floating-point fields bit for bit with individual solves, including the signed gap. They also compare greedy actions and arithmetic paths. Cases include one to eleven chains, partial tiles, each retry lane, invalid shapes and domains, and changing terminals. A separate five-chain example has action gap one and posterior 3/4 at every step. Its expected FNV-1a 64-bit checksum is `dd0f87c855c8b773`. Hash the three little-endian doubles in probability, value, gap order followed by one greedy byte, omitting struct padding.

The text driver rotates [the Decimal cases](check.py) across the four positions alongside three different control chains. It checks each lane against an individual solve, then passes the selected lane and forced scaled result to the independent absolute-coordinate oracle. These extra solves belong to verification.

On an x86-64 CPU with AVX2 and FMA, add `-Ctarget-feature=+avx2,+fma` to the flags to check the vectorized build. With rustc 1.101.0 the inner loop emitted two four-lane square roots and two four-lane divisions per time step. Other compilers and targets may generate different code. These checks establish no timing result.
