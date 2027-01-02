# Check an Interior Tracking Decision

Run the [builder](build.py) from the restored study tree with the trusted CUDA cache from the [paired build](../tracking/build.md). These commands use its private directory `w`. The host invocation uses the CUDA build without launching a kernel. The last command needs device zero.

```sh
p=crates/bench/compare/compute/parallel
python3 -BS "$p/selection/build.py" --work "$w/selection" \
  --paired-rsp "$w/ab/paired.rsp"
"$w/selection/check" --check
"$w/selection/check"
```

The builder checks the paired response and both staged source trees. It extracts each version of `general`, verifies the reference `select` body is identical, and compiles the two dispatchers into a small test kernel. This fixture uses host optimization level one and one code generation unit. It runs four compile-time modes per width with fresh buffers. Each device launch has one block of 64 lanes. Each active lane reads one synthetic two-player interior node and writes only its own result.

The [18 cases](step.rs) cover physical widths 1, 2, 32, and 33. They include narrow legal spans inside a wide table, slot 31, gaps, equal weights, adjacent floating-point values, signed zeros, a subnormal prior, exponential underflow, cancellation, and large values. The row named `first` starts before any child has a visit. The row named `rescaled` exercises the fallback for extreme values. The fixtures construct tree arrays directly. They need no archived training data.

```text
row width name span action hit mass_hex
summary 18 11
```

The first two modes run the original and candidate decisions. The marker for `hit` is a finite weight on the selected action with the temporary Q plane still filled with its initial `NaN` values. Only the mask branch produces that pattern in these cases. Eleven rows must take that path. The other modes copy the same dispatchers and write the normalizing mass into a spare plane after the last comparison. `mass_hex` gives the raw 64 bits. The first visit and the narrow dispatches can leave the initial `NaN` marker there because they bypass this calculation.

All four choices must agree. The test compares the two observed masses, checks each retained candidate weight against the reference, and checks each implementation against its observer. It also checks the expected winners of two tie cases and the first visit. An observer can change generated code. Agreement covers these inputs and the checked outputs within one backend. The fixture cannot establish how often the full search enters this branch or how much time it saves.
