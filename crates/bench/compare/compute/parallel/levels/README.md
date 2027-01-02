# Evaluating a Finite Graph by Level

The [prototype](worker.rs) accepts one graph in the [packed format](../factor/packed.md). Graph generation and model calls have finished before it starts. The three rules are prior evaluation, maximization, and forward KL improvement. Each one propagates the expected return under its policy with the same prediction vote. No entropy penalty enters the propagated value. Reverse KL remains in the serial reference. See the [initial numerical check](numerics.md) for results and limitations.

## Execution

After validation, a [read-only view](view.rs) packs the input into one integer array and one real array. The [CUDA driver](device.rs) uploads both arrays and two initialized work arrays once. Each invocation traverses the levels from the last to the first on a single queue. In `separate` order each rule finishes all levels before the next rule starts. In `joint` order a single launch handles all three rules for one level. The two orders launch 3L and L kernels respectively. Both return all three reports. There is no host read inside the traversal.

One warp evaluates one state under one rule. Lane k owns slots k, k + 32, and so on. Each lane accumulates a slot's conditional returns in outcome order with compensation. The [kernel](kernel.rs) finds the highest score and the earliest slot at that score with full warp reductions. It uses the same procedure for the policy mode. A constant row preserves its common return, and forward KL retains the prior there. Otherwise the kernel subtracts the largest log score before applying the exponential function. Small final probabilities may underflow to zero. Different levels communicate through completed values. Independent rules and states have disjoint writes.

For S states, A slots, E outcomes, and b bytes per real, the input takes `4(S + A + E + 2) + b(3S + 2A + 3E)` bytes on the device. The two work arrays use `24S + b(3S + 6A)` more bytes. These counts exclude runtime storage and padding. The host retains the level boundaries, reference graph, and two complete three-rule reports for verification. Input conversion rejects nonfinite values and any nonzero input that would become zero or subnormal in binary32. It rejects a mixture below one that would become one. Matrix bytes and padded thread indices must fit in 32 bits, using binary64 sizes to check both formats.

## Reproduction

Run the six Rust tests and the CPU simulation with an empty private build directory. This uses the standard library and rustc. The builder stages the original packed module and includes the additional view inside its private copy.

```sh
d=crates/bench/compare/compute/parallel/levels
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/levels.XXXXXXXX")
python3 -BS "$d/build.py" --work "$w/cpu"
python3 -BS "$d/compare.py" --worker "$w/cpu/levels" --save "$w/sim"
```

For CUDA, supply a local rustc response file for a compatible build of `arbolearn_device` with the CUDA feature and its matching `cubecl`. Include their `--extern` arguments and dependency and native search paths, one argument per line. The worker uses visible device zero with 32 lanes per warp.

```sh
python3 -BS "$d/build.py" --work "$w/gpu" --deps "$RSP"
python3 -BS "$d/compare.py" --worker "$w/gpu/levels" --backend cuda --wide-only --save "$w/wide"
python3 -BS "$d/compare.py" --worker "$w/gpu/levels" --backend cuda --save "$w/all"
```

For one graph, run `levels BACKEND PRECISION ORDER REPEATS < graph.txt > reports.txt 2> times.tsv`. Choose `packed f64 separate` for the scalar CPU reference. For `simulate` or `cuda`, choose `f32` or `f64` and either order. Standard output gives the first three reports in the packed text format. The [host simulation](simulate.rs) checks offsets, slot ownership, summation order, and first ties. Device arithmetic can fuse multiply and add or use a different exponential approximation.

The first timing table records parsing, packing, allocation, and uploading, including the initial work arrays. Input and output byte columns describe packed array sizes and are zero for the serial reference. The second table lists the first invocation as call zero followed by the requested repeats. Each solve includes queue completion. Each device call downloads both arrays in full. Report conversion and verification have their own timers. Reading the text, printing results, process startup, and generating the graph fall outside these intervals. The [comparison script](compare.py) records elapsed subprocess time alongside each saved input digest and exit code.
