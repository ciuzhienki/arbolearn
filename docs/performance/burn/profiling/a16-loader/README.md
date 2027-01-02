# A16 Module Loading and Input Precision

Changing only the NVRTC library and its builtins removed **30 of 32 failures** on the same release test executable. The two remaining tests made assumptions about input rounding. The evidence below separates the compiler change from the later loader and fixture revisions.

## Library Tests

| Revision | NVRTC | Passed | Failed | Ignored | Module Load Failures | Native Retries |
|---|---|---:|---:|---:|---:|---:|
| Original | 13.5.79 | 290 | 32 | 17 | 30 | --- |
| Original | 13.0.88 | 320 | 2 | 17 | 0 | --- |
| Revised | 13.5.79 | 323 | 0 | 17 | 0 | 102 |
| Revised | 13.0.88 | 323 | 0 | 17 | 0 | 0 |
| With reuse | 13.5.79 | 324 | 0 | 17 | 0 | 38 |
| With reuse | 13.0.88 | 324 | 0 | 17 | 0 | 0 |

Each pair used a fresh process per compiler, in the order shown. The revised pair includes one new loader test. The repeat archive contains the same logs and counts once. The separate `q_control` example suite passed 11/11 with 13.0.88. These are correctness checks, with no timing or instruction-count conclusions.

The original errors occurred while loading 22 residual training modules, five inference modules, and three Q learner modules. Those errors omitted the driver status. With 13.0.88 the same two numeric failures remained and every loading failure disappeared.

The [empty kernel](../../../../../crates/bench/compare/cubecl/loader/probe.py) isolates module loading from the models. Both compilers accepted the source. With 13.5.79, default PTX targeted `sm_75` and explicitly targeted PTX used `sm_86`. Both contained PTX 9.5 and failed with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (222). The native CUBIN from the second compilation loaded. With 13.0.88 the corresponding PTX version was 9.0 and all three images loaded. See [six load results](../../../../../crates/bench/measurements/index.md#burn-a16-loader). Changing only the target SM left the incompatible PTX version in place.

The [shared loader](../../../../../crates/burn/src/_cuda_module.rs) keeps the PTX path for devices newer than NVRTC. A version rejection permits native compilation for the actual context. Invalid PTX, an absent device image and out-of-memory errors propagate. Before caching, the 102 real retries comprised 66 training, 17 filter-gradient, ten Q, and nine inference requests. Two simulated 222 events in the dispatch unit test are excluded from each count.

## Reusing Host Images

The compiler [now keeps one successful image](../../../../../crates/burn/src/_cuda_module.rs) for each of the four source generators. A hit requires identical source bytes and GPU compute capability. The inputs have fixed compiler options, no external includes, and no time macros. A generator that changes these assumptions must include the changed inputs in the key or bypass reuse. Each caller loads its own module on its stream's context. The cache holds no CUDA handles and never locks around driver or compiler calls. Two simultaneous misses can both compile.

Under 13.5.79, the library tests retried native compilation 21 times for residual training, 15 for filters, once for residual inference, and once for Q learning. These counts exclude the two synthetic error injections. The 13.0.88 run needed none. Each suite had one additional host image test. The separate timing test was filtered out. The Q learner example also passed 11 tests with 13.5.79.

### Module Creation

The [paired test](../../../../../crates/bench/compare/cubecl/loader/reuse.rs) begins with a live CUDA context. It times loading a module and resolving one symbol, including NVRTC compilation on a miss. It excludes source generation, module destruction, and kernel execution. After each call, the context reference count must return to its original value. The control uses an empty application cache every time. Both arms can benefit from the system's own caches.

The table gives median and nearest-rank P95 in milliseconds for each arm, in that order. Each compiler ran in a fresh process. Within a process, each source had one initial pair excluded from the estimates and 20 measured pairs with alternating order. The [raw observations](../../../../../crates/bench/measurements/index.md#burn-a16-loader) include the initial pair at block zero. Repeated calls share a process, so they do not provide independent evidence of training latency.

| NVRTC | Source | Empty (Milliseconds) | Reuse (Milliseconds) |
|---|---|---:|---:|
| 13.5.79 | Observation exchange | 28.6712 / 34.1209 | 0.0308 / 0.0411 |
| 13.5.79 | Q learner | 35.2194 / 36.1454 | 0.0437 / 0.0566 |
| 13.5.79 | Filter | 33.4724 / 34.0932 | 0.0315 / 0.0385 |
| 13.5.79 | Alternating filters | 33.4319 / 33.8396 | 33.4756 / 34.0281 |
| 13.0.88 | Observation exchange | 10.7788 / 15.6075 | 0.0613 / 0.0956 |
| 13.0.88 | Q learner | 13.9263 / 14.1733 | 0.1509 / 0.1682 |
| 13.0.88 | Filter | 13.3184 / 14.2038 | 0.0890 / 0.1121 |
| 13.0.88 | Alternating filters | 13.1613 / 14.9561 | 13.0995 / 13.5110 |

Switching filter batch size between 16 and 17 evicted the prior source at every call, as expected for a single entry. Reuse did not help there. These savings concern repeated construction in a process. A steady training loop that already holds its compiled functions never enters the loader.

## Why the Two Numeric Failures Persisted

**Dense input gradient.** The original ReLU mask test compared gradients bit for bit using seeded weights and `[NaN, 1]`. The [projection diagnostic](../../../../../crates/bench/compare/cubecl/loader/check-projections.rs) uses the same seeded layer with `[NaN, 2]`. Both inputs produce NaN preactivations. Burn masks values at or below zero, so the unit upstream gradients survive. Each input gradient is then a row sum of the weights, independent of the finite second input.

| Gradient Source | First Component | Second Component |
|---|---:|---:|
| Accelerated projection | 0.34806186 | 0.046828806 |
| Sequential FP32 sum | 0.34806186 | 0.04682879 |
| Burn reference | 0.34814453 | 0.046875 |
| Sum after TF32 input rounding | 0.34814453 | 0.046875 |

The diagnostic rounds each finite weight to ten fraction bits with ties to even. The match supports TF32 input rounding on this configuration. It does not establish which Tensor Core instructions executed. The [revised test](../../../../../crates/burn/src/_network/dense.rs) keeps exact comparison with representable weights and checks the expected gradient `[1.625, -1]` independently.

**PPO distillation.** The intended finite fixture multiplied half of `f32::MAX` by two. TF32 rounding takes this operand to 2¹²⁷. Doubling overflows, and Burn produced `[1000, inf, -inf, 1]`. The [revised fixture](../../../../../crates/burn/src/ppo/_categorical_tests/distill.rs) uses `h = 3 × 2¹²⁵`, exactly representable in both formats. The observed logits were `[1000, 2.5521178e38, -2.5521178e38, 1]`. Their extreme difference still overflows, exercising the zero-mass mask. A separate weight of `-2h` still produces a nonfinite logit and must return `NonFiniteLoss`. Both revisions keep strict assertions.

## Reproduction

The host used an NVIDIA A16, compute capability 8.6, driver 580.178.04 (API 13000), CUDA runtime 13.5.76, cuBLAS 13.11.0.59 and cuDNN 9.29.0.40. The Rust dependencies were Burn 0.22.1, CubeCL 0.11.4 and cudarc 0.19.10. Start in the repository root with CUDA dependencies available. Set `NV135` and `NV130` to separate directories containing only the matching NVRTC library, its `libnvrtc.so` alias and builtins. Preserve the rest of the library path.

```bash
set -euo pipefail
tools=crates/bench/compare/cubecl/loader
data=docs/performance/burn/profiling/a16-loader
python3 -BS "$tools/probe.py" "$NV135/libnvrtc.so" "$NV130/libnvrtc.so" |
  diff -u "$data/probe.csv" -
```

The probe uses the first visible device and a fresh process per compiler. It loads each image without launching the kernel. The comparison above targets the recorded setup. On another system, inspect the CSV directly. Module load errors are data. Setup and compilation failures stop the probe.

```bash
export CUDARC_CUDA_VERSION=13000 ARBOLEARN_TEST_CUDA=1
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset CUDA_LAUNCH_BLOCKING CUBECL_TRACE_GUARDS
features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan,profile-rolling,search,cube-dnn
args=(--release --locked --manifest-path crates/burn/Cargo.toml --no-default-features --features "$features")
for lib in "$NV135" "$NV130"; do
  LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    cargo test "${args[@]}" --lib -- --test-threads=1
done
LD_LIBRARY_PATH="$NV130${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  cargo test "${args[@]}" --example q_control -- --test-threads=1
```

Use a disposable checkout and a separate `CARGO_TARGET_DIR` for each source revision. Within one revision keep the executable unchanged across compilers. The current checkout includes subsequent changes, so the historical totals and retry counts may differ. For the standalone precision diagnostic, append the test once in the disposable copy, after running the unmodified suites.

```bash
cat "$tools/check-projections.rs" >> crates/burn/src/_network/dense.rs
LD_LIBRARY_PATH="$NV135${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  cargo test "${args[@]}" --lib -- inspect_backend_precision --test-threads=1 --nocapture
```

To recalculate the module timing table, run `python3 -BS crates/bench/compare/cubecl/loader/reuse.py`. To repeat it on the recorded compiler pair, use the variables above in a fresh copy of the checkout. Capture stdout separately so diagnostics do not split the CSV rows.

```bash
cat "$tools/reuse.rs" >> crates/burn/src/_cuda_module.rs
printf 'compiler,case,block,first,reuse,hit,format,ns\n' > modules.csv
for version in 13.5.79 13.0.88; do
  lib="$NV135"
  if [[ $version == 13.0.88 ]]; then lib="$NV130"; fi
  LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    cargo test "${args[@]}" --lib -- --test-threads=1 --skip compare_module_reuse
  LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    cargo test "${args[@]}" --lib -- compare_module_reuse --ignored --nocapture --test-threads=1 |
    sed -n "s/^.*loader,/$version,/p" >> modules.csv
done
python3 -BS "$tools/reuse.py" modules.csv
```
