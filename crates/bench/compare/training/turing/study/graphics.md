# Check wider Adam on a device

Freeze after the two [CPU panels](accuracy.md). Compare the same original and widened host coefficients in the Lt CUDA graph build used in the [training comparison](confirmation.md) on HW4. Keep the original feature set and release code generation in 16 units. The CUDA code, weights, two moments and stored step are unchanged. Use two host threads and no concurrent GPU work. Host load may vary. Keep the device identity, toolchain, executable digests, host affinity, setup, first fit, timing blocks, validation, memory reports and process duration for each comparison.

Use the same three tasks, four shapes, methods, replay and target settings as the CPU panel, with both execution and inference set to `graph`. Use a development check on one known seed and failures seen on CPU. Use development only to repair the collector or configuration. A hardware or measurement failure permits a documented restart. Keep all operational failures and all output differences. A numerical failure cannot be dropped. Use the first four generated seeds for validation and 12 for each confirmation. Their independent seed-file SHA-256 values, in that order, are

```text
338a945e10d52a3602dd515c3c06299c6a61fbbc5db2994b0d7288618a66cab9
0a2e79a5b7fc0e15f9a6089e4da039f175d916b9528521bb368eac6a26b1fdf4
b543bebf37b23e0610e3668d0033248bb4eb90f84a5289bba9f911645bbe3ef0
```

Alternate process order by seed plus case number. Use one fresh process per arm and case. Check the two inputs and initial weights exactly. Measure a first fit, then three warmups and at least 80 ms of additional work. Use the median of 21 timed fits. Include all returned losses, final legal scores, greedy actions, mean and start policy returns, online and target weights. Compare first, warm and final reported values and losses at absolute tolerance 5e−6 plus relative tolerance 5e−5 against the last result. The integration uses independent float64 replay with configured f32 constants. Check all policy changes, new absolute Q errors above 0.001 and drops in either return exceeding 0.001. These risk checks require investigation even if the primary endpoints pass.

Use the same per-seed geometric mean of twelve paired ratios as on CPU. Advance past validation for median Q RMSE and online RMSE ratios under 0.85 and warm fit time below 1.10. For confirmation use the upper limits from ranks 2 and 11 out of 12 on **both** panels (family miss bound 156/4096 conditional on independent seed clusters). Inspect shape and order medians. Allow up to two GPU hours for the measurements and two further host hours for compilation, retries and review. Stop at a completed seed if the time limit would preclude completing the next. An incomplete panel cannot pass. No parameter tuning, JAX comparison or claim of improved policy value is part of this check.
