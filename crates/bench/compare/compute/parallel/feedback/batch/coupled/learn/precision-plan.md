# Exact sampling of a sparse f64 update

### Contract before implementation

A worker receives finite binary64 coefficients and a positive support budget, either per sign or shared across signs. A zero entry cannot consume a slot. Every positive inclusion probability must be preserved, including for subnormal inputs. Keep large coordinates, then use systematic sampling as in the [two sign rule](../endpoints.md). When the common light magnitude is not representable, choose adjacent floats with probabilities giving its exact mean. Reject an out-of-range magnitude before drawing. Preserve input and generator on rejection. No clipping or arbitrary lower threshold. The aim is unbiasedness for the supplied finite vector under independent uniform random words. This alone does not prove unbiasedness of a full finite precision model.

Compare a Rust implementation with a Python integer and rational evaluator on HW4 x86-64 and HW1 AArch64. Require identical rejection, selected values and final generator states. Include ties on the saturation boundary, sign imbalance, severe cancellation, exact zero, signed zero, gaps exceeding 1,000 bits, tiny values alongside the largest finite number, plateaus and menu widths through 65,536. Use every integer seed 0–31 on short checks. Include invalid values, exact powers of two, a threshold above the largest finite output and values on the normal to subnormal boundary. Reconcile the compression cost with an exact offset integral on small cases. Explicitly check rounding expectation and interval coverage, including events too rare to observe in any replay. Any mismatch blocks its use. Save failures, correct defects and repeat before learning or measuring clocks.

Arithmetic can use a short fast path when two words suffice and a bounded large accumulator otherwise. Retain the same rank order across paths. Track extra draws, peak memory and fallback counts. No performance qualification in this step.

### Independent seed commitments

The following SHA-256 values bind separate 32-byte files before any arithmetic or fit. They are for subsequent studies. The small standalone checks are deterministic and require no files. Record the actual panel allocation and acceptance rules before collecting those results.

| Use | Commitment |
|---|---|
| smoke | `5bdc237dbba1a20bb26d3562923cf7cb0730dcd6f201b9517ba6af8a43e25187` |
| dev | `2746a7182183f5aa38a116d88e37bd09e6e6a7106c5268a4a83ee94fd45fb0bc` |
| select | `d203f7a96d08b7b97b25691c9db59640dcd466f13f3a73d6f859a502fe1b7d77` |
| a | `39464da28086600624dfd0c09d702166884fd3cf100d2142dee1159234ec8062` |
| b | `75b689de5246789dc8c594578239056cf8e896c55046b92fdbf221a86deff34e` |
| time | `83a878ff8863d6a4b979ffdc05f0c82604a84ca514fc0da3cabc9760442043f2` |
| cost | `40fab3bbcd89b2cf8ed7b07d7cf0f0c8abd090d2680a8c28750b50d1971bb7bd` |
