# Signed Zero at a Trace Cut

We kept the [ordinary CPU scan](classification.md#checking-discounts-in-blocks-on-arm). A prototype preserved the sign of the bootstrap at each trace cut. On mixed batches of 256 steps and 128 lanes, it took 24.6% longer for V-trace and 25.3% longer for TD(λ) on Arm.

## Reproduce the Difference

With a positive discount and zero target probability, the return at a time limit uses the final observation. The sign of a zero return can still depend on how the CPU reads the columns. This example uses one lane, which bypasses classification.

```rust
use arbolearn_device::{Error, TraceColumns};

fn main() -> Result<(), Error> {
    let g = 1_f64.next_down();
    let path = TraceColumns {
        lanes: 1,
        rewards: &[-0., g],
        discounts: &[1., 0.],
        values: &[-0.; 2],
        q: &[1.],
        target: &[0.],
        behavior: None,
    };
    let direct = path.run(1., 1.)?;
    let batch = path.prepare()?;
    let frozen = batch.run(1., 1.)?;
    assert_eq!(direct, frozen);
    assert_eq!(direct[0].to_bits(), (-0_f64).to_bits());
    assert_eq!(frozen[0].to_bits(), 0);
    assert_eq!(batch.run_compensated(1., 1.)?[0].to_bits(), (-0_f64).to_bits());
    Ok(())
}
```

The [borrowed scan](../../../crates/device/src/returns/columns.rs) sees a return `g` just below Q and multiplies `g - Q` by zero. The product is negative zero. The [frozen batch](../../../crates/device/src/returns/columns/pack.rs) can omit Q at a cut. It uses V in that slot and multiplies `g` by zero. The product is positive zero. Adding each product to the negative zero bootstrap gives the two bit patterns above.

The prototype copied the bootstrap sign to the result of the final multiply-add when the discount was positive and the trace weight was zero. Returning the bootstrap immediately could hide a later overflow from the check at the head of the lane. Testing the product instead of the weight would also catch two positive factors whose product rounds to zero.

## Repeated Scans on Arm

The [benchmark](../../../crates/device/bench/scan_pairs.py) reused frozen batches on logical CPU 0 of an Arm Linux host. Each [input condition](classification.md#what-changed) used six fresh process pairs, three in each launch order, with a minimum of 0.39 seconds per case and pair. Each cell gives the median time ratio followed by the P95 time ratio. For each statistic, divide the prototype time by the current time within each pair, then take the median of the six ratios.

| Inputs | Steps × Lanes | `vtrace.ordinary` | `td_lambda.ordinary` | `retrace.ordinary` |
|---|---:|---:|---:|---:|
| Mixed | 256 × 128 | 1.246 / 1.229 | 1.253 / 1.217 | 1.128 / 1.113 |
| Mixed | 257 × 127 | 1.128 / 1.109 | 1.128 / 1.107 | 1.181 / 1.163 |
| Continuous | 256 × 128 | 1.001 / 0.997 | 1.182 / 1.141 | 1.216 / 1.190 |
| Continuous | 257 × 127 | 1.011 / 1.009 | 1.138 / 1.120 | 1.180 / 1.170 |

For mixed V-trace at 256 × 128, the paired median ratios ranged from 0.820 to 1.512. Five of six pairs took longer with the prototype. At 257 × 127 all six did. First calls and x86-64 remain unmeasured for this change. The prototype left the [CUDA calculation](../../../crates/device/src/returns/kernels.rs) unchanged.
