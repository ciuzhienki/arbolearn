//! Isolate the matrix products used by dense layers and their gradients.
//! Run with crates/bench/compare/cubecl/products.py for CUDA kernel durations.
mod metadata;

use arbolearn::rng::Rng;
use burn::tensor::{Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize, Serialize, Clone, Copy)]
struct Case {
    m: usize,
    k: usize,
    n: usize,
    left_t: bool,
    right_t: bool,
}

struct Product {
    left: Tensor<2>,
    right: Tensor<2>,
    expected: Vec<f32>,
}

fn matrix(data: Vec<f32>, rows: usize, cols: usize, transposed: bool, d: &Device) -> Tensor<2> {
    if transposed {
        // Store the exact same logical values column-major. Preserve a real
        // transposed view for the backend, including its possible repacking.
        let values = (0..cols)
            .flat_map(|i| data.iter().skip(i).step_by(cols).copied())
            .collect();
        Tensor::from_data(TensorData::new(values, [cols, rows]), d).transpose()
    } else {
        Tensor::from_data(TensorData::new(data, [rows, cols]), d)
    }
}

fn multiply(left: Tensor<2>, right: Tensor<2>) -> Result<Tensor<2>> {
    #[cfg(all(feature = "cube-blas", not(feature = "cpu")))]
    {
        arbolearn_burn::profile::try_product(left, right)
            .ok_or_else(|| "cuBLAS declined product".into())
    }
    #[cfg(not(all(feature = "cube-blas", not(feature = "cpu"))))]
    Ok(left.matmul(right))
}

impl Product {
    fn prepare(case: Case, device: &Device) -> Result<Self> {
        let Case {
            m,
            k,
            n,
            left_t,
            right_t,
        } = case;
        // Integer-valued inputs keep every sum exact in f32, in any order.
        if m == 0 || k == 0 || n == 0 || k > (1 << 20) {
            return Err("expected nonempty matrices with 16 * k <= 2^24".into());
        }
        let mut rng = Rng::new(731);
        let mut values = |rows: usize, cols: usize| -> Result<Vec<f32>> {
            let len = rows.checked_mul(cols).ok_or("matrix too large")?;
            let mut data = Vec::new();
            data.try_reserve_exact(len)?;
            data.extend((0..len).map(|_| ((rng.next_u64() & 7) as i32 - 4) as f32));
            Ok(data)
        };
        let a = values(m, k)?;
        let b = values(k, n)?;
        let len = m.checked_mul(n).ok_or("product too large")?;
        let mut expected = Vec::new();
        expected.try_reserve_exact(len)?;
        expected.resize(len, 0.);
        for (row, out) in a.chunks_exact(k).zip(expected.chunks_exact_mut(n)) {
            for (&x, scale) in row.iter().zip(b.chunks_exact(n)) {
                for (y, &v) in out.iter_mut().zip(scale) {
                    *y += x * v;
                }
            }
        }
        Ok(Self {
            left: matrix(a, m, k, left_t, device),
            right: matrix(b, k, n, right_t, device),
            expected,
        })
    }

    fn measure(&self) -> Result<u128> {
        let start = Instant::now();
        let result = multiply(self.left.clone(), self.right.clone())?.try_into_data()?;
        let host = result.as_slice::<f32>()?;
        let ns = start.elapsed().as_nanos();
        if host != self.expected {
            return Err("incorrect matrix product".into());
        }
        Ok(ns)
    }
}

// A float32 output dtype alone does not establish the precision used
// inside the product. Give one dot a single nonzero term with an exactly
// representable result. Rounding either operand to a shorter mantissa
// is visible even when the integer-valued layout check passes.
fn precision(case: Case, device: &Device) -> Result<u32> {
    let Case {
        m,
        k,
        n,
        left_t,
        right_t,
    } = case;
    let probe = |rows: usize, cols: usize, transposed, x| -> Result<Tensor<2>> {
        let count = rows.checked_mul(cols).ok_or("matrix too large")?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)?;
        data.resize(count, 0.);
        *data.first_mut().ok_or("empty probe")? = x;
        Ok(matrix(data, rows, cols, transposed, device))
    };
    let x = 1.0_f32 + 1. / 2048.;
    let y = 1.0_f32 + 1. / 4096.;
    let left = probe(m, k, left_t, x)?;
    let right = probe(k, n, right_t, y)?;
    let result = multiply(left, right)?.try_into_data()?;
    let (entry, rest) = result
        .as_slice::<f32>()?
        .split_first()
        .ok_or("empty product")?;
    if !entry.is_finite() || *entry < 0. || rest.iter().any(|&x| x != 0.) {
        return Err("incorrect one-term product".into());
    }
    Ok(entry.to_bits().abs_diff((x * y).to_bits()))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let cases: Vec<Case> = serde_json::from_str(&args.next().ok_or("missing cases")?)?;
    let repeat: usize = args.next().ok_or("missing repeat count")?.parse()?;
    let warmup_ms: u64 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    if args.next().is_some() || repeat == 0 || cases.is_empty() {
        return Err("expected a JSON list of cases and a positive repeat count".into());
    }
    let device = arbolearn_burn::default_device();
    let work = cases
        .iter()
        .map(|case| Product::prepare(*case, &device))
        .collect::<Result<Vec<_>>>()?;
    for product in &work {
        for _ in 0..3 {
            product.measure()?;
        }
    }
    // A shape change can compile kernels. Start any additional warmup
    // only after every shape and layout has run.
    let start = Instant::now();
    while start.elapsed().as_millis() < u128::from(warmup_ms) {
        for product in &work {
            product.measure()?;
        }
    }
    device.sync()?;
    #[cfg(all(feature = "cuda-fast", not(feature = "cpu")))]
    let _range = {
        let context = cudarc::driver::CudaContext::new(0)?;
        context.bind_to_thread()?;
        cudarc::driver::profiler_start()?;
        context
    };
    let mut measurements = Vec::new();
    for cycle in 0..repeat {
        let mut measure = |product: &Product| -> Result<()> {
            measurements.push(product.measure()?);
            Ok(())
        };
        if cycle.is_multiple_of(2) {
            work.iter().try_for_each(&mut measure)?;
        } else {
            work.iter().rev().try_for_each(&mut measure)?;
        }
    }
    #[cfg(all(feature = "cuda-fast", not(feature = "cpu")))]
    cudarc::driver::profiler_stop()?;
    // Outside the range, after the timed kernels have been selected.
    drop(work);
    let probe_ulp = cases
        .iter()
        .map(|c| precision(*c, &device))
        .collect::<Result<Vec<_>>>()?;
    println!(
        "{}",
        json!({
            "backend": metadata::backend(), "build": metadata::build(&device),
            "repeat": repeat, "cases": cases, "wall_ns": measurements,
            "warmup_ms": warmup_ms, "order": "alternating", "probe_ulp": probe_ulp,
        })
    );
    Ok(())
}

#[cfg(all(test, feature = "cpu"))]
#[test]
fn precision_probe_is_exact_for_ordinary_f32_products() -> Result<()> {
    let device = arbolearn_burn::default_device();
    for left_t in [false, true] {
        for right_t in [false, true] {
            let case = Case {
                m: 7,
                k: 15,
                n: 3,
                left_t,
                right_t,
            };
            assert_eq!(precision(case, &device)?, 0);
        }
    }
    Ok(())
}
