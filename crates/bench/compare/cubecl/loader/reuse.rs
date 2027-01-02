// Append to burn/src/_cuda_module.rs in a temporary checkout.
#[cfg(all(test, feature = "cuda-fast", feature = "mlp-plan"))]
#[test]
#[ignore = "Requires an idle CUDA device with NVRTC"]
fn compare_module_reuse() {
    use cudarc::driver::CudaContext;
    use std::time::Instant;
    assert!(std::env::var_os("ARBOLEARN_TEST_CUDA").is_some());
    let context = CudaContext::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let count = Arc::strong_count(&context);
    let arch = context.compute_capability().unwrap();
    let mut q = crate::_network::cuda_training_source();
    q.push_str(include_str!("../bench/q_control/plan/fit.cu"));
    let exchange = include_str!("_residual/cuda/cache/resident.cu").to_owned();
    let filter = |n| {
        format!(
            "#define WIDTH 32\n#define CHANNELS 2\n#define BOARDS {n}\n#define ROWS 6\n#define COLS 7\n#define STRIPES {n}\n#define SV 2\n#define HV 4\n#define HW 2\n{}",
            include_str!("_residual/cuda/training/filter.cu")
        )
    };
    for (name, symbol, inputs) in [
        ("exchange", "import_observations", vec![exchange]),
        ("q", "project", vec![q]),
        ("filter", "stem", vec![filter(16)]),
        ("alternate", "stem", vec![filter(16), filter(17)]),
    ] {
        let cache = Source::new(name);
        for block in 0..=20 {
            let src = &inputs[block % inputs.len()];
            for first in [true, false] {
                let reuse = first == (block % 2 == 0);
                let empty = Source::new(name);
                let source = if reuse { &cache } else { &empty };
                let hit = source.lookup(arch, src).is_some();
                assert_eq!(hit, reuse && block != 0 && inputs.len() == 1);
                let start = Instant::now();
                let resolve = source.kernels(&stream, src).unwrap();
                let kernel = resolve(symbol).unwrap();
                let ns = start.elapsed().as_nanos();
                drop(kernel);
                drop(resolve);
                assert_eq!(Arc::strong_count(&context), count);
                let image = source.lookup(arch, src).unwrap();
                let fmt = if image.native { "cubin" } else { "ptx" };
                println!("loader,{name},{block},{first},{reuse},{hit},{fmt},{ns}");
            }
        }
    }
}
